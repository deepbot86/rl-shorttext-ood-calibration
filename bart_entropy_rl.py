# entropy_aware_bart_temp_rl.py
# End-to-end: SFT on MRPC -> PPO with entropy-aware rewards (ID vs OOD) -> Eval + plots

import os
import shutil
import warnings
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset, concatenate_datasets
from tqdm import tqdm

import evaluate
import matplotlib.pyplot as plt
import seaborn as sns

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Trainer,
    TrainingArguments,
    default_data_collator,
    DataCollatorWithPadding
)
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList
from datasets import Dataset
from trl import PPOTrainer, PPOConfig, AutoModelForSeq2SeqLMWithValueHead

import wandb
# wandb.init(project="entropy_rl", name="bart-entropy-ppo")

warnings.filterwarnings("ignore")

os.makedirs("./logs", exist_ok=True)
os.makedirs("./plots", exist_ok=True)


# ==============
# Utils
# ==============

class PerSampleTemperatureLogitsProcessor(LogitsProcessor):
    """Divides logits by a per-sample temperature [B]."""
    def __init__(self, temperatures: torch.Tensor, eps: float = 1e-6):
        self._temps = temperatures
        self._eps = eps

    def __call__(self, input_ids, scores):
        temps = self._temps.to(device=scores.device, dtype=scores.dtype).clamp_min(self._eps)
        return scores / temps.unsqueeze(1)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # x: [B, T, D], mask: [B, T]
    denom = mask.sum(dim=1, keepdim=True).clamp_min(1)
    return (x * mask.unsqueeze(-1)).sum(dim=1) / denom


def calculate_sequence_entropy(tokenwise_logits: List[torch.Tensor]) -> float:
    """
    tokenwise_logits: list length T, each tensor [V]
    returns mean token entropy across the sequence (float)
    """
    if not tokenwise_logits:
        return 0.0
    ent_sum = 0.0
    for logit in tokenwise_logits:
        probs = torch.softmax(logit, dim=-1)
        log_probs = torch.log(probs + 1e-9)
        ent = -(probs * log_probs).sum().item()
        ent_sum += ent
    return ent_sum / len(tokenwise_logits)


def _extract_rouge_scalar(x):
    """
    evaluate.rouge with use_aggregator=False returns list entries that may be:
      - float
      - {"precision":..., "recall":..., "fmeasure":...}
    We consistently take the f-measure if dict, else float value.
    """
    if isinstance(x, dict):
        # prefer fmeasure
        if "fmeasure" in x:
            return float(x["fmeasure"])
        # fallback
        for k in ("f1", "f", "mid"):
            if k in x and isinstance(x[k], (float, int)):
                return float(x[k])
    return float(x)


# ==============
# Trainable Model: BART + Value head + Temperature head
# ==============

class BartWithTempAndValueHead(AutoModelForSeq2SeqLMWithValueHead):
    """
    Subclass TRL's seq2seq+value wrapper and add a learnable temperature head.
    Crucial: τ is applied in forward() so PPO gradients flow into the temp head.
    """

    def __init__(self, pretrained_model: AutoModelForSeq2SeqLM, v_head: Optional[nn.Module] = None,
                 tau_min: float = 0.5, tau_max: float = 2.5):
        super().__init__(pretrained_model)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.is_peft_model = bool(getattr(self.pretrained_model, "is_peft_model", False))
        if hasattr(self.pretrained_model, "active_peft_config"):
            self.active_peft_config = self.pretrained_model.active_peft_config

        d = self.pretrained_model.config.d_model
        self.temperature_head = nn.Sequential(
            nn.Linear(d, 1),
            nn.Sigmoid(),  # outputs in (0,1)
        )

    @classmethod
    def from_pretrained(cls, model_name_or_path: str, tau_min: float = 0.5, tau_max: float = 2.5):
        # Load TRL's wrapper first (this has a populated v_head and any PEFT state)
        base = AutoModelForSeq2SeqLMWithValueHead.from_pretrained(model_name_or_path)

        # Re-wrap into our subclass, preserving the value head
        obj = cls(base.pretrained_model, v_head=base.v_head, tau_min=tau_min, tau_max=tau_max)

        # Propagate PEFT flags/config (in case the inner model is a PeftModel)
        obj.is_peft_model = bool(getattr(base, "is_peft_model", False))
        if hasattr(base, "active_peft_config"):
            obj.active_peft_config = base.active_peft_config

        # Load our temperature head if present
        thp = os.path.join(model_name_or_path, "temperature_head.pt")
        if os.path.exists(thp):
            obj.temperature_head.load_state_dict(torch.load(thp, map_location="cpu"))
        return obj

    def save_pretrained(self, save_directory: str):
        os.makedirs(save_directory, exist_ok=True)
        super().save_pretrained(save_directory)  # saves pretrained_model + value head
        torch.save(self.temperature_head.state_dict(), os.path.join(save_directory, "temperature_head.pt"))

    def _predict_tau(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        encoder = self.pretrained_model.get_encoder()
        enc = encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        pooled = _masked_mean(enc.last_hidden_state, attention_mask)  # [B, d_model]
        t01 = self.temperature_head(pooled).squeeze(-1)               # (0,1) per sample
        return self.tau_min + (self.tau_max - self.tau_min) * t01     # [B]

    def forward(self, *args, **kwargs):
        """
        Apply τ-scaling to logits so PPO 'sees' the same distribution it samples from.
        """
        out = super().forward(*args, **kwargs)  # contains "logits" and "value"
        # Recover inputs to compute τ
        if "input_ids" in kwargs:
            input_ids = kwargs["input_ids"]
        else:
            input_ids = args[0]
        pad_id = self.pretrained_model.config.pad_token_id
        attention_mask = kwargs.get("attention_mask", (input_ids != pad_id).long())

        tau = self._predict_tau(input_ids, attention_mask)  # [B]
        # Case A: TRL returns a tuple like (logits, other_stuff..., values)
        if isinstance(out, tuple):
            logits = out[0]
            if logits is not None:
                logits = logits / tau.view(-1, 1, 1).to(logits.dtype)
            # Rebuild the tuple with scaled logits, keep the rest untouched
            return (logits,) + out[1:]
    
        # Case B: TRL returns a dict-like ModelOutput
        if getattr(out, "logits", None) is not None:
            out.logits = out.logits / tau.view(-1, 1, 1).to(out.logits.dtype)
        return out

    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, logits_processor=None, **kwargs):
        if attention_mask is None:
            pad_id = self.pretrained_model.config.pad_token_id
            attention_mask = (input_ids != pad_id).long()

        tau = self._predict_tau(input_ids, attention_mask)  # [B]
        temp_proc = PerSampleTemperatureLogitsProcessor(temperatures=tau)
        if logits_processor is None:
            logits_processor = LogitsProcessorList([temp_proc])
        else:
            logits_processor = LogitsProcessorList(list(logits_processor) + [temp_proc])

        return self.pretrained_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            logits_processor=logits_processor,
            **kwargs
        )


# ==============
# Rewards
# ==============

def compute_rewards(
    generated_texts: List[str],
    reference_texts: List[str],
    is_ood: List[bool],
    logits_list: List[List[torch.Tensor]],
    rouge_scorer,
    h_0: float,
    lambda_q: float,
    lambda_c: float,
    lambda_e: float,
) -> List[float]:
    rewards: List[float] = []

    # ROUGE on ID items only (per-example)
    id_mask = [not o for o in is_ood]
    id_gen = [g for g, m in zip(generated_texts, id_mask) if m]
    id_ref = [r for r, m in zip(reference_texts, id_mask) if m]

    rouge_L_per = {}
    if id_gen:
        rouge_out = rouge_scorer.compute(
            predictions=id_gen, references=id_ref, use_stemmer=True, use_aggregator=False
        )
        # rouge_out['rougeL'] aligns to id_gen/id_ref
        it = iter(rouge_out["rougeL"])
        for i, m in enumerate(id_mask):
            if m:
                rouge_L_per[i] = _extract_rouge_scalar(next(it))

    for i, (ood, token_logits) in enumerate(zip(is_ood, logits_list)):
        mean_seq_entropy = calculate_sequence_entropy(token_logits)
        if ood:
            rew = float(lambda_e * (mean_seq_entropy - h_0))
        else:
            quality = float(rouge_L_per.get(i, 0.0))
            rew = float((lambda_q * quality) - (lambda_c * mean_seq_entropy))
        rewards.append(rew)

    return rewards


# ==============
# Step 1: SFT on MRPC (paraphrase generation framing)
# ==============

def step1_supervised_finetuning(model_save_path: str):
    model_name = "facebook/bart-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    # 1) MRPC paraphrase pairs (label==1)
    dataset = load_dataset("glue", "mrpc")
    dataset = dataset.filter(lambda ex: ex["label"] == 1)

    def preprocess_function(examples):
        inputs = tokenizer(
            examples["sentence1"], truncation=True, padding="max_length", max_length=128
        )
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                examples["sentence2"], truncation=True, padding="max_length", max_length=128
            )
        inputs["labels"] = labels["input_ids"]
        return inputs

    tokenized = dataset.map(preprocess_function, batched=True, remove_columns=dataset["train"].column_names)

    # 2) Trainer
    args = TrainingArguments(
        output_dir=f"{model_save_path}_checkpoints",
        num_train_epochs=3,  # demo
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=50,
        eval_strategy="steps",
        eval_steps=200,
        save_steps=200,
        load_best_model_at_end=False,
        report_to=["none"],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=default_data_collator,
    )

    trainer.train()
    trainer.save_model(model_save_path)

    # optional cleanup
    try:
        shutil.rmtree(f"{model_save_path}_checkpoints")
    except Exception:
        pass


# ==============
# Step 2: PPO with entropy-aware rewards (ID: MRPC; OOD: QQP paraphrases)
# ==============

def step2_rl_finetuning(sft_model_path: str, rl_model_save_path: str):

    tokenizer = AutoTokenizer.from_pretrained(sft_model_path)

    # Load models
    model = BartWithTempAndValueHead.from_pretrained(sft_model_path, tau_min=0.5, tau_max=2.5)
    ref_model = BartWithTempAndValueHead.from_pretrained(sft_model_path, tau_min=0.5, tau_max=2.5)

    # Freeze ref model
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_model.eval()

    # 1) Prepare datasets
    # ID: MRPC paraphrases
    id_ds = load_dataset("glue", "mrpc", split="train")
    id_ds = id_ds.filter(lambda ex: ex["label"] == 1)
    id_ds = id_ds.rename_column("sentence1", "text")
    id_ds = id_ds.rename_column("sentence2", "reference")
    id_ds = id_ds.add_column("is_ood", [False] * len(id_ds))
    id_ds = id_ds.select_columns(["text", "reference", "is_ood"])

    # OOD: QQP paraphrases (filter first, then downsample to ID size)
    ood_full = load_dataset("glue", "qqp", split="train")
    ood_full = ood_full.filter(lambda ex: ex["label"] == 1)
    # Use question1 as "text" and blank reference
    ood_full = ood_full.rename_column("question1", "text")
    ood_full = ood_full.add_column("reference", [""] * len(ood_full))
    ood_full = ood_full.add_column("is_ood", [True] * len(ood_full))
    ood_full = ood_full.select_columns(["text", "reference", "is_ood"])
    # Balance sizes
    take_n = min(len(ood_full), len(id_ds))
    ood_ds = ood_full.select(range(take_n))

    full_ds = concatenate_datasets([id_ds, ood_ds]).shuffle(seed=42)

    def tokenize_fn(examples):
        return tokenizer(examples["text"], truncation=True, max_length=128)

    tokenized = full_ds.map(tokenize_fn, batched=True)
    # Sanity filter: remove any rows that somehow yielded empty input_ids
    tokenized = tokenized.filter(lambda ex: ex.get("input_ids") is not None and len(ex["input_ids"]) > 0)

    # Ensure all required columns are present in the final dataset for the trainer
    ppo_dataset = tokenized.select_columns(["input_ids", "attention_mask", "reference", "is_ood"])


    # This is the critical line that fixes your crash:
    ppo_dataset = ppo_dataset.flatten_indices()

    
    # Important: keep it in python format for collator; don't pre-tensorize here
    ppo_dataset = ppo_dataset.with_format("python")

    
    
    # This is the crucial change: pass the prepared dataset directly
    # ppo_dataset.set_format("torch", columns=["input_ids", "attention_mask"])
    
    if len(ppo_dataset) == 0:
        raise ValueError("Empty PPO dataset after preprocessing.")

    # ensure all rows have tokens
    for i in range(3):  # spot check a few
        row = ppo_dataset[i]
        assert isinstance(row["input_ids"], list) and len(row["input_ids"]) > 0

    print("ID size:", len(id_ds), "OOD sampled:", len(ood_ds))
    print("tokenized:", len(tokenized), "ppo_dataset:", len(ppo_dataset))
    if len(ppo_dataset) == 0:
        raise ValueError("Empty PPO dataset after preprocessing.")

    config = PPOConfig(
        log_with="wandb",          # <- TRL 0.11.4 way to enable wandb
        learning_rate=1e-5,
        batch_size=4,
        mini_batch_size=4,
        ppo_epochs=4,              # <- was num_ppo_epochs
        cliprange=0.2,
        init_kl_coef=0.1
    )

    class RLDataCollator:
        def __init__(self, tokenizer):
            self._pad = DataCollatorWithPadding(tokenizer, return_tensors="pt")
        def __call__(self, features):
            refs = [f["reference"] for f in features]
            ood  = [bool(f["is_ood"]) for f in features]
            toks = [{k: v for k, v in f.items() if k in ("input_ids", "attention_mask")} for f in features]
            batch = self._pad(toks)
            batch["reference"] = refs
            batch["is_ood"] = ood
            return batch

    data_collator = RLDataCollator(tokenizer)

    print("len(id_ds) =", len(id_ds), "len(ood_ds) =", len(ood_ds))
    print("len(full_ds) =", len(full_ds))
    print("len(tokenized) =", len(tokenized))
    print("len(ppo_dataset) =", len(ppo_dataset))              # should be > 0
    print("ppo_dataset.num_rows =", ppo_dataset.num_rows)      # should match len
    assert len(ppo_dataset) > 0 and ppo_dataset.num_rows > 0
    
    #data_collator = DataCollatorWithPadding(tokenizer, return_tensors="pt")

    assert all(len(ex["input_ids"]) > 0 for ex in ppo_dataset), "Found empty input_ids"


    class MapWrapper(torch.utils.data.Dataset):
        def __init__(self, ds):
            self.ds = ds
        def __len__(self):
            return self.ds.num_rows
        def __getitem__(self, idx):
            return self.ds[idx]
    
    wrapped = MapWrapper(ppo_dataset)
    ppo_trainer = PPOTrainer(
        config=config,
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        dataset=wrapped,
        data_collator=data_collator,
    )

    # Hand the list-of-dicts to PPOTrainer; it will wrap it in a DataLoader with our collator
    # ppo_trainer = PPOTrainer(
    #     config=config,
    #     model=model,
    #     ref_model=ref_model,
    #     tokenizer=tokenizer,
    #     dataset=ppo_dataset,
    #     data_collator=data_collator,
    # )
    
    rouge = evaluate.load("rouge")
    H_0, LAMBDA_Q, LAMBDA_C, LAMBDA_E = 2.0, 1.0, 0.1, 0.2

    gen_kwargs = {
        "min_length": 5,
        "top_k": 0,                # int (0 disables top-k)
        "top_p": 1.0,
        "num_beams": 1, 
        "do_sample": True,
        "pad_token_id": tokenizer.pad_token_id,
        "max_new_tokens": 50,
        "output_scores": True,
        "return_dict_in_generate": True,
    }

    # One "epoch" over PPOTrainer's dataloader (adjust as needed)
    model.train()
    for batch in tqdm(ppo_trainer.dataloader, desc="PPO (Entropy-aware)"):
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]

        # Sample responses
        out = model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)
        response_tensors = out.sequences
        response_texts = tokenizer.batch_decode(response_tensors, skip_special_tokens=True)

        # Collect token-wise logits for entropy
        # out.scores is a list length T, each [B, V]
        batch_logits = []
        B = input_ids.size(0)
        T = len(out.scores)
        for b in range(B):
            tokenwise = [out.scores[t][b, :] for t in range(T)]  # list length T, each [V]
            batch_logits.append(tokenwise)

        # Rewards
        refs = batch["reference"]
        is_ood_flags = batch["is_ood"]
        rewards = compute_rewards(
            response_texts, refs, is_ood_flags, batch_logits,
            rouge, H_0, LAMBDA_Q, LAMBDA_C, LAMBDA_E
        )
        
                # queries as list[1D LongTensor]
        query_tensors = [q for q in input_ids]              # each q: shape [seq_len]
        
        # responses as list[1D LongTensor]
        response_tensors = [r for r in out.sequences]       # each r: shape [gen_len]
        
        # rewards MUST be tensors (list[FloatTensor]); keep positional args only
        reward_tensors = [torch.tensor(x, dtype=torch.float32, device=input_ids.device)
                          for x in rewards]
        
        # POSitional call — no keywords
        stats = ppo_trainer.step(query_tensors, response_tensors, reward_tensors)

        # You can log stats as needed (tensorboard off by default in this script)

    # Save final RLFT model (includes temp head)
    model.save_pretrained(rl_model_save_path)


# ==============
# Step 3: Evaluate + plot entropy distributions
# ==============

@torch.no_grad()
def _entropy_distribution_for_dataset(model, tokenizer, dataset, text_col: str):
    entropies = []
    for ex in tqdm(dataset, desc=f"Evaluating {model.__class__.__name__}"):
        inputs = tokenizer(ex[text_col], return_tensors="pt", truncation=True, max_length=128)
        # Use model.generate; custom class handles τ internally
        outputs = model.generate(**inputs, max_new_tokens=50, output_scores=True, return_dict_in_generate=True)
        logits_per_token = [scores[0, :] for scores in outputs.scores]
        ent = calculate_sequence_entropy(logits_per_token)
        entropies.append(ent)
    return entropies


def step3_evaluation_and_plotting(sft_model_path: str, rl_model_path: str):
    base_model_name = "facebook/bart-base"
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)

    print("Loading models for evaluation...")
    base_model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name)
    sft_model = AutoModelForSeq2SeqLM.from_pretrained(sft_model_path)
    rl_model = BartWithTempAndValueHead.from_pretrained(rl_model_path)

    # Test sets
    mrpc_test = load_dataset("glue", "mrpc", split="test").filter(lambda ex: ex["label"] == 1)
    qqp_test = load_dataset("glue", "qqp", split=f"test[:{len(mrpc_test)}]").filter(lambda ex: ex["label"] == 1)

    # Entropy distributions (ID=MRPC)
    base_ent_mrpc = _entropy_distribution_for_dataset(base_model, tokenizer, mrpc_test, text_col="sentence1")
    sft_ent_mrpc  = _entropy_distribution_for_dataset(sft_model, tokenizer, mrpc_test, text_col="sentence1")
    rl_ent_mrpc   = _entropy_distribution_for_dataset(rl_model, tokenizer, mrpc_test, text_col="sentence1")

    # Entropy distributions (OOD=QQP, use question1 as text)
    base_ent_qqp = _entropy_distribution_for_dataset(base_model, tokenizer, qqp_test, text_col="question1")
    rl_ent_qqp   = _entropy_distribution_for_dataset(rl_model, tokenizer, qqp_test, text_col="question1")

    # Plot In-Distribution
    plt.figure(figsize=(10, 6))
    sns.kdeplot(base_ent_mrpc, label="BART Base", fill=True)
    sns.kdeplot(sft_ent_mrpc,  label="SFT BART (MRPC)", fill=True)
    sns.kdeplot(rl_ent_mrpc,   label="RLFT BART (ID)", fill=True)
    plt.title("Mean Sequence Entropy on In-Distribution (MRPC test)")
    plt.xlabel("Entropy")
    plt.legend()
    plt.tight_layout()
    plt.savefig("./plots/entropy_comparison_id.png")
    # plt.show()

    # Plot OOD
    plt.figure(figsize=(10, 6))
    sns.kdeplot(base_ent_qqp, label="BART Base", fill=True)
    sns.kdeplot(rl_ent_qqp,   label="RLFT BART (OOD)", fill=True)
    plt.title("Mean Sequence Entropy on Out-of-Distribution (QQP test)")
    plt.xlabel("Entropy")
    plt.legend()
    plt.tight_layout()
    plt.savefig("./plots/entropy_comparison_ood.png")
    # plt.show()

    print("Saved plots to ./plots")


# ==============
# Main
# ==============

def main():
    sft_model_path = "./sft_bart_mrpc"
    rlft_model_path = "./rlft_bart_mrpc_qqp"

    print("--- Step 1: Supervised Fine-Tuning on MRPC ---")
    #step1_supervised_finetuning(sft_model_path)
    print(f"Saved SFT model to: {sft_model_path}")

    print("\n--- Step 2: Entropy-Aware RL Fine-Tuning (PPO) ---")
    step2_rl_finetuning(sft_model_path, rlft_model_path)
    print(f"Saved RLFT model to: {rlft_model_path}")

    print("\n--- Step 3: Evaluation + Plots ---")
    step3_evaluation_and_plotting(sft_model_path, rlft_model_path)
    print("--- Done. Plots in ./plots ---")


if __name__ == "__main__":
    main()
