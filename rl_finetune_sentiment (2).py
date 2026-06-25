#!/usr/bin/env python

import os
import numpy as np
import torch
import torch.nn as nn
import wandb
from typing import List, Dict
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from dataclasses import dataclass

from datasets import load_dataset, Dataset, DatasetDict, concatenate_datasets
from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM, 
    Seq2SeqTrainer, Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq, set_seed
)
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList
from torch.nn.functional import softmax, log_softmax
from torch.utils.data import DataLoader
from trl import PPOTrainer, PPOConfig, AutoModelForSeq2SeqLMWithValueHead

import evaluate
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PerSampleTemperatureLogitsProcessor(LogitsProcessor):
    def __init__(self, temperatures: torch.Tensor, eps: float = 1e-6):
        self._temps = temperatures
        self._eps = eps

    def __call__(self, input_ids, scores):
        batch_size = scores.size(0)
        original_batch_size = self._temps.size(0)
        
        # Handle beam search expansion
        if batch_size != original_batch_size:
            # Repeat temperatures for each beam
            num_beams = batch_size // original_batch_size
            temps = self._temps.repeat_interleave(num_beams)
        else:
            temps = self._temps
            
        temps = temps.to(device=scores.device, dtype=scores.dtype).clamp_min(self._eps)
        return scores / temps.unsqueeze(1)

def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.sum(dim=1, keepdim=True).clamp_min(1)
    return (x * mask.unsqueeze(-1)).sum(dim=1) / denom

def calculate_sequence_entropy(tokenwise_logits: List[torch.Tensor]) -> float:
    if not tokenwise_logits:
        return 0.0
    ent_sum = 0.0
    for logit in tokenwise_logits:
        probs = torch.softmax(logit, dim=-1)
        log_probs = torch.log(probs + 1e-9)
        ent = -(probs * log_probs).sum().item()
        ent_sum += ent
    return ent_sum / len(tokenwise_logits)

class BartWithTempAndValueHead(AutoModelForSeq2SeqLMWithValueHead):
    def __init__(self, pretrained_model: AutoModelForSeq2SeqLM, v_head=None,
                 tau_min: float = 0.5, tau_max: float = 2.5):
        super().__init__(pretrained_model)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)

        self.is_peft_model = getattr(self.pretrained_model, 'is_peft_model', False)


        d = self.pretrained_model.config.d_model
        self.temperature_head = nn.Sequential(
            nn.Linear(d, 1),
            nn.Sigmoid(),
        )

    @classmethod
    def from_pretrained(cls, model_name_or_path: str, tau_min: float = 0.5, tau_max: float = 2.5):
        base = AutoModelForSeq2SeqLMWithValueHead.from_pretrained(model_name_or_path)
        obj = cls(base.pretrained_model, v_head=base.v_head, tau_min=tau_min, tau_max=tau_max)
        
        thp = os.path.join(model_name_or_path, "temperature_head.pt")
        if os.path.exists(thp):
            obj.temperature_head.load_state_dict(torch.load(thp, map_location="cpu"))
        return obj

    def save_pretrained(self, save_directory: str):
        os.makedirs(save_directory, exist_ok=True)
        super().save_pretrained(save_directory)
        torch.save(self.temperature_head.state_dict(), os.path.join(save_directory, "temperature_head.pt"))

    def _predict_tau(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        encoder = self.pretrained_model.get_encoder()
        enc = encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        pooled = _masked_mean(enc.last_hidden_state, attention_mask)
        t01 = self.temperature_head(pooled).squeeze(-1)
        return self.tau_min + (self.tau_max - self.tau_min) * t01

    def forward(self, *args, **kwargs):
        out = super().forward(*args, **kwargs)
        
        if "input_ids" in kwargs:
            input_ids = kwargs["input_ids"]
        else:
            input_ids = args[0]
        
        pad_id = self.pretrained_model.config.pad_token_id
        attention_mask = kwargs.get("attention_mask", (input_ids != pad_id).long())
        
        tau = self._predict_tau(input_ids, attention_mask)
        
        if isinstance(out, tuple):
            logits = out[0]
            if logits is not None:
                logits = logits / tau.view(-1, 1, 1).to(logits.dtype)
            return (logits,) + out[1:]
        
        if getattr(out, "logits", None) is not None:
            out.logits = out.logits / tau.view(-1, 1, 1).to(out.logits.dtype)
        return out

    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, logits_processor=None, **kwargs):
        if attention_mask is None:
            pad_id = self.pretrained_model.config.pad_token_id
            attention_mask = (input_ids != pad_id).long()

        tau = self._predict_tau(input_ids, attention_mask)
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

def prepare_datasets(cache_dir: str) -> tuple:
    logger.info("Loading Amazon and IMDB datasets...")
    
    # Load datasets
    amazon_dataset = load_dataset("bigscience/P3", "amazon_polarity_Is_this_review", 
                                 cache_dir=cache_dir)
    imdb_dataset = load_dataset("bigscience/P3", "imdb_Movie_Expressed_Sentiment", 
                               cache_dir=cache_dir)
    
    def normalize_sentiment_label(label_batch):
        normalized = []
        for label in label_batch:
            label_clean = label.strip().lower()
            if "positive" in label_clean:
                normalized.append("positive")
            elif "negative" in label_clean:
                normalized.append("negative")
            else:
                normalized.append(label_clean)
        return normalized
    
    def process_dataset(dataset, name, max_samples=5000):
        processed = {}
        for split in ["train", "test"]:
            if split not in dataset:
                continue
            
            split_data = dataset[split].select(range(min(max_samples, len(dataset[split]))))
            texts = split_data["inputs_pretokenized"]
            raw_labels = split_data["targets_pretokenized"]
            
            normalized_labels = normalize_sentiment_label(raw_labels)
            processed[split] = list(zip(texts, normalized_labels))
            
        return processed
    
    # Process datasets
    amazon_data = process_dataset(amazon_dataset, "Amazon", max_samples=10000)
    imdb_data = process_dataset(imdb_dataset, "IMDB", max_samples=2000)
    
    return amazon_data, imdb_data

def create_hf_datasets(amazon_data, imdb_data):
    def create_dataset_dict(data_dict, is_ood=False):
        datasets = {}
        for split, examples in data_dict.items():
            if examples:
                texts = [example[0] for example in examples]
                labels = [example[1] for example in examples]
                datasets[split] = Dataset.from_dict({
                    "text": texts,
                    "intent": labels,
                    "is_ood": [is_ood] * len(texts)
                })
        return DatasetDict(datasets)
    
    amazon_ds = create_dataset_dict(amazon_data, is_ood=False)
    imdb_ds = create_dataset_dict(imdb_data, is_ood=True)
    
    return amazon_ds, imdb_ds

def supervised_finetuning(model_name: str, amazon_ds: DatasetDict, output_dir: str):
    logger.info("Starting supervised fine-tuning...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    SPECIAL_TOKEN = "TASK_SENTIMENT_CLASSIFY"
    tokenizer.add_special_tokens({"additional_special_tokens": [SPECIAL_TOKEN]})
    model.resize_token_embeddings(len(tokenizer))
    
    def preprocess_function(batch):
        texts = [f"{SPECIAL_TOKEN} " + t for t in batch["text"]]
        model_inputs = tokenizer(texts, max_length=128, truncation=True, padding=False)
        labels = tokenizer(text_target=batch["intent"], max_length=16, truncation=True, padding=False)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs
    
    tokenized_dataset = amazon_ds.map(preprocess_function, batched=True, 
                                     remove_columns=amazon_ds["train"].column_names)
    print(f"amazon_ds tokenzied = {tokenized_dataset}")
    
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
    
    training_args = Seq2SeqTrainingArguments(
        output_dir=f"{output_dir}/sft_checkpoints",
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        warmup_steps=100,
        weight_decay=0.01,
        logging_steps=100,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="no",
        report_to=["wandb"],
        fp16=torch.cuda.is_available(),
        run_name="SFT-bart-sentiment",

    )
    
    wandb.watch(model, log="all", log_freq=100)
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["test"].select(range(1024)), 
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    trainer.train()
    
    sft_model_path = f"{output_dir}/sft_model"
    trainer.save_model(sft_model_path)
    tokenizer.save_pretrained(sft_model_path)
    
    return sft_model_path


@torch.no_grad()
def average_logprob_of_reference(
    model_base, tokenizer, input_ids, attention_mask, ref_texts, label_max_len=16, device=None
):
    """
    Returns per-sample mean log-prob of the reference label under teacher-forcing.
    Uses the base seq2seq model (no τ scaling) for a robust quality anchor.
    """
    if device is None:
        device = input_ids.device
    # Tokenize targets
    lab = tokenizer(
        list(ref_texts),
        max_length=label_max_len,
        truncation=True,
        padding=True,
        return_tensors="pt"
    )
    labels = lab["input_ids"].to(device)
    # Shift labels for decoder inputs
    decoder_input_ids = model_base.prepare_decoder_input_ids_from_labels(labels=labels)

    out = model_base(
        input_ids=input_ids.to(device),
        attention_mask=attention_mask.to(device),
        decoder_input_ids=decoder_input_ids,
        use_cache=False,
        output_hidden_states=False,
        output_attentions=False,
        return_dict=True,
    )
    # Cross-entropy per-token with label ignore_index=-100
    vocab_logits = out.logits  # [B, T, V]
    log_probs = torch.log_softmax(vocab_logits, dim=-1)
    # Build label mask and gather
    labels_shifted = labels[:, 1:].contiguous()
    log_probs_shifted = log_probs[:, :-1, :]  # align with next token
    mask = (labels_shifted != tokenizer.pad_token_id)
    # Gather log p(label_t)
    lp = log_probs_shifted.gather(-1, labels_shifted.unsqueeze(-1)).squeeze(-1)  # [B, T-1]
    # Mean over valid tokens per sample
    denom = mask.sum(dim=1).clamp_min(1)
    mean_lp = (lp * mask).sum(dim=1) / denom  # [B]
    return mean_lp  # higher is better


def compute_rewards(
    *,
    model,
    model_base,
    tokenizer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    reference_texts: List[str],
    is_ood: List[bool],
    logits_list: List[List[torch.Tensor]],
    h_0: float = 2.0,
    lambda_q: float = 1.0,
    lambda_c: float = 0.3,
    lambda_e: float = 0.2,
    margin: float = 0.5,
    beta: float = 0.3,
    normalize_rewards: bool = True,
    use_ema: bool = True,
    ema_alpha: float = 0.01,
    reward_state: Dict[str, float] | None = None,
    device: torch.device | str | None = None
) -> List[float]:
        """
        Compute per-sample PPO rewards that (a) DECREASE entropy on in-distribution (ID) examples
        and (b) INCREASE entropy on out-of-distribution (OOD) examples, with optional quality anchoring
        and contrastive gap shaping.
    
        Args:
            model:
                Policy model used during PPO rollouts. Expected to be a TRL wrapper
                (e.g., `BartWithTempAndValueHead`) exposing `.pretrained_model` for teacher-forcing.
            model_base:
                A base seq2seq model (no temperature/value head) used ONLY for computing ID quality
                via teacher-forced average log-prob on the reference text. If you pass the policy
                wrapper, this function internally uses `model.pretrained_model` as the base.
            tokenizer:
                Hugging Face tokenizer matching the base/policy model. Used for teacher forcing when
                computing average log-probability of reference texts (ID quality term).
            input_ids (torch.LongTensor, shape [B, T_in]):
                The encoder input IDs for the current batch used for teacher-forcing log-prob eval.
            attention_mask (torch.LongTensor, shape [B, T_in]):
                Attention mask aligned with `input_ids` for the teacher-forced evaluation.
            reference_texts (List[str], len = B):
                Per-sample reference strings. Used to compute ID quality (mean log-prob) under the
                base model. For OOD items you can pass empty strings; they are ignored.
            is_ood (List[bool], len = B):
                Boolean flags per sample. `False` = ID sample; `True` = OOD sample.
            logits_list (List[List[torch.Tensor]]):
                Generation-time token logits per sample (e.g., from `generate(..., return_dict_in_generate=True, output_scores=True)`).
                `logits_list[i]` is a list of length `T_out_i`, each element a tensor of shape [V].
                Used to compute mean sequence entropy per sample.
            h_0 (float, default=2.0):
                Initial EMA baseline for entropy when no history is available.
            lambda_q (float, default=1.0):
                Weight for the ID quality term (teacher-forced average log-prob on reference). Higher
                values push the policy to keep/gain likelihood on ID references.
            lambda_c (float, default=0.3):
                Weight for the ID entropy penalty. Higher values reduce entropy for ID samples.
            lambda_e (float, default=0.2):
                Weight for the OOD entropy bonus (relative to a running baseline). Higher values
                encourage higher entropy on OOD samples.
            margin (float, default=0.5):
                Desired (OOD - ID) entropy gap (in nats) for contrastive shaping.
            beta (float, default=0.3):
                Weight for contrastive gap shaping. If > 0, adds a reward that increases OOD entropy
                above (ID mean + margin) and decreases ID entropy below (OOD mean - margin).
            normalize_rewards (bool, default=True):
                If True, z-score normalize rewards within the batch and clamp to [-3, 3]. Helps PPO
                stability when the raw scales of Q and H differ.
            use_ema (bool, default=True):
                If True, maintain exponential moving averages (EMAs) of overall, ID, and OOD entropies
                to stabilize baselines and the contrastive gap.
            ema_alpha (float, default=0.01):
                Smoothing coefficient for EMAs. Larger values react faster to recent batches.
            reward_state (Dict[str, float] | None, default=None):
                Mutable state dict to carry EMAs across batches/epochs. Keys used/updated:
                  - "ema_H_all": EMA of overall entropy (float)
                  - "ema_id":    EMA of ID entropy (float)
                  - "ema_ood":   EMA of OOD entropy (float)
                Pass the same dict across training steps to preserve baselines. If None, a fresh dict
                is created and initialized from current batch stats (fallback to h_0 when absent).
            device (torch.device | str | None, default=None):
                Device on which computations are performed. If None, selects "cuda" when available.
    
        Returns:
            List[float]:
                Per-sample rewards (length B), detached from the graph, suitable for TRL/PPO
                (`ppo_trainer.step(...)` expects Python floats).
    
        Notes:
            • Reward composition:
                ID samples:   R = lambda_q * Q_id  -  lambda_c * H_id  (+ gap shaping if beta>0)
                OOD samples:  R = lambda_e * (H_ood - EMA(H_all))      (+ gap shaping if beta>0)
            • Gap shaping (beta>0) nudges (H_ood - H_id) ≳ margin by adding symmetric bonuses/penalties.
            • Scale alignment: If Q magnitudes differ a lot from H (nats), adjust lambda_q / lambda_c
              or enable normalization to keep PPO updates stable.
        """

    
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
        # 1) Per-sample mean sequence entropy from generation logits
        H_list = [calculate_sequence_entropy(token_logits) for token_logits in logits_list]
        H = torch.tensor(H_list, dtype=torch.float32, device=device)
    
        # 2) ID quality via teacher-forced mean log-prob under *base* model (no τ)
        mask_id = torch.tensor([not o for o in is_ood], device=device, dtype=torch.bool)
        Q = torch.zeros_like(H)  # default 0 for OOD rows
        if mask_id.any():
            id_idx = mask_id.nonzero(as_tuple=False).squeeze(-1)
            q_vals = average_logprob_of_reference(
                model_base=model.pretrained_model,   # base seq2seq
                tokenizer=tokenizer,
                input_ids=input_ids[id_idx],
                attention_mask=attention_mask[id_idx],
                ref_texts=[reference_texts[i] for i in id_idx.tolist()],
                device=device,
            )
            Q[mask_id] = q_vals  # higher is better
    
        # 3) EMA baselines for H
        if reward_state is None:
            reward_state = {}
        ema_H_all = reward_state.get("ema_H_all", float(h_0))
        curr_H_mean = float(H.mean().detach().cpu()) if H.numel() > 0 else float(h_0)
        if use_ema:
            ema_H_all = (1.0 - ema_alpha) * ema_H_all + ema_alpha * curr_H_mean
        reward_state["ema_H_all"] = ema_H_all
        h_baseline = torch.tensor(ema_H_all, device=device)
    
        mask_ood = ~mask_id
        has_id, has_ood = bool(mask_id.any()), bool(mask_ood.any())
        mean_id_curr  = float(H[mask_id].mean().detach().cpu())  if has_id else None
        mean_ood_curr = float(H[mask_ood].mean().detach().cpu()) if has_ood else None
        ema_id  = reward_state.get("ema_id",  mean_id_curr if mean_id_curr is not None else h_0)
        ema_ood = reward_state.get("ema_ood", mean_ood_curr if mean_ood_curr is not None else h_0)
        if use_ema:
            if mean_id_curr  is not None: ema_id  = (1-ema_alpha)*ema_id  + ema_alpha*mean_id_curr
            if mean_ood_curr is not None: ema_ood = (1-ema_alpha)*ema_ood + ema_alpha*mean_ood_curr
        reward_state["ema_id"]  = ema_id
        reward_state["ema_ood"] = ema_ood
        mean_id  = torch.tensor(ema_id,  device=device)
        mean_ood = torch.tensor(ema_ood, device=device)
    
        # 4) Base rewards
        R = torch.zeros_like(H)
        if has_id:
            # NOTE: Q is log-prob; you can scale/center it if magnitudes differ from H
            R[mask_id] = (lambda_q * Q[mask_id]) - (lambda_c * H[mask_id])
        if has_ood:
            R[mask_ood] = lambda_e * (H[mask_ood] - h_baseline)
    
        # 5) Contrastive shaping to enforce gap(H_ood - H_id) ≳ margin
        if has_id and has_ood and beta > 0.0:
            gap_bonus = torch.zeros_like(H)
            gap_bonus[mask_ood] = H[mask_ood] - (mean_id + margin)
            gap_bonus[mask_id]  = (mean_ood - margin) - H[mask_id]
            R = R + beta * gap_bonus
    
        # 6) Optional per-batch z-score
        if normalize_rewards and R.numel() > 1:
            mean = R.mean()
            std  = R.std().clamp_min(1e-6)
            R = (R - mean) / std
            R = R.clamp(-3.0, 3.0)
        return R.detach().tolist()


def rl_finetuning(sft_model_path: str, amazon_ds: DatasetDict, imdb_ds: DatasetDict, output_dir: str):
    logger.info("Starting RL fine-tuning with entropy-aware rewards...")
    
    tokenizer = AutoTokenizer.from_pretrained(sft_model_path)
    model = BartWithTempAndValueHead.from_pretrained(sft_model_path)
    ref_model = AutoModelForSeq2SeqLMWithValueHead.from_pretrained(sft_model_path)
    
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_model.eval()
    
    # Prepare combined dataset
    id_data = amazon_ds["train"].select(range(min(2000, len(amazon_ds["train"]))))
    ood_data = imdb_ds["train"].select(range(min(1000, len(imdb_ds["train"]))))
    
    # Rename columns for consistency
    id_data = id_data.rename_column("intent", "reference")
    ood_data = ood_data.rename_column("intent", "reference")
    
    full_ds = concatenate_datasets([id_data, ood_data]).shuffle(seed=42)
    
    SPECIAL_TOKEN = "TASK_SENTIMENT_CLASSIFY"
    
    def tokenize_fn(examples):
        texts = [f"{SPECIAL_TOKEN} " + t for t in examples["text"]]
        return tokenizer(texts, truncation=True, max_length=128)

    tokenized = full_ds.map(tokenize_fn, batched=True)
    tokenized = tokenized.filter(lambda ex: len(ex["input_ids"]) > 0)
    
    ppo_dataset = tokenized.select_columns(["input_ids", "attention_mask", "reference", "is_ood"])
    ppo_dataset = ppo_dataset.flatten_indices().with_format("python")
    
    config = PPOConfig(
        learning_rate=3e-6,
        batch_size=32,
        mini_batch_size=16,
        ppo_epochs=2,
        init_kl_coef=0.4,
        cliprange=0.2,
        target_kl=0.01,            # enable adaptive KL control if available

    )
    
    class RLDataCollator:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer
        
        def __call__(self, features):
            refs = [f["reference"] for f in features]
            ood = [bool(f["is_ood"]) for f in features]
            
            input_ids = [f["input_ids"] for f in features]
            attention_mask = [f["attention_mask"] for f in features]
            
            # Pad sequences
            max_len = max(len(ids) for ids in input_ids)
            padded_input_ids = []
            padded_attention_mask = []
            
            for ids, mask in zip(input_ids, attention_mask):
                pad_len = max_len - len(ids)
                padded_input_ids.append(ids + [self.tokenizer.pad_token_id] * pad_len)
                padded_attention_mask.append(mask + [0] * pad_len)
            
            return {
                "input_ids": torch.tensor(padded_input_ids),
                "attention_mask": torch.tensor(padded_attention_mask),
                "reference": refs,
                "is_ood": ood
            }
    
    data_collator = RLDataCollator(tokenizer)
    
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
    
    rouge = evaluate.load("rouge")
    # turn sampling off to stabilize entropy measurements
    gen_kwargs = {
        "min_length": 5,
        "top_k": 0,
        "top_p": 1.0,
        "num_beams": 1,
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id,
        "max_new_tokens": 32,
        "output_scores": True,
        "return_dict_in_generate": True,
    }
    
    model.train()
    for epoch in range(config.ppo_epochs):
        for batch in tqdm(ppo_trainer.dataloader, desc=f"PPO Epoch {epoch+1}"):
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            
            # Generate responses
            out = model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)
            response_tensors = out.sequences
            response_texts = tokenizer.batch_decode(response_tensors, skip_special_tokens=True)
            
            # Collect logits for entropy calculation
            batch_logits = []
            B = input_ids.size(0)
            T = len(out.scores)
            for b in range(B):
                tokenwise = [out.scores[t][b, :] for t in range(T)]
                batch_logits.append(tokenwise)

            
            
            # Compute rewards
            refs = batch["reference"]
            is_ood_flags = batch["is_ood"]

            reward_state = getattr(ppo_trainer, "_reward_state", {})  # persist across steps

            R = compute_rewards(
                model=model,
                model_base=model.pretrained_model,     # base seq2seq (no τ)
                tokenizer=tokenizer,
                input_ids=input_ids,
                attention_mask=attention_mask,
                reference_texts=refs,                  # list[str]
                is_ood=is_ood_flags,                   # list[bool]
                logits_list=batch_logits,
                h_0=2.0, lambda_q=1.0, lambda_c=2.0, lambda_e=0.2,
                margin=0.5, beta=2.0, normalize_rewards=True,
                use_ema=True, ema_alpha=0.01,
                reward_state=reward_state,
                device=input_ids.device)
            
            ppo_trainer._reward_state = reward_state  # stash back
        
            reward_tensors = [torch.tensor(r, dtype=torch.float32, device=input_ids.device) for r in R]
            clipped_reward_tensors = [torch.clamp(r, -3.0, 3.0) for r in reward_tensors]
            query_tensors = [q for q in input_ids]
            response_tensors = [r for r in out.sequences]
        
            stats = ppo_trainer.step(query_tensors, response_tensors, clipped_reward_tensors)
            
            if stats:
                wandb.log(stats)

            with torch.no_grad():
                tau = model._predict_tau(input_ids, attention_mask)  # [B]
            wlog = {
                "tau/min": float(tau.min().item()),
                "tau/median": float(tau.median().item()),
                "tau/max": float(tau.max().item()),
                "tau/hist": wandb.Histogram(tau.detach().cpu().numpy()),
            }
            wandb.log(wlog)
    
    rl_model_path = f"{output_dir}/rl_model"
    model.save_pretrained(rl_model_path)
    tokenizer.save_pretrained(rl_model_path)
    
    return rl_model_path

def compute_entropy_distributions(model, tokenizer, dataset, batch_size=16, max_samples=100):
    model.eval()
    device = next(model.parameters()).device
    
    entropies = []
    num_samples = 0
    
    for i in tqdm(range(0, len(dataset), batch_size), desc="Computing entropies"):
        if num_samples >= max_samples:
            break
        num_samples += batch_size
        batch_examples = dataset.select(range(i, min(i + batch_size, len(dataset))))
        
        input_texts = [f"TASK_SENTIMENT_CLASSIFY {text}" for text in batch_examples["text"]]
        inputs = tokenizer(input_texts, return_tensors="pt", padding=True, 
                         truncation=True, max_length=128)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=20, output_scores=True,
                                   return_dict_in_generate=True, do_sample=False, num_beams=1)
            
            if outputs.scores:
                for j in range(len(batch_examples)):
                    tokenwise = [scores[j, :] for scores in outputs.scores]
                    entropy = calculate_sequence_entropy(tokenwise)
                    entropies.append(entropy)
            else:
                entropies.extend([0.0] * len(batch_examples))
    
    return entropies

def evaluate_and_plot(rl_model_path: str, amazon_ds: DatasetDict, imdb_ds: DatasetDict, output_dir: str):
    logger.info("Evaluating entropy distributions...")
    
    tokenizer = AutoTokenizer.from_pretrained(rl_model_path)
    model = BartWithTempAndValueHead.from_pretrained(rl_model_path)
    
    # Compute entropy distributions
    id_entropies = compute_entropy_distributions(model, tokenizer, amazon_ds["test"])
    ood_entropies = compute_entropy_distributions(model, tokenizer, imdb_ds["test"])
    
    # Plot results
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.hist(id_entropies, bins=30, alpha=0.7, label='Amazon (ID)', color='blue', density=True)
    plt.hist(ood_entropies, bins=30, alpha=0.7, label='IMDB (OOD)', color='red', density=True)
    plt.xlabel('Mean Token Entropy')
    plt.ylabel('Density')
    plt.title('Entropy Distributions After RL Fine-tuning')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    sns.boxplot(data=[id_entropies, ood_entropies], 
                palette=['blue', 'red'])
    plt.xticks([0, 1], ['Amazon (ID)', 'IMDB (OOD)'])
    plt.ylabel('Mean Token Entropy')
    plt.title('Entropy Box Plot')
    
    plt.tight_layout()
    plot_path = f"{output_dir}/entropy_distributions.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    # Log statistics
    id_mean, id_std = np.mean(id_entropies), np.std(id_entropies)
    ood_mean, ood_std = np.mean(ood_entropies), np.std(ood_entropies)
    
    logger.info(f"ID (Amazon) entropy: {id_mean:.4f} ± {id_std:.4f}")
    logger.info(f"OOD (IMDB) entropy: {ood_mean:.4f} ± {ood_std:.4f}")
    
    wandb.log({
        "id_entropy_mean": id_mean,
        "id_entropy_std": id_std,
        "ood_entropy_mean": ood_mean,
        "ood_entropy_std": ood_std,
        "entropy_plot": wandb.Image(plot_path)
    })
    
    return {
        "id_entropies": id_entropies,
        "ood_entropies": ood_entropies,
        "id_stats": {"mean": id_mean, "std": id_std},
        "ood_stats": {"mean": ood_mean, "std": ood_std}
    }

def main():
    set_seed(42)
    
    cache_dir = "/home/ec2-user/SageMaker/paper_eval/rl_eval/cache_dir"
    output_dir = "/home/ec2-user/SageMaker/paper_eval/rl_eval/entropy_rl_output"
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    wandb.init(project="entropy-aware-rl", name="bart-sentiment-entropy-rl")
    
    logger.info("=== Entropy-Aware RL Fine-tuning on Sentiment Analysis ===")
    
    # Step 1: Prepare datasets
    amazon_data, imdb_data = prepare_datasets(cache_dir)
    amazon_ds, imdb_ds = create_hf_datasets(amazon_data, imdb_data)
    
    logger.info(f"Amazon dataset: {amazon_ds}")
    logger.info(f"IMDB dataset: {imdb_ds}")
    
    # Step 2: Supervised fine-tuning
    print("STARTING SFT") 
    model_name = "facebook/bart-base"
    #sft_model_path = supervised_finetuning(model_name, amazon_ds, output_dir)
    sft_model_path = f"{output_dir}/sft_model"
    #logger.info(f"SFT model saved to: {sft_model_path}")


    
    # Step 3: RL fine-tuning with entropy-aware rewards
    print("STARTING RL POST TRAINING") 
    rl_model_path = rl_finetuning(sft_model_path, amazon_ds, imdb_ds, output_dir)
    # rl_model_path = f"{output_dir}/rl_model"
    logger.info(f"RL model saved to: {rl_model_path}")


    print("Computing SFT Model Output Entropies")
    sft_model = AutoModelForSeq2SeqLM.from_pretrained(sft_model_path)
    tokenizer = AutoTokenizer.from_pretrained(sft_model_path)  # Add this line
    sft_id_entropies = compute_entropy_distributions(sft_model, tokenizer, amazon_ds["test"])
    sft_ood_entropies = compute_entropy_distributions(sft_model, tokenizer, imdb_ds["test"])

    print("Computing RL Model Output Entropies")
    rl_model = BartWithTempAndValueHead.from_pretrained(rl_model_path)
    rl_id_entropies = compute_entropy_distributions(rl_model, tokenizer, amazon_ds["test"])
    rl_ood_entropies = compute_entropy_distributions(rl_model, tokenizer, imdb_ds["test"])

    print("GENERATING PLOTS")
    # Plot comparison
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.hist(sft_id_entropies, bins=30, alpha=0.7, label='SFT', color='blue')
    plt.hist(rl_id_entropies, bins=30, alpha=0.7, label='RL', color='orange')
    plt.xlabel('Mean Token Entropy')
    plt.ylabel('Density')
    plt.title('ID (Amazon) Entropy: SFT vs RL')
    plt.legend()

    plt.subplot(1, 3, 2)
    plt.hist(sft_ood_entropies, bins=30, alpha=0.7, label='SFT', color='red')
    plt.hist(rl_ood_entropies, bins=30, alpha=0.7, label='RL', color='purple')
    plt.xlabel('Mean Token Entropy')
    plt.ylabel('Density')
    plt.title('OOD (IMDB) Entropy: SFT vs RL')
    plt.legend()
    
    plt.subplot(1, 3, 3)
    # Summary comparison
    sft_id_mean, sft_ood_mean = np.mean(sft_id_entropies), np.mean(sft_ood_entropies)
    rl_id_mean, rl_ood_mean = np.mean(rl_id_entropies), np.mean(rl_ood_entropies)
    
    x = ['SFT', 'RL']
    id_means = [sft_id_mean, rl_id_mean]
    ood_means = [sft_ood_mean, rl_ood_mean]
    
    x_pos = np.arange(len(x))
    plt.bar(x_pos - 0.2, id_means, 0.4, label='ID (Amazon)', color='blue', alpha=0.7)
    plt.bar(x_pos + 0.2, ood_means, 0.4, label='OOD (IMDB)', color='red', alpha=0.7)
    plt.xlabel('Model Stage')
    plt.ylabel('Mean Entropy')
    plt.title('Mean Entropy Comparison')
    plt.xticks(x_pos, x)
    plt.legend()
    
    plt.tight_layout()
    comparison_plot_path = f"{output_dir}/entropy_comparison_sft_vs_rl.png"
    plt.savefig(comparison_plot_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    # Log the comparison stats
    wandb.log({
        "sft_id_entropy_mean": sft_id_mean,
        "sft_ood_entropy_mean": sft_ood_mean,
        "rl_id_entropy_mean": rl_id_mean,
        "rl_ood_entropy_mean": rl_ood_mean,
        "entropy_delta_id": rl_id_mean - sft_id_mean,
        "entropy_delta_ood": rl_ood_mean - sft_ood_mean,
        "entropy_comparison_plot": wandb.Image(comparison_plot_path)
    })
    
    logger.info("=== SFT vs RL Entropy Comparison ===")
    logger.info(f"SFT - ID: {sft_id_mean:.4f}, OOD: {sft_ood_mean:.4f}")
    logger.info(f"RL  - ID: {rl_id_mean:.4f}, OOD: {rl_ood_mean:.4f}")
    logger.info(f"Change - ID: {rl_id_mean - sft_id_mean:+.4f}, OOD: {rl_ood_mean - sft_ood_mean:+.4f}")
        
    # Step 4: Evaluate entropy distributions
    results = evaluate_and_plot(rl_model_path, amazon_ds, imdb_ds, output_dir)
    
    logger.info("=== Training Complete ===")
    logger.info(f"Final ID entropy: {results['id_stats']['mean']:.4f}")
    logger.info(f"Final OOD entropy: {results['ood_stats']['mean']:.4f}")
    
    wandb.finish()

if __name__ == "__main__":
    main()