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
    logger.info("Loading MRPC and QQP datasets...")
    
    # Load paraphrasing datasets
    mrpc_dataset = load_dataset("glue", "mrpc", cache_dir=cache_dir)
    qqp_dataset = load_dataset("glue", "qqp", cache_dir=cache_dir)
    qqp_dataset = qqp_dataset.rename_column("question1", "sentence1")
    qqp_dataset = qqp_dataset.rename_column("question2", "sentence2")
    
    def process_paraphrase_dataset(dataset, name, max_samples=5000):
        """Process paraphrasing datasets into (input, target) format"""
        processed = {}
        for split in ["train", "validation"]:  # GLUE uses 'validation' not 'test'
            if split not in dataset:
                continue
            
            split_data = dataset[split]
            if len(split_data) > max_samples:
                split_data = split_data.select(range(max_samples))
            
            examples = []
            for item in split_data:
                # Create input: "sentence1: <s1> sentence2: <s2>"
                input_text = f"sentence1: {item['sentence1']} sentence2: {item['sentence2']}"
                
                # Target is the paraphrase label
                label = "equivalent" if item['label'] == 1 else "not_equivalent"
                
                examples.append((input_text, label))
            
            # Map 'validation' to 'test' for consistency with original code
            processed_split = 'test' if split == 'validation' else split
            processed[processed_split] = examples
            
        return processed
    
    # Process datasets
    mrpc_data = process_paraphrase_dataset(mrpc_dataset, "MRPC", max_samples=3000)
    qqp_data = process_paraphrase_dataset(qqp_dataset, "QQP", max_samples=10000)
    
    logger.info(f"MRPC samples - train: {len(mrpc_data.get('train', []))}, test: {len(mrpc_data.get('test', []))}")
    logger.info(f"QQP samples - train: {len(qqp_data.get('train', []))}, test: {len(qqp_data.get('test', []))}")
    
    return mrpc_data, qqp_data

def create_hf_datasets(mrpc_data, qqp_data):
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
    
    mrpc_ds = create_dataset_dict(mrpc_data, is_ood=False)
    qqp_ds = create_dataset_dict(qqp_data, is_ood=True)
    
    return mrpc_ds, qqp_ds

def supervised_finetuning(model_name: str, mrpc_ds: DatasetDict, output_dir: str):
    logger.info("Starting supervised fine-tuning on MRPC...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    SPECIAL_TOKEN = "TASK_PARAPHRASE_DETECT"
    tokenizer.add_special_tokens({"additional_special_tokens": [SPECIAL_TOKEN]})
    model.resize_token_embeddings(len(tokenizer))
    
    def preprocess_function(batch):
        texts = [f"{SPECIAL_TOKEN} " + t for t in batch["text"]]
        model_inputs = tokenizer(texts, max_length=256, truncation=True, padding=False)
        labels = tokenizer(text_target=batch["intent"], max_length=16, truncation=True, padding=False)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs
    
    tokenized_dataset = mrpc_ds.map(preprocess_function, batched=True, 
                                     remove_columns=mrpc_ds["train"].column_names)
    logger.info(f"MRPC tokenized: {tokenized_dataset}")
    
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
        run_name="SFT-bart-paraphrase",
    )
    
    wandb.watch(model, log="all", log_freq=100)
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["test"].select(range(min(500, len(tokenized_dataset["test"])))), 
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
        R = R.clamp(-2.0, 2.0)  # Reduced from [-3, 3] for more conservative rewards
    
    return R.detach().tolist()

def rl_finetuning(sft_model_path: str, mrpc_ds: DatasetDict, qqp_ds: DatasetDict, output_dir: str):
    logger.info("Starting RL fine-tuning with entropy-aware rewards...")
    
    tokenizer = AutoTokenizer.from_pretrained(sft_model_path)
    model = BartWithTempAndValueHead.from_pretrained(sft_model_path)
    ref_model = AutoModelForSeq2SeqLMWithValueHead.from_pretrained(sft_model_path)
    
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_model.eval()
    
    # Prepare combined dataset
    id_data = mrpc_ds["train"].select(range(min(2000, len(mrpc_ds["train"]))))
    ood_data = qqp_ds["train"].select(range(min(2000, len(qqp_ds["train"]))))
    
    logger.info(f"RL Training - ID samples: {len(id_data)}, OOD samples: {len(ood_data)}")
    
    # Rename columns for consistency
    id_data = id_data.rename_column("intent", "reference")
    ood_data = ood_data.rename_column("intent", "reference")
    
    full_ds = concatenate_datasets([id_data, ood_data]).shuffle(seed=42)
    
    # Verify balance
    num_id = sum(1 for x in full_ds if not x["is_ood"])
    num_ood = sum(1 for x in full_ds if x["is_ood"])
    logger.info(f"Combined dataset - ID: {num_id}, OOD: {num_ood}, Total: {len(full_ds)}")
    
    SPECIAL_TOKEN = "TASK_PARAPHRASE_DETECT"
    
    def tokenize_fn(examples):
        texts = [f"{SPECIAL_TOKEN} " + t for t in examples["text"]]
        return tokenizer(texts, truncation=True, max_length=256)

    tokenized = full_ds.map(tokenize_fn, batched=True)
    tokenized = tokenized.filter(lambda ex: len(ex["input_ids"]) > 0)
    
    ppo_dataset = tokenized.select_columns(["input_ids", "attention_mask", "reference", "is_ood"])
    ppo_dataset = ppo_dataset.flatten_indices().with_format("python")
    
    config = PPOConfig(
        learning_rate=1e-6,           # Reduced from 3e-6
        batch_size=32,
        mini_batch_size=8,             # Reduced from 16 for more stable updates
        ppo_epochs=1,                  # Reduced from 2 to prevent overoptimization
        init_kl_coef=0.1,              # Increased from 0.4 for stronger KL penalty
        cliprange=0.15,                # Reduced from 0.2 for more conservative updates
        target_kl=0.02,                # Increased from 0.01 for early stopping
        kl_penalty="kl",               # Use KL penalty (default)
        adap_kl_ctrl=True,             # Enable adaptive KL control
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
        "min_length": 2,
        "top_k": 0,
        "top_p": 1.0,
        "num_beams": 1,
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id,
        "max_new_tokens": 16,
        "output_scores": True,
        "return_dict_in_generate": True,
    }
    
    model.train()
    total_epochs = 3  # Total training epochs across all PPO epochs
    for epoch in range(total_epochs):
        for batch_idx, batch in enumerate(tqdm(ppo_trainer.dataloader, desc=f"PPO Epoch {epoch+1}/{total_epochs}")):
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

            reward_state = getattr(ppo_trainer, "_reward_state", {})

            R = compute_rewards(
                model=model,
                model_base=model.pretrained_model,
                tokenizer=tokenizer,
                input_ids=input_ids,
                attention_mask=attention_mask,
                reference_texts=refs,
                is_ood=is_ood_flags,
                logits_list=batch_logits,
                h_0=2.0, 
                lambda_q=0.3,          # Further reduced - quality anchor shouldn't dominate
                lambda_c=1.5,          # Increased - stronger entropy penalty for ID
                lambda_e=0.5,          # Increased - stronger entropy bonus for OOD
                margin=0.5,            # Increased back - we want clear separation
                beta=1.0,              # Increased - stronger contrastive pressure
                normalize_rewards=True,
                use_ema=True, 
                ema_alpha=0.01,
                reward_state=reward_state,
                device=input_ids.device)
            
            ppo_trainer._reward_state = reward_state
        
            reward_tensors = [torch.tensor(r, dtype=torch.float32, device=input_ids.device) for r in R]
            clipped_reward_tensors = [torch.clamp(r, -2.0, 2.0) for r in reward_tensors]  # Reduced clipping range
            query_tensors = [q for q in input_ids]
            response_tensors = [r for r in out.sequences]
        
            # Log reward statistics BEFORE ppo step
            reward_stats = {
                'reward/mean': float(np.mean(R)),
                'reward/std': float(np.std(R)),
                'reward/min': float(np.min(R)),
                'reward/max': float(np.max(R)),
                'reward/mean_id': float(np.mean([R[i] for i in range(len(R)) if not is_ood_flags[i]])) if any(not o for o in is_ood_flags) else 0.0,
                'reward/mean_ood': float(np.mean([R[i] for i in range(len(R)) if is_ood_flags[i]])) if any(is_ood_flags) else 0.0,
            }
            
            # Log entropy statistics
            H_list = [calculate_sequence_entropy(logits) for logits in batch_logits]
            entropy_stats = {
                'entropy/mean': float(np.mean(H_list)),
                'entropy/mean_id': float(np.mean([H_list[i] for i in range(len(H_list)) if not is_ood_flags[i]])) if any(not o for o in is_ood_flags) else 0.0,
                'entropy/mean_ood': float(np.mean([H_list[i] for i in range(len(H_list)) if is_ood_flags[i]])) if any(is_ood_flags) else 0.0,
            }
            
            wandb.log({**reward_stats, **entropy_stats})
            
            stats = ppo_trainer.step(query_tensors, response_tensors, clipped_reward_tensors)
            
            if stats:
                # Add KL monitoring
                if 'objective/kl' in stats:
                    kl_div = stats['objective/kl']
                    if kl_div < -10.0:  # Early warning
                        logger.warning(f"KL divergence becoming very negative: {kl_div:.2f}")
                    
                    # Emergency stop if KL becomes extremely negative
                    if kl_div < -200.0:
                        logger.error(f"KL divergence critically negative: {kl_div:.2f}. Stopping training.")
                        break
                
                wandb.log(stats)

            with torch.no_grad():
                tau = model._predict_tau(input_ids, attention_mask)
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
        
        input_texts = [f"TASK_PARAPHRASE_DETECT {text}" for text in batch_examples["text"]]
        inputs = tokenizer(input_texts, return_tensors="pt", padding=True, 
                         truncation=True, max_length=256)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=16, output_scores=True,
                                   return_dict_in_generate=True, do_sample=False, num_beams=1)
            
            if outputs.scores:
                for j in range(len(batch_examples)):
                    tokenwise = [scores[j, :] for scores in outputs.scores]
                    entropy = calculate_sequence_entropy(tokenwise)
                    entropies.append(entropy)
            else:
                entropies.extend([0.0] * len(batch_examples))
    
    return entropies

def evaluate_and_plot(rl_model_path: str, mrpc_ds: DatasetDict, qqp_ds: DatasetDict, output_dir: str):
    logger.info("Evaluating entropy distributions...")
    
    tokenizer = AutoTokenizer.from_pretrained(rl_model_path)
    model = BartWithTempAndValueHead.from_pretrained(rl_model_path)
    
    # Compute entropy distributions
    id_entropies = compute_entropy_distributions(model, tokenizer, mrpc_ds["test"])
    ood_entropies = compute_entropy_distributions(model, tokenizer, qqp_ds["test"])
    
    # Plot results
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.hist(id_entropies, bins=30, alpha=0.7, label='MRPC (ID)', color='blue', density=True)
    plt.hist(ood_entropies, bins=30, alpha=0.7, label='QQP (OOD)', color='red', density=True)
    plt.xlabel('Mean Token Entropy')
    plt.ylabel('Density')
    plt.title('Entropy Distributions After RL Fine-tuning')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    sns.boxplot(data=[id_entropies, ood_entropies], 
                palette=['blue', 'red'])
    plt.xticks([0, 1], ['MRPC (ID)', 'QQP (OOD)'])
    plt.ylabel('Mean Token Entropy')
    plt.title('Entropy Box Plot')
    
    plt.tight_layout()
    plot_path = f"{output_dir}/entropy_distributions.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    # Log statistics
    id_mean, id_std = np.mean(id_entropies), np.std(id_entropies)
    ood_mean, ood_std = np.mean(ood_entropies), np.std(ood_entropies)
    
    logger.info(f"ID (MRPC) entropy: {id_mean:.4f} ± {id_std:.4f}")
    logger.info(f"OOD (QQP) entropy: {ood_mean:.4f} ± {ood_std:.4f}")
    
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
    output_dir = "/home/ec2-user/SageMaker/paper_eval/rl_eval/entropy_rl_output_paraphrase"
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    wandb.init(project="entropy-aware-rl-paraphrase", name="bart-paraphrase-entropy-rl")
    
    logger.info("=== Entropy-Aware RL Fine-tuning on Paraphrase Detection ===")
    
    # Step 1: Prepare datasets
    mrpc_data, qqp_data = prepare_datasets(cache_dir)
    mrpc_ds, qqp_ds = create_hf_datasets(mrpc_data, qqp_data)
    
    logger.info(f"MRPC dataset: {mrpc_ds}")
    logger.info(f"QQP dataset: {qqp_ds}")
    
    # Step 2: Supervised fine-tuning on MRPC
    print("STARTING SFT ON MRPC") 
    model_name = "facebook/bart-base"
    sft_model_path = supervised_finetuning(model_name, mrpc_ds, output_dir)
    # sft_model_path = f"{output_dir}/sft_model"
    logger.info(f"SFT model saved to: {sft_model_path}")
    
    # Step 3: RL fine-tuning with entropy-aware rewards
    print("STARTING RL POST TRAINING") 
    rl_model_path = rl_finetuning(sft_model_path, mrpc_ds, qqp_ds, output_dir)
    # rl_model_path = f"{output_dir}/rl_model"
    logger.info(f"RL model saved to: {rl_model_path}")

    print("Computing SFT Model Output Entropies")
    sft_model = AutoModelForSeq2SeqLM.from_pretrained(sft_model_path)
    tokenizer = AutoTokenizer.from_pretrained(sft_model_path)
    sft_id_entropies = compute_entropy_distributions(sft_model, tokenizer, mrpc_ds["test"])
    sft_ood_entropies = compute_entropy_distributions(sft_model, tokenizer, qqp_ds["test"])

    print("Computing RL Model Output Entropies")
    rl_model = BartWithTempAndValueHead.from_pretrained(rl_model_path)
    rl_id_entropies = compute_entropy_distributions(rl_model, tokenizer, mrpc_ds["test"])
    rl_ood_entropies = compute_entropy_distributions(rl_model, tokenizer, qqp_ds["test"])

    print("GENERATING PLOTS")
    # Plot comparison
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.hist(sft_id_entropies, bins=30, alpha=0.7, label='SFT', color='blue')
    plt.hist(rl_id_entropies, bins=30, alpha=0.7, label='RL', color='orange')
    plt.xlabel('Mean Token Entropy')
    plt.ylabel('Density')
    plt.title('ID (MRPC) Entropy: SFT vs RL')
    plt.legend()

    plt.subplot(1, 3, 2)
    plt.hist(sft_ood_entropies, bins=30, alpha=0.7, label='SFT', color='red')
    plt.hist(rl_ood_entropies, bins=30, alpha=0.7, label='RL', color='purple')
    plt.xlabel('Mean Token Entropy')
    plt.ylabel('Density')
    plt.title('OOD (QQP) Entropy: SFT vs RL')
    plt.legend()
    
    plt.subplot(1, 3, 3)
    # Summary comparison
    sft_id_mean, sft_ood_mean = np.mean(sft_id_entropies), np.mean(sft_ood_entropies)
    rl_id_mean, rl_ood_mean = np.mean(rl_id_entropies), np.mean(rl_ood_entropies)
    
    x = ['SFT', 'RL']
    id_means = [sft_id_mean, rl_id_mean]
    ood_means = [sft_ood_mean, rl_ood_mean]
    
    x_pos = np.arange(len(x))
    plt.bar(x_pos - 0.2, id_means, 0.4, label='ID (MRPC)', color='blue', alpha=0.7)
    plt.bar(x_pos + 0.2, ood_means, 0.4, label='OOD (QQP)', color='red', alpha=0.7)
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
    results = evaluate_and_plot(rl_model_path, mrpc_ds, qqp_ds, output_dir)
    
    logger.info("=== Training Complete ===")
    logger.info(f"Final ID entropy: {results['id_stats']['mean']:.4f}")
    logger.info(f"Final OOD entropy: {results['ood_stats']['mean']:.4f}")
    
    wandb.finish()

if __name__ == "__main__":
    main()