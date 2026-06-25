#!/usr/bin/env python

import os
import numpy as np
import torch
import torch.nn as nn
import wandb
from typing import List, Dict, Tuple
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

def download_and_prepare_data(cache_dir: str, data_split: str = "plus") -> Tuple[Dict, Dict]:
    """Download and prepare CLINC150 dataset"""
    logger.info("Loading CLINC150 dataset...")

    # Load the dataset from HuggingFace
    dataset = load_dataset("clinc_oos", data_split, cache_dir=cache_dir)

    # Domain mapping
    domains_map = {
        "banking": ["balance", "pay_bill", "bill_balance", "bill_due", "transfer",
                    "order_checks", "freeze_account", "routing", "pin_change",
                    "report_fraud", "account_blocked", "spending_history",
                    "transactions", "interest_rate", "min_payment"],
        "travel": ["book_flight", "book_hotel", "cancel_reservation",
                   "flight_status", "carry_on_rules", "travel_suggestion"],
        "utility": ["pay_bill", "bill_balance", "bill_due", "schedule_maintenance",
                    "report_outage", "order_checks"],
        "work": ["schedule_meeting", "accept_reservations", "cancel_reservation"],
        "auto_and_commute": ["traffic", "directions", "uber", "schedule_maintenance"],
        "small_talk": ["greeting", "goodbye", "thank_you", "how_are_you"],
        "meta": ["repeat", "whisper_mode", "user_name", "reset_settings"],
        "home": ["smart_home", "play_music", "lights_on", "lights_off"],
        "credit_cards": ["report_fraud", "bill_balance", "pay_bill", "replacement_card_duration"],
        "kitchen_and_dining": ["recipe", "restaurant_suggestion", "nutrition_info"],
    }

    # Create intent to domain mapping
    intent_to_domain = {}
    for domain, intents in domains_map.items():
        for intent in intents:
            intent_to_domain[intent] = domain

    # Process the dataset
    data_full = {}
    oos_data = {}

    for split in ["train", "validation", "test"]:
        split_data = []
        oos_split_data = []

        for example in dataset[split]:
            text = example["text"]
            intent = example["intent"]

            if intent == 150:  # OOS intent
                oos_split_data.append([text, "oos"])
            else:
                # Map numeric intent to string intent
                intent_names = dataset["train"].features["intent"].names
                intent_str = intent_names[intent]
                split_data.append([text, intent_str])

        data_full[split] = split_data
        oos_data[split] = oos_split_data

    logger.info(f"In-domain samples - train: {len(data_full['train'])}, validation: {len(data_full['validation'])}, test: {len(data_full['test'])}")
    logger.info(f"OOS samples - train: {len(oos_data['train'])}, validation: {len(oos_data['validation'])}, test: {len(oos_data['test'])}")

    return data_full, oos_data

def prepare_datasets(data_full: Dict, oos_data: Dict, domain: str = "banking") -> Tuple[DatasetDict, DatasetDict]:
    """Prepare datasets for training - filtering by domain if specified"""
    
    # Domain definitions
    domains = {
        "banking": ["balance", "pay_bill", "bill_balance", "bill_due", "transfer",
                    "order_checks", "freeze_account", "routing", "pin_change",
                    "report_fraud", "account_blocked", "spending_history",
                    "transactions", "interest_rate", "min_payment"],
        "travel": ["book_flight", "book_hotel", "cancel_reservation",
                   "flight_status", "carry_on_rules", "travel_suggestion"],
        "utility": ["pay_bill", "bill_balance", "bill_due", "schedule_maintenance",
                    "report_outage", "order_checks"],
        "work": ["schedule_meeting", "accept_reservations", "cancel_reservation"],
        "auto_and_commute": ["traffic", "directions", "uber", "schedule_maintenance"],
        "small_talk": ["greeting", "goodbye", "thank_you", "how_are_you"],
        "meta": ["repeat", "whisper_mode", "user_name", "reset_settings"],
        "home": ["smart_home", "play_music", "lights_on", "lights_off"],
        "credit_cards": ["report_fraud", "bill_balance", "pay_bill", "replacement_card_duration"],
        "kitchen_and_dining": ["recipe", "restaurant_suggestion", "nutrition_info"],
    }

    if domain != "all":
        # Create intent to domain mapping
        intent_to_domain = {}
        for d, intents in domains.items():
            for intent in intents:
                intent_to_domain[intent] = d

        # Filter for specific domain
        filtered_data = {}
        for split, examples in data_full.items():
            filtered_examples = []
            for text, intent in examples:
                if intent_to_domain.get(intent) == domain:
                    filtered_examples.append([text, intent])
            filtered_data[split] = filtered_examples
        data_full = filtered_data
        
        logger.info(f"Filtered to domain '{domain}' - train: {len(data_full.get('train', []))}, validation: {len(data_full.get('validation', []))}, test: {len(data_full.get('test', []))}")

    # Convert to HuggingFace datasets
    def create_dataset_dict(data_dict, is_ood=False):
        datasets = {}
        for split, examples in data_dict.items():
            if examples:
                texts = [example[0] for example in examples]
                intents = [example[1] for example in examples]
                datasets[split] = Dataset.from_dict({
                    "text": texts,
                    "intent": intents,
                    "is_ood": [is_ood] * len(texts)
                })
        return DatasetDict(datasets)

    id_dataset = create_dataset_dict(data_full, is_ood=False)
    oos_dataset = create_dataset_dict(oos_data, is_ood=True)

    return id_dataset, oos_dataset

def supervised_finetuning(model_name: str, id_ds: DatasetDict, output_dir: str):
    logger.info("Starting supervised fine-tuning on in-domain intents...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    SPECIAL_TOKEN = "TASK_INTENT_CLASSIFICATION"
    tokenizer.add_special_tokens({"additional_special_tokens": [SPECIAL_TOKEN]})
    model.resize_token_embeddings(len(tokenizer))
    
    def preprocess_function(batch):
        texts = [f"{SPECIAL_TOKEN} {t}" for t in batch["text"]]
        model_inputs = tokenizer(texts, max_length=128, truncation=True, padding=False)
        labels = tokenizer(text_target=batch["intent"], max_length=32, truncation=True, padding=False)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs
    
    tokenized_dataset = id_ds.map(preprocess_function, batched=True, 
                                   remove_columns=id_ds["train"].column_names)
    logger.info(f"In-domain tokenized: {tokenized_dataset}")
    
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
    
    training_args = Seq2SeqTrainingArguments(
        output_dir=f"{output_dir}/sft_checkpoints",
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        warmup_steps=100,
        weight_decay=0.01,
        logging_steps=100,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="no",
        report_to=["wandb"],
        fp16=torch.cuda.is_available(),
        run_name="SFT-bart-intent-classification",
    )
    
    wandb.watch(model, log="all", log_freq=100)
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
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
    model_base, tokenizer, input_ids, attention_mask, ref_texts, label_max_len=32, device=None
):
    """
    Returns per-sample mean log-prob of the reference label under teacher-forcing.
    Uses the base seq2seq model (no τ scaling) for a robust quality anchor.
    """
    if device is None:
        device = input_ids.device
    
    lab = tokenizer(
        list(ref_texts),
        max_length=label_max_len,
        truncation=True,
        padding=True,
        return_tensors="pt"
    )
    labels = lab["input_ids"].to(device)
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
    
    vocab_logits = out.logits
    log_probs = torch.log_softmax(vocab_logits, dim=-1)
    labels_shifted = labels[:, 1:].contiguous()
    log_probs_shifted = log_probs[:, :-1, :]
    mask = (labels_shifted != tokenizer.pad_token_id)
    lp = log_probs_shifted.gather(-1, labels_shifted.unsqueeze(-1)).squeeze(-1)
    denom = mask.sum(dim=1).clamp_min(1)
    mean_lp = (lp * mask).sum(dim=1) / denom
    return mean_lp

# def compute_rewards(
#     *,
#     model,
#     model_base,
#     tokenizer,
#     input_ids: torch.Tensor,
#     attention_mask: torch.Tensor,
#     reference_texts: List[str],
#     is_ood: List[bool],
#     logits_list: List[List[torch.Tensor]],
#     h_0: float = 2.0,
#     lambda_q: float = 1.0,
#     lambda_c: float = 0.3,
#     lambda_e: float = 0.2,
#     margin: float = 0.5,
#     beta: float = 0.3,
#     normalize_rewards: bool = True,
#     use_ema: bool = True,
#     ema_alpha: float = 0.01,
#     reward_state: Dict[str, float] | None = None,
#     device: torch.device | str | None = None
# ) -> List[float]:
#     """
#     Compute per-sample PPO rewards that (a) DECREASE entropy on in-distribution (ID) examples
#     and (b) INCREASE entropy on out-of-distribution (OOD) examples.
#     """
    
#     if device is None:
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     # 1) Per-sample mean sequence entropy
#     H_list = [calculate_sequence_entropy(token_logits) for token_logits in logits_list]
#     H = torch.tensor(H_list, dtype=torch.float32, device=device)

#     # 2) ID quality via teacher-forced mean log-prob
#     mask_id = torch.tensor([not o for o in is_ood], device=device, dtype=torch.bool)
#     Q = torch.zeros_like(H)
#     if mask_id.any():
#         id_idx = mask_id.nonzero(as_tuple=False).squeeze(-1)
#         q_vals = average_logprob_of_reference(
#             model_base=model.pretrained_model,
#             tokenizer=tokenizer,
#             input_ids=input_ids[id_idx],
#             attention_mask=attention_mask[id_idx],
#             ref_texts=[reference_texts[i] for i in id_idx.tolist()],
#             device=device,
#         )
#         Q[mask_id] = q_vals

#     # 3) EMA baselines for H
#     if reward_state is None:
#         reward_state = {}
#     ema_H_all = reward_state.get("ema_H_all", float(h_0))
#     curr_H_mean = float(H.mean().detach().cpu()) if H.numel() > 0 else float(h_0)
#     if use_ema:
#         ema_H_all = (1.0 - ema_alpha) * ema_H_all + ema_alpha * curr_H_mean
#     reward_state["ema_H_all"] = ema_H_all
#     h_baseline = torch.tensor(ema_H_all, device=device)

#     mask_ood = ~mask_id
#     has_id, has_ood = bool(mask_id.any()), bool(mask_ood.any())
#     mean_id_curr  = float(H[mask_id].mean().detach().cpu())  if has_id else None
#     mean_ood_curr = float(H[mask_ood].mean().detach().cpu()) if has_ood else None
#     ema_id  = reward_state.get("ema_id",  mean_id_curr if mean_id_curr is not None else h_0)
#     ema_ood = reward_state.get("ema_ood", mean_ood_curr if mean_ood_curr is not None else h_0)
#     if use_ema:
#         if mean_id_curr  is not None: ema_id  = (1-ema_alpha)*ema_id  + ema_alpha*mean_id_curr
#         if mean_ood_curr is not None: ema_ood = (1-ema_alpha)*ema_ood + ema_alpha*mean_ood_curr
#     reward_state["ema_id"]  = ema_id
#     reward_state["ema_ood"] = ema_ood
#     mean_id  = torch.tensor(ema_id,  device=device)
#     mean_ood = torch.tensor(ema_ood, device=device)

#     # 4) Base rewards
#     R = torch.zeros_like(H)
#     if has_id:
#         R[mask_id] = (lambda_q * Q[mask_id]) - (lambda_c * H[mask_id])
#     if has_ood:
#         R[mask_ood] = lambda_e * (H[mask_ood] - h_baseline)

#     # 5) Contrastive shaping
#     if has_id and has_ood and beta > 0.0:
#         gap_bonus = torch.zeros_like(H)
#         gap_bonus[mask_ood] = H[mask_ood] - (mean_id + margin)
#         gap_bonus[mask_id]  = (mean_ood - margin) - H[mask_id]
#         R = R + beta * gap_bonus

#     # 6) Optional per-batch z-score
#     if normalize_rewards and R.numel() > 1:
#         mean = R.mean()
#         std  = R.std().clamp_min(1e-6)
#         R = (R - mean) / std
#         R = R.clamp(-2.0, 2.0)
    
#     return R.detach().tolist()

@torch.no_grad()
def _zscore_safe(x: torch.Tensor) -> torch.Tensor:
    """
    Stable z-score: works for tiny groups, never returns NaNs/Infs.
    If group has <2 items, returns zeros.
    """
    if x.numel() < 2:
        return torch.zeros_like(x)
    m = x.mean()
    s = x.std(unbiased=False)          # unbiased=False is stable for small N
    # replace non-finite or zero std with 1.0 to avoid blow-ups
    if not torch.isfinite(s) or s <= 0:
        s = torch.ones_like(s)
    z = (x - m) / s
    return torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)

def compute_rewards(
    *,
    model,                    # BartWithTempAndValueHead (policy)
    model_base,               # policy.pretrained_model (no τ) for quality anchor
    tokenizer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    reference_texts: List[str],
    is_ood: List[bool],
    logits_list: List[List[torch.Tensor]],

    # --- coefficients (softened) ---
    lambda_q: float = 0.15,   # gentle ID quality anchor
    lambda_c: float = 1.20,   # ID entropy penalty
    lambda_e: float = 0.80,   # OOD entropy reward
    beta: float = 0.80,       # contrastive gap shaping
    margin: float = 0.70,     # desired OOD - ID entropy gap (nats)

    # --- τ-shaping (default OFF; re-enable later if needed) ---
    lambda_tau: float = 0.0,  # small positive to re-enable later (e.g., 0.02)
    tau_low: float = 0.95,    # encourage τ <= tau_low on ID
    tau_high: float = 1.10,   # encourage τ >= tau_high on OOD

    # --- normalization ---
    normalize_rewards: bool = True,

    # compatibility placeholders (unused)
    h_0: float = 2.0,
    use_ema: bool = False,
    ema_alpha: float = 0.01,
    reward_state: Dict[str, float] | None = None,
    device: torch.device | str | None = None,
) -> List[float]:
    """
    Returns a Python list of per-sample rewards (floats), with:
      - lower entropy on ID,
      - higher entropy on OOD,
      - contrastive shaping to widen OOD-ID gap,
      - optional τ-shaping,
      - safe group-wise normalization (no NaNs/Inf).
    """
    if device is None:
        device = input_ids.device if isinstance(input_ids, torch.Tensor) \
                 else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) per-sample mean sequence entropy
    H_list = [calculate_sequence_entropy(token_logits) for token_logits in logits_list]
    H = torch.tensor(H_list, dtype=torch.float32, device=device)

    # 2) masks
    mask_id  = torch.tensor([not o for o in is_ood], device=device, dtype=torch.bool)
    mask_ood = ~mask_id
    has_id, has_ood = bool(mask_id.any()), bool(mask_ood.any())

    # 3) ID quality anchor = mean log prob of reference under *base* model (no τ)
    Q = torch.zeros_like(H)
    if has_id:
        id_idx = mask_id.nonzero(as_tuple=False).squeeze(-1)
        q_vals = average_logprob_of_reference(
            model_base=model_base,
            tokenizer=tokenizer,
            input_ids=input_ids[id_idx],
            attention_mask=attention_mask[id_idx],
            ref_texts=[reference_texts[i] for i in id_idx.tolist()],
            device=device,
        )
        # Align dtypes/devices; q_vals is torch.Tensor on device
        Q[mask_id] = q_vals.to(device=device, dtype=H.dtype)

    # 4) current batch stats (means) for shaping
    mean_id  = H[mask_id].mean()  if has_id else torch.tensor(0.0, device=device)
    mean_ood = H[mask_ood].mean() if has_ood else torch.tensor(0.0, device=device)

    # 5) base rewards
    R = torch.zeros_like(H)
    if has_id:
        # ID: discourage entropy, lightly encourage quality
        R[mask_id] += (lambda_q * Q[mask_id]) - (lambda_c * H[mask_id])
    if has_ood and has_id:
        # OOD: reward being above (ID mean + margin)
        R[mask_ood] += lambda_e * (H[mask_ood] - (mean_id + margin))

    # 6) contrastive gap shaping (pull them apart)
    if has_id and has_ood and beta > 0.0:
        R[mask_ood] += beta * (H[mask_ood] - (mean_id + margin))
        R[mask_id]  += beta * ((mean_ood - margin) - H[mask_id])

    # 7) optional temperature shaping (keep OFF initially by lambda_tau=0.0)
    if lambda_tau > 0.0:
        with torch.no_grad():
            tau = model._predict_tau(input_ids, attention_mask).to(device=device, dtype=H.dtype)
        if has_id:
            R[mask_id]  += lambda_tau * (tau_low  - tau[mask_id])    # positive if tau < tau_low
        if has_ood:
            R[mask_ood] += lambda_tau * (tau[mask_ood] - tau_high)   # positive if tau > tau_high)

    # 8) group-wise normalization (safe z-score) + clamp + NaN guards
    if normalize_rewards:
        if has_id:
            R[mask_id] = _zscore_safe(R[mask_id])
        if has_ood:
            R[mask_ood] = _zscore_safe(R[mask_ood])

    # final clamps and sanitization for PPO stability
    R = torch.clamp(R, -2.0, 2.0)
    R = torch.nan_to_num(R, nan=0.0, posinf=2.0, neginf=-2.0)

    # Return plain Python floats
    return [float(x) for x in R.detach().cpu().tolist()]



def rl_finetuning(sft_model_path: str, id_ds: DatasetDict, oos_ds: DatasetDict, output_dir: str, 
                  id_sample_size: int = 1000):
    logger.info("Starting RL fine-tuning with entropy-aware rewards...")
    
    tokenizer = AutoTokenizer.from_pretrained(sft_model_path)
    model = BartWithTempAndValueHead.from_pretrained(sft_model_path)
    ref_model = BartWithTempAndValueHead.from_pretrained(sft_model_path)
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_model.eval()
    
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_model.eval()
    
    # Prepare combined dataset with downsampling
    id_train_size = min(id_sample_size, len(id_ds["train"]))
    id_train = id_ds["train"].select(range(id_train_size))
    
    oos_train_size = min(id_train_size, len(oos_ds["train"]))
    oos_train = oos_ds["train"].select(range(oos_train_size))
    
    logger.info(f"RL Training - ID samples: {len(id_train)} (downsampled from {len(id_ds['train'])}), OOD samples: {len(oos_train)}")
    
    id_train = id_train.rename_column("intent", "reference")
    oos_train = oos_train.rename_column("intent", "reference")
    
    full_ds = concatenate_datasets([id_train, oos_train]).shuffle(seed=42)
    
    num_id = sum(1 for x in full_ds if not x["is_ood"])
    num_ood = sum(1 for x in full_ds if x["is_ood"])
    logger.info(f"Combined dataset - ID: {num_id}, OOD: {num_ood}, Total: {len(full_ds)}")
    
    SPECIAL_TOKEN = "TASK_INTENT_CLASSIFICATION"
    
    def tokenize_fn(examples):
        texts = [f"{SPECIAL_TOKEN} {t}" for t in examples["text"]]
        return tokenizer(texts, truncation=True, max_length=128)

    tokenized = full_ds.map(tokenize_fn, batched=True)
    tokenized = tokenized.filter(lambda ex: len(ex["input_ids"]) > 0)
    
    ppo_dataset = tokenized.select_columns(["input_ids", "attention_mask", "reference", "is_ood"])
    ppo_dataset = ppo_dataset.flatten_indices().with_format("python")
    

    config = PPOConfig(
        learning_rate=1e-6,        # a bit higher than 1e-6 to move the policy, but still conservative
        batch_size=64,             # bigger batch stabilizes per-batch ID/OOD means
        mini_batch_size=16,
        ppo_epochs=1,              # a touch more optimization per batch
        cliprange=0.2,
        # much tighter KL control to prevent blanket entropy inflation
        init_kl_coef=0.05,          
        target_kl=0.08,
        kl_penalty="kl",
        adap_kl_ctrl=True,
    )

    
    class RLDataCollator:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer
        
        def __call__(self, features):
            refs = [f["reference"] for f in features]
            ood = [bool(f["is_ood"]) for f in features]
            
            input_ids = [f["input_ids"] for f in features]
            attention_mask = [f["attention_mask"] for f in features]
            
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
    
    gen_kwargs = {
        "min_length": 2,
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
    total_epochs = 5  # Increased from 3 for more training
    
    for epoch in range(total_epochs):
        epoch_margin = 0.6 + 0.05 * epoch  # optional annealing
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

            # UPDATED REWARD PARAMETERS - Key changes:
            # 1. Reduced lambda_q to de-emphasize quality (we want separation more than quality)
            # 2. Increased lambda_c much more to strongly penalize ID entropy
            # 3. Increased lambda_e more to strongly reward OOD entropy
            # 4. Increased margin to create wider separation target
            # 5. Increased beta significantly for stronger contrastive shaping
            # 6. Disabled normalization to preserve reward magnitude differences
            # 7. Reduced EMA alpha for more stable baselines
            # R = compute_rewards(
            #     model=model,
            #     model_base=model.pretrained_model,
            #     tokenizer=tokenizer,
            #     input_ids=input_ids,
            #     attention_mask=attention_mask,
            #     reference_texts=refs,
            #     is_ood=is_ood_flags,
            #     logits_list=batch_logits,
            #     h_0=2.5,                    # Slightly higher baseline
            #     lambda_q=0.1,               # Reduced from 0.3 - less focus on quality
            #     lambda_c=3.0,               # Increased from 1.5 - strongly penalize ID entropy
            #     lambda_e=2.0,               # Increased from 0.5 - strongly reward OOD entropy
            #     margin=1.0,                 # Increased from 0.5 - wider separation target
            #     beta=2.5,                   # Increased from 1.0 - much stronger contrastive shaping
            #     normalize_rewards=False,    # Changed from True - preserve magnitude differences
            #     use_ema=True, 
            #     ema_alpha=0.005,           # Reduced from 0.01 - more stable baselines
            #     reward_state=reward_state,
            #     device=input_ids.device
            # )

            R = compute_rewards(
                model=model,
                model_base=model.pretrained_model,
                tokenizer=tokenizer,
                input_ids=input_ids,
                attention_mask=attention_mask,
                reference_texts=refs,
                is_ood=is_ood_flags,
                logits_list=batch_logits,
                margin=epoch_margin,         # optional: leave out to use the default 0.7
                device=input_ids.device
            )
            
            ppo_trainer._reward_state = reward_state
        
            reward_tensors = [torch.tensor(r, dtype=torch.float32, device=input_ids.device) for r in R]
            # Increased clipping range to allow stronger updates
            clipped_reward_tensors = [torch.clamp(r, -3.0, 3.0) for r in reward_tensors]
            query_tensors = [q for q in input_ids]
            response_tensors = [r for r in out.sequences]
        
            # Log statistics
            reward_stats = {
                'reward/mean': float(np.mean(R)),
                'reward/std': float(np.std(R)),
                'reward/min': float(np.min(R)),
                'reward/max': float(np.max(R)),
                'reward/mean_id': float(np.mean([R[i] for i in range(len(R)) if not is_ood_flags[i]])) if any(not o for o in is_ood_flags) else 0.0,
                'reward/mean_ood': float(np.mean([R[i] for i in range(len(R)) if is_ood_flags[i]])) if any(is_ood_flags) else 0.0,
                'reward/gap': float(np.mean([R[i] for i in range(len(R)) if is_ood_flags[i]])) - float(np.mean([R[i] for i in range(len(R)) if not is_ood_flags[i]])) if any(is_ood_flags) and any(not o for o in is_ood_flags) else 0.0,
            }
            
            # Log entropy statistics
            H_list = [calculate_sequence_entropy(logits) for logits in batch_logits]
            entropy_stats = {
                'entropy/mean': float(np.mean(H_list)),
                'entropy/mean_id': float(np.mean([H_list[i] for i in range(len(H_list)) if not is_ood_flags[i]])) if any(not o for o in is_ood_flags) else 0.0,
                'entropy/mean_ood': float(np.mean([H_list[i] for i in range(len(H_list)) if is_ood_flags[i]])) if any(is_ood_flags) else 0.0,
                'entropy/gap': float(np.mean([H_list[i] for i in range(len(H_list)) if is_ood_flags[i]])) - float(np.mean([H_list[i] for i in range(len(H_list)) if not is_ood_flags[i]])) if any(is_ood_flags) and any(not o for o in is_ood_flags) else 0.0,
            }
            
            # Add baseline tracking
            baseline_stats = {
                'baseline/ema_H_all': reward_state.get('ema_H_all', 0.0),
                'baseline/ema_id': reward_state.get('ema_id', 0.0),
                'baseline/ema_ood': reward_state.get('ema_ood', 0.0),
            }
            
            wandb.log({**reward_stats, **entropy_stats, **baseline_stats})
            
            stats = ppo_trainer.step(query_tensors, response_tensors, clipped_reward_tensors)
            

            # --- use the positive KL metric; fall back to objective/kl if needed ---
            raw_kl = None
            if stats:
                if "ppo/kl" in stats:
                    raw_kl = float(stats["ppo/kl"])           # this should be >= 0
                elif "objective/kl" in stats:
                    raw_kl = abs(float(stats["objective/kl"]))  # signed in TRL; take abs
            
                if "ppo/kl" in stats and float(stats["ppo/kl"]) > 0.3:
                    logger.warning(f"KL elevated: {float(stats['ppo/kl']):.4f}")
                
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


def compute_entropy_distributions(model, tokenizer, dataset, batch_size=16, max_samples=500):
    model.eval()
    device = next(model.parameters()).device
    
    entropies = []
    num_samples = 0
    
    for i in tqdm(range(0, len(dataset), batch_size), desc="Computing entropies"):
        if num_samples >= max_samples:
            break
        num_samples += batch_size
        batch_examples = dataset.select(range(i, min(i + batch_size, len(dataset))))
        
        input_texts = [f"TASK_INTENT_CLASSIFICATION {text}" for text in batch_examples["text"]]
        inputs = tokenizer(input_texts, return_tensors="pt", padding=True, 
                         truncation=True, max_length=128)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=32, output_scores=True,
                                   return_dict_in_generate=True, do_sample=False, num_beams=1)
            
            if outputs.scores:
                for j in range(len(batch_examples)):
                    tokenwise = [scores[j, :] for scores in outputs.scores]
                    entropy = calculate_sequence_entropy(tokenwise)
                    entropies.append(entropy)
            else:
                entropies.extend([0.0] * len(batch_examples))
    
    return entropies

def evaluate_and_plot(rl_model_path: str, id_ds: DatasetDict, oos_ds: DatasetDict, output_dir: str):
    logger.info("Evaluating entropy distributions...")
    
    tokenizer = AutoTokenizer.from_pretrained(rl_model_path)
    model = BartWithTempAndValueHead.from_pretrained(rl_model_path)
    
    # Compute entropy distributions
    id_entropies = compute_entropy_distributions(model, tokenizer, id_ds["test"])
    ood_entropies = compute_entropy_distributions(model, tokenizer, oos_ds["test"])
    
    # Plot results
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.hist(id_entropies, bins=30, alpha=0.7, label='In-Domain', color='blue', density=True)
    plt.hist(ood_entropies, bins=30, alpha=0.7, label='OOS', color='red', density=True)
    plt.xlabel('Mean Token Entropy')
    plt.ylabel('Density')
    plt.title('Entropy Distributions After RL Fine-tuning')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    sns.boxplot(data=[id_entropies, ood_entropies], 
                palette=['blue', 'red'])
    plt.xticks([0, 1], ['In-Domain', 'OOS'])
    plt.ylabel('Mean Token Entropy')
    plt.title('Entropy Box Plot')
    
    plt.tight_layout()
    plot_path = f"{output_dir}/entropy_distributions.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    # Log statistics
    id_mean, id_std = np.mean(id_entropies), np.std(id_entropies)
    ood_mean, ood_std = np.mean(ood_entropies), np.std(ood_entropies)
    
    logger.info(f"ID entropy: {id_mean:.4f} ± {id_std:.4f}")
    logger.info(f"OOS entropy: {ood_mean:.4f} ± {ood_std:.4f}")
    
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
    output_dir = "/home/ec2-user/SageMaker/paper_eval/rl_eval/entropy_rl_output_clinc150"
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    # Configuration
    domain = "all"  # Options: "banking", "travel", "utility", "work", "all", etc.
    data_split = "plus"  # Options: "plus", "small", "imbalanced"
    id_sample_size = 1000  # Number of in-distribution samples for RL training
    
    wandb.init(
        project="entropy-aware-rl-clinc150", 
        name=f"bart-intent-entropy-rl-{domain}",
        config={
            "domain": domain,
            "data_split": data_split,
            "model": "facebook/bart-base",
            "id_sample_size": id_sample_size
        }
    )
    
    logger.info("=== Entropy-Aware RL Fine-tuning on CLINC150 Intent Classification ===")
    logger.info(f"Domain: {domain}, Data Split: {data_split}")
    
    # Step 1: Download and prepare datasets
    data_full, oos_data = download_and_prepare_data(cache_dir, data_split)
    id_ds, oos_ds = prepare_datasets(data_full, oos_data, domain=domain)
    
    logger.info(f"In-domain dataset: {id_ds}")
    logger.info(f"OOS dataset: {oos_ds}")
    
    # Step 2: Supervised fine-tuning on in-domain intents
    logger.info("STARTING SFT ON IN-DOMAIN INTENTS")
    model_name = "facebook/bart-base"
    #sft_model_path = supervised_finetuning(model_name, id_ds, output_dir)
    sft_model_path = f"{output_dir}/sft_model"
    logger.info(f"SFT model saved to: {sft_model_path}")
    
    # Step 3: RL fine-tuning with entropy-aware rewards
    logger.info("STARTING RL POST TRAINING")
    rl_model_path = rl_finetuning(sft_model_path, id_ds, oos_ds, output_dir, 
                                   id_sample_size=id_sample_size)
    logger.info(f"RL model saved to: {rl_model_path}")

    # Step 4: Compute and compare entropies
    logger.info("Computing SFT Model Output Entropies")
    sft_model = AutoModelForSeq2SeqLM.from_pretrained(sft_model_path)
    tokenizer = AutoTokenizer.from_pretrained(sft_model_path)
    sft_id_entropies = compute_entropy_distributions(sft_model, tokenizer, id_ds["test"])
    sft_ood_entropies = compute_entropy_distributions(sft_model, tokenizer, oos_ds["test"])

    logger.info("Computing RL Model Output Entropies")
    rl_model = BartWithTempAndValueHead.from_pretrained(rl_model_path)
    rl_id_entropies = compute_entropy_distributions(rl_model, tokenizer, id_ds["test"])
    rl_ood_entropies = compute_entropy_distributions(rl_model, tokenizer, oos_ds["test"])

    logger.info("GENERATING PLOTS")
    # Plot 1: SFT Model - ID vs OOD Entropy Comparison
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.hist(sft_id_entropies, bins=30, alpha=0.7, label='In-Domain', color='blue', density=True)
    plt.hist(sft_ood_entropies, bins=30, alpha=0.7, label='OOS', color='red', density=True)
    plt.xlabel('Mean Token Entropy')
    plt.ylabel('Density')
    plt.title('SFT Model: ID vs OOS Entropy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    sns.boxplot(data=[sft_id_entropies, sft_ood_entropies], 
                palette=['blue', 'red'])
    plt.xticks([0, 1], ['In-Domain', 'OOS'])
    plt.ylabel('Mean Token Entropy')
    plt.title('SFT Model: Entropy Box Plot')
    
    plt.tight_layout()
    sft_comparison_plot_path = f"{output_dir}/sft_entropy_id_vs_oos.png"
    plt.savefig(sft_comparison_plot_path, dpi=300, bbox_inches='tight')
    plt.show()

    
    # Plot 2: SFT vs RL Comparison
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.hist(sft_id_entropies, bins=30, alpha=0.7, label='SFT', color='blue', density=True)
    plt.hist(rl_id_entropies, bins=30, alpha=0.7, label='RL', color='orange', density=True)
    plt.xlabel('Mean Token Entropy')
    plt.ylabel('Density')
    plt.title('ID Entropy: SFT vs RL')
    plt.legend()

    plt.subplot(1, 3, 2)
    plt.hist(sft_ood_entropies, bins=30, alpha=0.7, label='SFT', color='red', density=True)
    plt.hist(rl_ood_entropies, bins=30, alpha=0.7, label='RL', color='purple', density=True)
    plt.xlabel('Mean Token Entropy')
    plt.ylabel('Density')
    plt.title('OOS Entropy: SFT vs RL')
    plt.legend()
    
    plt.subplot(1, 3, 3)
    # Summary comparison
    sft_id_mean, sft_ood_mean = np.mean(sft_id_entropies), np.mean(sft_ood_entropies)
    rl_id_mean, rl_ood_mean = np.mean(rl_id_entropies), np.mean(rl_ood_entropies)
    
    x = ['SFT', 'RL']
    id_means = [sft_id_mean, rl_id_mean]
    ood_means = [sft_ood_mean, rl_ood_mean]
    
    x_pos = np.arange(len(x))
    plt.bar(x_pos - 0.2, id_means, 0.4, label='In-Domain', color='blue', alpha=0.7)
    plt.bar(x_pos + 0.2, ood_means, 0.4, label='OOS', color='red', alpha=0.7)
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
        
    # Step 5: Final evaluation
    results = evaluate_and_plot(rl_model_path, id_ds, oos_ds, output_dir)
    
    logger.info("=== Training Complete ===")
    logger.info(f"Final ID entropy: {results['id_stats']['mean']:.4f}")
    logger.info(f"Final OOS entropy: {results['ood_stats']['mean']:.4f}")
    logger.info(f"Entropy gap (OOS - ID): {results['ood_stats']['mean'] - results['id_stats']['mean']:.4f}")
    
    wandb.finish()

if __name__ == "__main__":
    main()