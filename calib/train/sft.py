"""calib.train.sft — supervised fine-tuning on ID data (generation framing).

SFT is independent of the calibration method, so we fit it ONCE per
(model x dataset x ft_regime x seed) and cache it; every method/seed RL run reuses
it (orchestration skill: "cache and share SFT checkpoints aggressively"). SFT sees
ID data ONLY — OOD never leaks in (dataset-prep skill).

Family-aware:
  * encoder-decoder: Seq2SeqTrainer; input = task_token+text -> target.
  * decoder-only: causal LM; sequence = prompt + " " + target + eos, prompt tokens
    masked (-100) so loss is on the target continuation only.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from transformers import (
    AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer,
    DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments,
    Trainer, TrainingArguments,
)

from calib.config import ExperimentConfig
from calib.data import TaskBundle, load_bundle
from calib.framing import build_input
from calib.models import detect_family

logger = logging.getLogger(__name__)


def sft_checkpoint_path(cfg: ExperimentConfig) -> str:
    # SFT is ALWAYS full and shared across ft_regimes (the regime applies to the RL
    # phase), so the path is regime-independent.
    key = f"{cfg.model_alias}__{cfg.dataset}__full__s{cfg.seed}"
    if cfg.smoke:
        key = "smoke__" + key
    return os.path.join(cfg.sft_cache_root, key)


def _is_complete(path: str) -> bool:
    return os.path.exists(os.path.join(path, "sft_meta.json"))


def _apply_ft_regime(model, cfg: ExperimentConfig, family: str):
    """Full FT now; LoRA/prompt/prefix are step 4 (fail loudly until implemented)."""
    if cfg.ft_regime == "full":
        return model
    try:
        from calib.models.peft import apply_peft  # built in step 4
    except Exception as e:
        raise NotImplementedError(
            f"ft_regime='{cfg.ft_regime}' needs the PEFT module (step 4), not yet "
            f"available: {e}. Use ft_regime='full' for now."
        )
    return apply_peft(model, cfg, family)


# --------------------------------------------------------------------------- #
# decoder-only causal collator
# --------------------------------------------------------------------------- #
@dataclass
class CausalSFTCollator:
    pad_token_id: int

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        maxlen = max(len(f["input_ids"]) for f in features)
        ids, attn, labels = [], [], []
        for f in features:
            n = len(f["input_ids"])
            pad = maxlen - n
            ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            attn.append([1] * n + [0] * pad)
            labels.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


# --------------------------------------------------------------------------- #
def run_sft(
    cfg: ExperimentConfig,
    bundle: Optional[TaskBundle] = None,
    force: bool = False,
) -> str:
    path = sft_checkpoint_path(cfg)
    if not force and _is_complete(path):
        logger.info("SFT cache hit: %s", path)
        return path

    # Concurrency guard: the sweep launches several method runs for the same
    # (model,dataset,seed) in parallel; only ONE should train the shared SFT while
    # the others wait, then cache-hit (otherwise they race-write the same dir).
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lock = path + ".lock"
    have_lock = False
    if not force:
        for _ in range(900):  # wait up to ~30 min for another builder
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                have_lock = True
                break
            except FileExistsError:
                if _is_complete(path):
                    logger.info("SFT built by a concurrent run: %s", path)
                    return path
                time.sleep(2)
        if not have_lock and _is_complete(path):
            return path
    try:
        if not force and _is_complete(path):  # double-check after acquiring lock
            return path
        return _train_sft(cfg, path, bundle)
    finally:
        if have_lock:
            try:
                os.remove(lock)
            except OSError:
                pass


def _train_sft(cfg: ExperimentConfig, path: str, bundle: Optional[TaskBundle]) -> str:
    family = cfg.model_family if cfg.model_family != "auto" else detect_family(cfg.model)
    tok = AutoTokenizer.from_pretrained(cfg.model, cache_dir=cfg.cache_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # add the task token as a real special token (matches the original recipe)
    if cfg.task_token and cfg.task_token not in tok.get_vocab():
        tok.add_special_tokens({"additional_special_tokens": [cfg.task_token]})

    if bundle is None:
        bundle = load_bundle(cfg.dataset, cfg.cache_dir, seed=cfg.seed,
                             smoke=cfg.smoke, smoke_size=cfg.smoke_size)
    id_train = bundle.id_train  # ID ONLY

    # Large models (>1.1B, e.g. OLMo-2-1B at 1.48B) don't fit full SFT with fp32 AdamW
    # on a 24GB A10G; use 8-bit paged Adam + gradient checkpointing + small batch.
    from transformers import AutoConfig
    _c = AutoConfig.from_pretrained(cfg.model, cache_dir=cfg.cache_dir)
    _h = getattr(_c, "hidden_size", 0) or 0
    _inter = getattr(_c, "intermediate_size", 4 * _h) or 4 * _h
    _est = getattr(_c, "vocab_size", 0) * _h + getattr(_c, "num_hidden_layers", 0) * (4 * _h * _h + 3 * _h * _inter)
    is_large = _est > 1.1e9
    if is_large:
        logger.info("large SFT model (~%.2fB): 8-bit paged Adam + grad checkpointing", _est / 1e9)

    common_args = dict(
        output_dir=os.path.join(path, "_ckpt"),
        num_train_epochs=1 if cfg.smoke else cfg.train.sft_epochs,
        per_device_train_batch_size=8 if (cfg.smoke or is_large) else cfg.train.sft_batch_size,
        gradient_accumulation_steps=4 if is_large else 1,
        optim="paged_adamw_8bit" if is_large else "adamw_torch",
        gradient_checkpointing=is_large,
        gradient_checkpointing_kwargs={"use_reentrant": False} if is_large else None,
        learning_rate=cfg.train.sft_lr,
        warmup_ratio=0.06,
        weight_decay=0.01,
        logging_steps=50,
        save_strategy="no",
        report_to=["none"],
        bf16=torch.cuda.is_available(),  # bf16 (not fp16) avoids overflow->NaN divergence
        seed=cfg.seed,
    )

    if family == "encoder_decoder":
        model = AutoModelForSeq2SeqLM.from_pretrained(cfg.model, cache_dir=cfg.cache_dir)
        model.resize_token_embeddings(len(tok))
        # SFT is always full FT (shared across ft_regimes); PEFT applies in the RL phase.

        def preprocess(batch):
            inputs = [build_input(cfg.task_token, t, family) for t in batch["text"]]
            mi = tok(inputs, max_length=cfg.max_input_len, truncation=True)
            labels = tok(text_target=batch["target"], max_length=cfg.max_target_len,
                         truncation=True)
            mi["labels"] = labels["input_ids"]
            return mi

        tokenized = id_train.map(preprocess, batched=True, remove_columns=id_train.column_names)
        collator = DataCollatorForSeq2Seq(tokenizer=tok, model=model)
        trainer = Seq2SeqTrainer(
            model=model, args=Seq2SeqTrainingArguments(**common_args),
            train_dataset=tokenized, tokenizer=tok, data_collator=collator,
        )
    else:  # decoder-only
        model = AutoModelForCausalLM.from_pretrained(cfg.model, cache_dir=cfg.cache_dir)
        model.resize_token_embeddings(len(tok))
        if model.config.pad_token_id is None:
            model.config.pad_token_id = tok.pad_token_id
        # SFT is always full FT (shared across ft_regimes); PEFT applies in the RL phase.
        eos = tok.eos_token_id

        def preprocess(ex):
            prompt = build_input(cfg.task_token, ex["text"], family)
            p_ids = tok(prompt, max_length=cfg.max_input_len, truncation=True)["input_ids"]
            t_ids = tok(" " + ex["target"], max_length=cfg.max_target_len,
                        truncation=True, add_special_tokens=False)["input_ids"] + [eos]
            return {"input_ids": p_ids + t_ids,
                    "labels": [-100] * len(p_ids) + t_ids}

        tokenized = id_train.map(preprocess, remove_columns=id_train.column_names)
        collator = CausalSFTCollator(pad_token_id=tok.pad_token_id)
        trainer = Trainer(
            model=model, args=TrainingArguments(**common_args),
            train_dataset=tokenized, tokenizer=tok, data_collator=collator,
        )

    logger.info("SFT %s (%s) on %d ID examples", cfg.model_alias, family, len(id_train))
    trainer.train()

    os.makedirs(path, exist_ok=True)
    trainer.save_model(path)
    tok.save_pretrained(path)
    with open(os.path.join(path, "sft_meta.json"), "w") as f:
        json.dump({"model": cfg.model, "family": family, "dataset": cfg.dataset,
                   "ft_regime": cfg.ft_regime, "seed": cfg.seed,
                   "n_train": len(id_train), "task_token": cfg.task_token}, f, indent=2)
    shutil.rmtree(os.path.join(path, "_ckpt"), ignore_errors=True)
    logger.info("Saved SFT checkpoint -> %s", path)
    return path
