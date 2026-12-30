"""calib.train.sft — supervised fine-tuning on ID data (generation framing).

SFT is independent of the calibration method, so we fit it ONCE per
(model x dataset x seed) and cache it; every method/seed RL run reuses
it. SFT sees ID data only; OOD examples never enter it.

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
from calib.framing import build_input, causal_target
from calib.models import detect_family

logger = logging.getLogger(__name__)


def sft_checkpoint_path(cfg: ExperimentConfig) -> str:
    # SFT is ALWAYS full and shared across ft_regimes (the regime applies to the RL
    # phase), so the path is regime-independent.
    key = f"{cfg.model_alias}__{cfg.dataset}__full__s{cfg.seed}"
    if cfg.holdout_val:   # trained without the validation examples carved out of train
        key = f"val{cfg.val_size}__" + key
    if cfg.smoke:
        key = "smoke__" + key
    return os.path.join(cfg.sft_cache_root, key)


def _is_complete(path: str) -> bool:
    return os.path.exists(os.path.join(path, "sft_meta.json"))


def _recipe(cfg: ExperimentConfig) -> Dict:
    """The settings that determine a fine-tuned checkpoint but are not in its cache key."""
    return {"max_input_len": cfg.max_input_len, "max_target_len": cfg.max_target_len,
            "sft_epochs": cfg.train.sft_epochs, "sft_lr": cfg.train.sft_lr,
            "sft_batch_size": cfg.train.sft_batch_size, "task_token": cfg.task_token}


def _check_cached_recipe(path: str, cfg: ExperimentConfig) -> None:
    """Refuse a cached checkpoint that was fine-tuned with other settings. Checkpoints
    written before the settings were recorded are accepted as they are."""
    with open(os.path.join(path, "sft_meta.json")) as f:
        meta = json.load(f)
    diff = {k: (meta[k], v) for k, v in _recipe(cfg).items() if k in meta and meta[k] != v}
    if diff:
        raise RuntimeError(
            f"cached fine-tuned checkpoint {path} was trained with different settings "
            f"(cached, requested): {diff}. Delete it or point sft_cache_root elsewhere.")


def truncated_labels(tok, targets, max_target_len: int, family: str) -> List[str]:
    """Distinct labels that do not fit in `max_target_len` tokens. The model is trained
    on, and can only generate, their truncated form, so exact-match accuracy and the
    quality reward are 0 for these classes."""
    out = []
    for t in sorted(set(targets)):
        if family == "encoder_decoder":
            n = len(tok(text_target=t)["input_ids"])
        else:
            n = len(tok(causal_target(t), add_special_tokens=False)["input_ids"])
        if n > max_target_len:
            out.append(t)
    return out


def encode_sft_example(tok, text: str, target: str, cfg: ExperimentConfig, family: str) -> Dict:
    """input_ids and labels of one ID example as SFT trains on it. Decoder-only: prompt +
    target + eos with the prompt masked (-100); encoder-decoder: input -> target."""
    if family == "encoder_decoder":
        return {"input_ids": tok(build_input(cfg.task_token, text, family), max_length=cfg.max_input_len,
                                 truncation=True)["input_ids"],
                "labels": tok(text_target=target, max_length=cfg.max_target_len,
                              truncation=True)["input_ids"]}
    p_ids = tok(build_input(cfg.task_token, text, family), max_length=cfg.max_input_len,
                truncation=True)["input_ids"]
    t_ids = tok(causal_target(target), max_length=cfg.max_target_len, truncation=True,
                add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return {"input_ids": p_ids + t_ids, "labels": [-100] * len(p_ids) + t_ids}


def _pad_sft_batch(feats: List[Dict], pad_id: int) -> Dict[str, torch.Tensor]:
    n_in = max(len(f["input_ids"]) for f in feats)
    n_lab = max(len(f["labels"]) for f in feats)
    ids = [f["input_ids"] + [pad_id] * (n_in - len(f["input_ids"])) for f in feats]
    attn = [[1] * len(f["input_ids"]) + [0] * (n_in - len(f["input_ids"])) for f in feats]
    lab = [f["labels"] + [-100] * (n_lab - len(f["labels"])) for f in feats]
    return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(attn),
            "labels": torch.tensor(lab)}


def warm_start_adapter(peft_model, tok, id_train, cfg: ExperimentConfig, family: str, device) -> Dict:
    """Fit a freshly initialised prompt / prefix adapter to the SFT targets on ID data, base
    frozen, so RL starts from a working policy: a random soft prompt prepended to the SFT
    model otherwise breaks it (GPT-2 ID quality 0.00 before any RL update)."""
    import random

    feats = [encode_sft_example(tok, t, y, cfg, family)
             for t, y in zip(id_train["text"], id_train["target"])]
    params = [p for p in peft_model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=cfg.peft.warm_start_lr)
    bs = cfg.train.sft_batch_size
    epochs = 1 if cfg.smoke else cfg.peft.warm_start_epochs
    peft_model.to(device)
    peft_model.eval()   # no dropout, as in RL

    def batches(order):
        for i in range(0, len(order), bs):
            b = _pad_sft_batch([feats[j] for j in order[i:i + bs]], tok.pad_token_id)
            yield {k: v.to(device) for k, v in b.items()}, len(order[i:i + bs])

    def mean_nll():
        tot, n = 0.0, 0
        with torch.no_grad():
            for b, k in batches(list(range(len(feats)))):
                tot += float(peft_model(**b).loss) * k
                n += k
        return tot / max(n, 1)

    before = mean_nll()
    rng = random.Random(cfg.seed)
    for _ in range(epochs):
        order = list(range(len(feats)))
        rng.shuffle(order)
        for b, _k in batches(order):
            opt.zero_grad()
            peft_model(**b).loss.backward()
            opt.step()
    after = mean_nll()
    logger.info("adapter warm start: %d epoch(s) at lr %.0e, ID NLL %.3f -> %.3f",
                epochs, cfg.peft.warm_start_lr, before, after)
    return {"epochs": epochs, "lr": cfg.peft.warm_start_lr, "nll_before": before, "nll_after": after}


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


def run_sft(
    cfg: ExperimentConfig,
    bundle: Optional[TaskBundle] = None,
    force: bool = False,
) -> str:
    path = _run_sft(cfg, bundle, force)
    _check_cached_recipe(path, cfg)
    return path


def _run_sft(cfg: ExperimentConfig, bundle: Optional[TaskBundle], force: bool) -> str:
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
        for _ in range(5400):  # wait up to ~3 h for another builder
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
    family = cfg.model_family if cfg.model_family != "auto" else detect_family(cfg.model, cache_dir=cfg.cache_dir)
    tok = AutoTokenizer.from_pretrained(cfg.model, cache_dir=cfg.cache_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # add the task token as a real special token (matches the original recipe)
    if cfg.task_token and cfg.task_token not in tok.get_vocab():
        tok.add_special_tokens({"additional_special_tokens": [cfg.task_token]})

    if bundle is None:
        bundle = load_bundle(cfg.dataset, cfg.cache_dir, seed=cfg.seed,
                             smoke=cfg.smoke, smoke_size=cfg.smoke_size,
                             holdout_val=cfg.holdout_val, val_size=cfg.val_size)
    id_train = bundle.id_train  # ID ONLY

    # Large models (>1.1B, e.g. OLMo-2-1B at 1.48B) don't fit full SFT with fp32 AdamW
    # on a 24GB GPU; use 8-bit paged Adam + gradient checkpointing + small batch.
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

    cut = truncated_labels(tok, id_train["target"], cfg.max_target_len, family)
    if cut:
        logger.warning("%d label(s) exceed max_target_len=%d tokens and are truncated; these "
                       "classes cannot be predicted exactly: %s", len(cut), cfg.max_target_len, cut)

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
        def preprocess(ex):
            return encode_sft_example(tok, ex["text"], ex["target"], cfg, family)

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
    # sft_meta.json marks the checkpoint complete for concurrent runs: write it in one step
    meta_path = os.path.join(path, "sft_meta.json")
    with open(meta_path + ".tmp", "w") as f:
        json.dump({"model": cfg.model, "family": family, "dataset": cfg.dataset,
                   "ft_regime": cfg.ft_regime, "seed": cfg.seed,
                   "n_train": len(id_train), "truncated_labels": cut, **_recipe(cfg)}, f, indent=2)
    os.replace(meta_path + ".tmp", meta_path)
    shutil.rmtree(os.path.join(path, "_ckpt"), ignore_errors=True)
    logger.info("Saved SFT checkpoint -> %s", path)
    return path
