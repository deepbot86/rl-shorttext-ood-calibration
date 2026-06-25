"""calib.models.peft — full / LoRA / prompt / prefix regimes for the RL phase.

The fine-tuning regime applies to the RL calibration phase (the contribution); SFT
stays full and is shared across regimes. PEFT wraps the policy's backbone so only the
adapter (+ temperature head) trains; we record trainable %, then merge the adapter
before saving so the eval loads a uniform full model (and the "no extra inference
params" claim holds).
"""

from __future__ import annotations

import logging
from typing import Tuple

logger = logging.getLogger(__name__)

# Common attention/MLP projection leaf names across our backbones.
_LORA_CANDIDATES = (
    "q_proj", "v_proj", "k_proj", "out_proj", "fc1", "fc2",   # BART / OPT
    "q", "k", "v", "o", "wi", "wo", "wi_0", "wi_1",            # T5
    "c_attn", "c_proj", "c_fc",                                # GPT2
    "query_key_value", "dense", "Wqkv",                        # pythia / others
    "gate_proj", "up_proj", "down_proj",                       # qwen/llama MLP
)


def _task_type(family: str):
    from peft import TaskType
    return TaskType.SEQ_2_SEQ_LM if family == "encoder_decoder" else TaskType.CAUSAL_LM


def _lora_targets(model) -> list:
    names = set()
    for n, _ in model.named_modules():
        leaf = n.split(".")[-1]
        if leaf in _LORA_CANDIDATES:
            names.add(leaf)
    return sorted(names)


def trainable_param_stats(model) -> Tuple[int, int, float]:
    t = sum(p.numel() for p in model.parameters() if p.requires_grad)
    a = sum(p.numel() for p in model.parameters())
    return t, a, 100.0 * t / max(a, 1)


def apply_peft(model, cfg, family: str):
    """Wrap a base HF model with the configured adapter. regime='full' -> no-op."""
    regime = cfg.ft_regime
    if regime == "full":
        return model
    from peft import (
        LoraConfig, PrefixTuningConfig, PromptTuningConfig, get_peft_model,
    )

    tt = _task_type(family)
    if regime == "lora":
        targets = _lora_targets(model)
        if not targets:
            raise ValueError(f"No LoRA target modules found for {type(model).__name__}")
        pc = LoraConfig(task_type=tt, r=cfg.peft.lora_r, lora_alpha=cfg.peft.lora_alpha,
                        lora_dropout=cfg.peft.lora_dropout, target_modules=targets)
    elif regime == "prompt":
        pc = PromptTuningConfig(task_type=tt, num_virtual_tokens=cfg.peft.num_virtual_tokens)
    elif regime == "prefix":
        pc = PrefixTuningConfig(task_type=tt, num_virtual_tokens=cfg.peft.num_virtual_tokens)
    else:
        raise ValueError(f"Unknown ft_regime '{regime}'")

    peft_model = get_peft_model(model, pc)
    t, a, pct = trainable_param_stats(peft_model)
    logger.info("PEFT %s: %d/%d trainable params (%.3f%%)", regime, t, a, pct)
    return peft_model


def merge_peft(model):
    """Merge adapter weights into the base and return a plain HF model (idempotent)."""
    if hasattr(model, "merge_and_unload"):
        try:
            return model.merge_and_unload()
        except Exception as e:  # prompt/prefix tuning can't merge -> keep as-is
            logger.warning("merge_and_unload failed (%s); leaving adapter attached.", e)
            return model
    return model
