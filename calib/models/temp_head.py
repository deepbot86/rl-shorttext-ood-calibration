"""calib.models.temp_head — shared temperature-head primitives.

Deduplicated from the four original scripts (PerSampleTemperatureLogitsProcessor,
_masked_mean, the temperature head). Used by both encoder-decoder and
decoder-only wrappers so the temperature mechanism generalizes across families.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers.generation.logits_process import LogitsProcessor


class PerSampleTemperatureLogitsProcessor(LogitsProcessor):
    """Divide logits by a per-sample temperature [B]. Beam-expansion aware
    (kept from rl_finetune_intent.py)."""

    def __init__(self, temperatures: torch.Tensor, eps: float = 1e-6):
        self._temps = temperatures
        self._eps = eps

    def __call__(self, input_ids, scores):
        batch_size = scores.size(0)
        original = self._temps.size(0)
        if batch_size != original and original > 0 and batch_size % original == 0:
            temps = self._temps.repeat_interleave(batch_size // original)
        else:
            temps = self._temps
        temps = temps.to(device=scores.device, dtype=scores.dtype).clamp_min(self._eps)
        out = scores / temps.unsqueeze(1)
        # guard sampling: NaN/inf logits (e.g. fp16 overflow) crash torch.multinomial
        # with a device-side assert. Replace non-finite with finite extremes.
        if not torch.isfinite(out).all():
            out = torch.nan_to_num(out, nan=-1e4, posinf=1e4, neginf=-1e4)
        return out


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over the time axis using an attention mask. x:[B,T,D] mask:[B,T]."""
    denom = mask.sum(dim=1, keepdim=True).clamp_min(1)
    return (x * mask.unsqueeze(-1)).sum(dim=1) / denom


def resolve_hidden_size(config) -> int:
    """Work across families: BART/T5 expose d_model, GPT2 n_embd (aliased to
    hidden_size), Qwen2/Pythia expose hidden_size. OPT is special: its last hidden
    state is `word_embed_proj_dim` (512 for opt-350m), which differs from hidden_size."""
    wep = getattr(config, "word_embed_proj_dim", None)
    if isinstance(wep, int) and wep > 0:
        return wep
    for attr in ("hidden_size", "d_model", "n_embd"):
        val = getattr(config, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    raise AttributeError(
        f"Could not resolve hidden size from config of type {type(config).__name__}"
    )


def build_temperature_head(hidden_size: int, head_hidden: int | None = None) -> nn.Module:
    """Linear head by default (matches existing code); 2-layer MLP if head_hidden
    is set (the entropy-rl skill lists head capacity as an ablation)."""
    if head_hidden and head_hidden > 0:
        return nn.Sequential(
            nn.Linear(hidden_size, head_hidden),
            nn.Tanh(),
            nn.Linear(head_hidden, 1),
            nn.Sigmoid(),
        )
    return nn.Sequential(nn.Linear(hidden_size, 1), nn.Sigmoid())


def neutralize_temperature_head(head: nn.Module, tau_min: float, tau_max: float,
                                init_tau: float = 1.0) -> None:
    """Initialize the head so it outputs a constant tau == init_tau regardless of
    input (zero the final Linear weight, set its bias to the matching sigmoid logit).

    Critical for RL stability: the SFT checkpoint has no saved temperature head, so
    without this the policy and the frozen reference would get DIFFERENT random taus
    -> different distributions -> nonzero/negative KL at step 0 -> PPO reward
    inflation and policy collapse. Starting at tau=1.0 also preserves the SFT
    distribution exactly at the first RL step.
    """
    import math

    # find the last Linear in the head
    last_linear = None
    for m in head.modules():
        if isinstance(m, nn.Linear):
            last_linear = m
    if last_linear is None:
        return
    t01 = (float(init_tau) - tau_min) / max(tau_max - tau_min, 1e-6)
    t01 = min(max(t01, 1e-4), 1 - 1e-4)
    bias = math.log(t01 / (1 - t01))  # logit
    with torch.no_grad():
        last_linear.weight.zero_()
        last_linear.bias.fill_(bias)


def tau_from_t01(t01: torch.Tensor, tau_min: float, tau_max: float) -> torch.Tensor:
    return tau_min + (tau_max - tau_min) * t01
