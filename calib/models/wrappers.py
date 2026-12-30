"""calib.models.wrappers — temperature + value-head model wrappers.

Temperature-head wrappers for both model families:

  * Seq2SeqTempValueHead  -> AutoModelForSeq2SeqLMWithValueHead  (BART, T5, Flan-T5)
  * CausalTempValueHead    -> AutoModelForCausalLMWithValueHead   (GPT2, Qwen2.5, OPT, Pythia, ...)

The temperature head predicts a per-input tau(x) from a pooled hidden state and
divides the logits by it inside forward() (so PPO optimizes the sampled
distribution) and inside generate() (via PerSampleTemperatureLogitsProcessor).

Family difference in tau pooling:
  * encoder-decoder: pool the ENCODER last hidden state over the input mask
    tau is a clean function of x.
  * decoder-only: there is no encoder, so pool the backbone's last hidden state.
    At generate() time the input is the prompt, so tau is a clean function of x.
    During PPO scoring forward(), input_ids is prompt+response; by default we
    pool over the full attention mask, but the trainer may set
    `model.set_tau_prompt_lengths([...])` to restrict pooling to the prompt
    region so tau stays a function of x only.
"""

from __future__ import annotations

import os
from typing import List, Optional

import torch
import torch.nn as nn
from transformers import AutoConfig
from transformers.generation.logits_process import LogitsProcessorList
from trl import AutoModelForCausalLMWithValueHead, AutoModelForSeq2SeqLMWithValueHead

from calib.models.plain_wrapper import mask_position_ids
from calib.models.temp_head import (
    PerSampleTemperatureLogitsProcessor,
    build_temperature_head,
    masked_mean,
    neutralize_temperature_head,
    resolve_hidden_size,
    tau_from_t01,
)

_TEMP_HEAD_FILE = "temperature_head.pt"


class _TempHeadMixin:
    """Shared temperature-head logic for both families."""

    def _setup_temp_head(self, tau_min: float, tau_max: float, head_hidden: Optional[int]) -> None:
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.is_peft_model = bool(getattr(self.pretrained_model, "is_peft_model", False))
        if hasattr(self.pretrained_model, "active_peft_config"):
            self.active_peft_config = self.pretrained_model.active_peft_config
        d = resolve_hidden_size(self.pretrained_model.config)
        self.temperature_head = build_temperature_head(d, head_hidden)
        # neutral tau=1.0 init: preserves SFT distribution and keeps policy==ref at
        # step 0 (a saved temperature_head.pt, if any, is loaded afterwards).
        neutralize_temperature_head(self.temperature_head, self.tau_min, self.tau_max, init_tau=1.0)
        self._tau_prompt_lengths: Optional[torch.Tensor] = None

    # ---- hooks ---------------------------------------------------------- #
    def set_tau_prompt_lengths(self, lengths) -> None:
        """Optional: restrict decoder-only tau pooling to the first `lengths`
        tokens (the prompt) during PPO scoring forward()."""
        self._tau_prompt_lengths = (
            torch.as_tensor(lengths) if lengths is not None else None
        )

    def _pool_for_tau(self, input_ids, attention_mask):  # pragma: no cover
        raise NotImplementedError

    def _predict_tau(self, input_ids, attention_mask) -> torch.Tensor:
        pooled = self._pool_for_tau(input_ids, attention_mask)
        t01 = self.temperature_head(pooled).squeeze(-1)
        return tau_from_t01(t01, self.tau_min, self.tau_max)

    def _infer_attention_mask(self, input_ids, attention_mask):
        if attention_mask is not None:
            return attention_mask
        pad_id = getattr(self.pretrained_model.config, "pad_token_id", None)
        if pad_id is None:
            return torch.ones_like(input_ids)
        return (input_ids != pad_id).long()

    @staticmethod
    def _scale_logits(out, tau: torch.Tensor):
        if isinstance(out, tuple):
            logits = out[0]
            if logits is not None:
                logits = logits / tau.view(-1, 1, 1).to(logits.dtype)
            return (logits,) + out[1:]
        if getattr(out, "logits", None) is not None:
            out.logits = out.logits / tau.view(-1, 1, 1).to(out.logits.dtype)
        return out

    # ---- persistence ---------------------------------------------------- #
    def save_pretrained(self, save_directory: str, **kw):
        os.makedirs(save_directory, exist_ok=True)
        super().save_pretrained(save_directory, **kw)
        torch.save(
            self.temperature_head.state_dict(),
            os.path.join(save_directory, _TEMP_HEAD_FILE),
        )

    def _maybe_load_temp_head(self, model_name_or_path: str) -> None:
        thp = os.path.join(model_name_or_path, _TEMP_HEAD_FILE)
        if os.path.exists(thp):
            self.temperature_head.load_state_dict(torch.load(thp, map_location="cpu"))


class Seq2SeqTempValueHead(_TempHeadMixin, AutoModelForSeq2SeqLMWithValueHead):
    def __init__(self, pretrained_model, v_head=None, tau_min: float = 0.5,
                 tau_max: float = 2.5, head_hidden: Optional[int] = None, **kw):
        super().__init__(pretrained_model, **kw)
        self._setup_temp_head(tau_min, tau_max, head_hidden)

    def _pool_for_tau(self, input_ids, attention_mask):
        encoder = self.pretrained_model.get_encoder()
        enc = encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        return masked_mean(enc.last_hidden_state, attention_mask)

    def forward(self, *args, **kwargs):
        out = super().forward(*args, **kwargs)
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        if input_ids is None:
            return out
        attn = self._infer_attention_mask(input_ids, kwargs.get("attention_mask"))
        tau = self._predict_tau(input_ids, attn)
        return self._scale_logits(out, tau)

    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, logits_processor=None, **kwargs):
        attn = self._infer_attention_mask(input_ids, attention_mask)
        tau = self._predict_tau(input_ids, attn)
        proc = PerSampleTemperatureLogitsProcessor(temperatures=tau)
        lp = LogitsProcessorList(list(logits_processor) + [proc]) if logits_processor else LogitsProcessorList([proc])
        return self.pretrained_model.generate(
            input_ids=input_ids, attention_mask=attn, logits_processor=lp, **kwargs
        )


class CausalTempValueHead(_TempHeadMixin, AutoModelForCausalLMWithValueHead):
    def __init__(self, pretrained_model, v_head=None, tau_min: float = 0.5,
                 tau_max: float = 2.5, head_hidden: Optional[int] = None, **kw):
        super().__init__(pretrained_model, **kw)
        self._setup_temp_head(tau_min, tau_max, head_hidden)

    def _pool_for_tau(self, input_ids, attention_mask):
        out = self.pretrained_model(
            input_ids=input_ids, attention_mask=attention_mask,
            output_hidden_states=True, return_dict=True, use_cache=False,
            **mask_position_ids(self.pretrained_model, attention_mask),
        )
        hidden = out.hidden_states[-1]  # [B,T,D]
        pool_mask = attention_mask
        # Optionally restrict to the prompt region so tau == f(x) during scoring.
        if self._tau_prompt_lengths is not None:
            B, T = input_ids.shape
            lengths = self._tau_prompt_lengths.to(input_ids.device)
            ar = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T)
            prompt_region = (ar < lengths.unsqueeze(1)).long()
            pool_mask = attention_mask * prompt_region
            pool_mask = torch.where(pool_mask.sum(1, keepdim=True) > 0, pool_mask, attention_mask)
        return masked_mean(hidden, pool_mask)

    def forward(self, *args, **kwargs):
        out = super().forward(*args, **kwargs)
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        if input_ids is None:
            return out
        attn = self._infer_attention_mask(input_ids, kwargs.get("attention_mask"))
        tau = self._predict_tau(input_ids, attn)
        return self._scale_logits(out, tau)

    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, logits_processor=None, **kwargs):
        attn = self._infer_attention_mask(input_ids, attention_mask)
        tau = self._predict_tau(input_ids, attn)
        proc = PerSampleTemperatureLogitsProcessor(temperatures=tau)
        lp = LogitsProcessorList(list(logits_processor) + [proc]) if logits_processor else LogitsProcessorList([proc])
        return self.pretrained_model.generate(
            input_ids=input_ids, attention_mask=attn, logits_processor=lp, **kwargs
        )


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
def detect_family(model_name_or_path: str, cache_dir: Optional[str] = None) -> str:
    # cache_dir must be the one every other from_pretrained call uses: without it a hub id
    # resolves under $HF_HOME/hub, which an offline run (HF_HUB_OFFLINE=1) does not have
    cfg = AutoConfig.from_pretrained(model_name_or_path, cache_dir=cache_dir)
    return "encoder_decoder" if getattr(cfg, "is_encoder_decoder", False) else "decoder_only"


def load_temp_value_model(
    model_name_or_path: str,
    family: str = "auto",
    tau_min: float = 0.5,
    tau_max: float = 2.5,
    head_hidden: Optional[int] = None,
):
    """Load a backbone (or SFT checkpoint) and wrap it with temperature + value
    heads, picking the right family. Loads a saved temperature_head.pt if present.
    """
    if family == "auto":
        family = detect_family(model_name_or_path)

    if family == "encoder_decoder":
        base = AutoModelForSeq2SeqLMWithValueHead.from_pretrained(model_name_or_path)
        obj = Seq2SeqTempValueHead(
            base.pretrained_model, v_head=base.v_head,
            tau_min=tau_min, tau_max=tau_max, head_hidden=head_hidden,
        )
    elif family == "decoder_only":
        base = AutoModelForCausalLMWithValueHead.from_pretrained(model_name_or_path)
        obj = CausalTempValueHead(
            base.pretrained_model, v_head=base.v_head,
            tau_min=tau_min, tau_max=tau_max, head_hidden=head_hidden,
        )
    else:
        raise ValueError(f"Unknown family '{family}'")

    # preserve the TRL value head trained weights
    try:
        obj.v_head.load_state_dict(base.v_head.state_dict())
    except Exception:
        pass
    obj._maybe_load_temp_head(model_name_or_path)
    return obj, family
