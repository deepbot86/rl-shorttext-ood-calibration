"""calib.models.plain_wrapper — value-head-free temperature-head model.

TRL's *WithValueHead wrappers reject prompt-learning PEFT ("PromptLearningConfig is
not supported for PPO training"). The self-critical RL path does not need a value head,
so for prompt/prefix tuning we wrap a plain HF model (optionally PEFT-adapted) with just
the temperature head. Handles the soft-prompt sequence offset for logp/scoring.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM
from transformers.generation.logits_process import LogitsProcessorList

from calib.models.temp_head import (
    PerSampleTemperatureLogitsProcessor, build_temperature_head, masked_mean,
    neutralize_temperature_head, resolve_hidden_size, tau_from_t01,
)

_TEMP_FILE = "temperature_head.pt"


def peft_prompt_offset(pretrained_model, family: str) -> int:
    """#prepended virtual tokens that shift causal logits/hidden positions.
    Prompt/P-tuning prepend tokens (offset for decoder-only); prefix tuning uses
    past_key_values (no length change); seq2seq prepends to the encoder only."""
    try:
        from peft import PeftModel
        from peft.utils import PeftType
    except Exception:
        return 0
    if not isinstance(pretrained_model, PeftModel):
        return 0
    cfg = pretrained_model.active_peft_config
    if getattr(cfg, "peft_type", None) in (PeftType.PROMPT_TUNING, PeftType.P_TUNING):
        return int(getattr(cfg, "num_virtual_tokens", 0)) if family == "decoder_only" else 0
    return 0


def mask_position_ids(model, attention_mask) -> dict:
    """`{"position_ids": ...}` counting real tokens only, as `generate` does, or {} if
    the model's forward takes no position ids. Models with learned absolute positions
    (GPT-2) otherwise place a left-padded row at shifted positions in a plain forward."""
    import inspect
    if hasattr(model, "active_peft_config"):
        # prompt / prefix tuning discards position ids; LoRA passes them on to the
        # wrapped model, whose signature is the one to inspect
        if getattr(model.active_peft_config, "is_prompt_learning", False):
            return {}
        model = model.get_base_model()
    try:
        if "position_ids" not in inspect.signature(model.forward).parameters:
            return {}
    except (TypeError, ValueError):
        return {}
    return {"position_ids": (attention_mask.long().cumsum(-1) - 1).clamp_min(0)}


class TempHeadModel(nn.Module):
    def __init__(self, pretrained_model, family: str, tau_min: float = 0.5,
                 tau_max: float = 2.5, head_hidden: Optional[int] = None):
        super().__init__()
        self.pretrained_model = pretrained_model
        self.family = family
        self.tau_min, self.tau_max = float(tau_min), float(tau_max)
        cfg = self._base().config
        d = resolve_hidden_size(cfg)
        self.temperature_head = build_temperature_head(d, head_hidden)
        neutralize_temperature_head(self.temperature_head, tau_min, tau_max, 1.0)
        self._tau_prompt_lengths = None

    def set_tau_prompt_lengths(self, lengths):
        self._tau_prompt_lengths = torch.as_tensor(lengths) if lengths is not None else None

    def _base(self):
        """Underlying (frozen) HF model, bypassing the PEFT soft prompt for clean
        hidden states used by the temperature head."""
        m = self.pretrained_model
        return m.get_base_model() if hasattr(m, "get_base_model") else m

    def _infer_mask(self, input_ids, attention_mask):
        if attention_mask is not None:
            return attention_mask
        pad = getattr(self._base().config, "pad_token_id", None)
        return torch.ones_like(input_ids) if pad is None else (input_ids != pad).long()

    def _pool_for_tau(self, input_ids, attention_mask):
        base = self._base()
        if self.family == "encoder_decoder":
            enc = base.get_encoder()(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            return masked_mean(enc.last_hidden_state, attention_mask)
        out = base(input_ids=input_ids, attention_mask=attention_mask,
                   output_hidden_states=True, return_dict=True, use_cache=False,
                   **mask_position_ids(base, attention_mask))
        pool_mask = attention_mask
        if self._tau_prompt_lengths is not None:   # tau == f(prompt) while scoring
            ar = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
            prompt = (ar < self._tau_prompt_lengths.to(input_ids.device).unsqueeze(1)).long()
            pool_mask = attention_mask * prompt
            pool_mask = torch.where(pool_mask.sum(1, keepdim=True) > 0, pool_mask, attention_mask)
        return masked_mean(out.hidden_states[-1], pool_mask)

    def _predict_tau(self, input_ids, attention_mask):
        t01 = self.temperature_head(self._pool_for_tau(input_ids, attention_mask)).squeeze(-1)
        return tau_from_t01(t01, self.tau_min, self.tau_max)

    def forward(self, *args, **kwargs):
        out = self.pretrained_model(*args, **kwargs)
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        if input_ids is None or getattr(out, "logits", None) is None:
            return out
        attn = self._infer_mask(input_ids, kwargs.get("attention_mask"))
        tau = self._predict_tau(input_ids, attn)
        out.logits = out.logits / tau.view(-1, 1, 1).to(out.logits.dtype)
        return out

    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, logits_processor=None, **kwargs):
        attn = self._infer_mask(input_ids, attention_mask)
        tau = self._predict_tau(input_ids, attn)
        proc = PerSampleTemperatureLogitsProcessor(temperatures=tau)
        lp = LogitsProcessorList(list(logits_processor) + [proc]) if logits_processor else LogitsProcessorList([proc])
        return self.pretrained_model.generate(input_ids=input_ids, attention_mask=attn,
                                              logits_processor=lp, **kwargs)

    def save_pretrained(self, save_directory: str, **kw):
        os.makedirs(save_directory, exist_ok=True)
        # PEFT adapter (prompt/prefix can't merge) or full model
        self.pretrained_model.save_pretrained(save_directory)
        torch.save(self.temperature_head.state_dict(), os.path.join(save_directory, _TEMP_FILE))

    def maybe_load_temp_head(self, path):
        thp = os.path.join(path, _TEMP_FILE)
        if os.path.exists(thp):
            self.temperature_head.load_state_dict(torch.load(thp, map_location="cpu"))


def load_plain_temp_model(model_name_or_path, family, tau_min=0.5, tau_max=2.5,
                          head_hidden=None, peft_cfg=None):
    """Load a plain HF model (+ optional PEFT adapter config) wrapped with a temp head."""
    cls = AutoModelForSeq2SeqLM if family == "encoder_decoder" else AutoModelForCausalLM
    base = cls.from_pretrained(model_name_or_path)
    if peft_cfg is not None:
        from peft import get_peft_model
        base = get_peft_model(base, peft_cfg)
    obj = TempHeadModel(base, family, tau_min, tau_max, head_hidden)
    obj.maybe_load_temp_head(model_name_or_path)
    return obj


def load_plain_temp_with_adapter(base_path, adapter_path, family, tau_min=0.5, tau_max=2.5):
    """Eval-time: load frozen base + saved prompt/prefix adapter + temp head."""
    from peft import PeftModel
    cls = AutoModelForSeq2SeqLM if family == "encoder_decoder" else AutoModelForCausalLM
    base = cls.from_pretrained(base_path)
    peft_model = PeftModel.from_pretrained(base, adapter_path)
    obj = TempHeadModel(peft_model, family, tau_min, tau_max)
    obj.maybe_load_temp_head(adapter_path)
    return obj
