"""calib.rl.entropy_trainer — entropy-aware RL post-training.

Trains the temperature head (and, after a head-only warm-up, the backbone) of an
SFT checkpoint with the entropy-aware reward, for encoder-decoder and decoder-only
models alike. The policy-gradient estimator is selected by ``cfg.train.rl_algo``:

  self_critical  REINFORCE with a greedy-decode baseline (default; on-policy, one
                 update per batch, KL-to-reference as a separate loss term).
  grpo           Group-relative policy optimisation (Shao et al., 2024): G samples
                 per prompt, advantage = per-prompt z-score of the reward, clipped
                 importance-ratio objective, KL-to-reference as a separate loss term.
  reinforce_pp   REINFORCE++ (Hu et al., 2025): token-level KL folded into the
                 reward, advantages normalised over the whole batch, clipped
                 importance-ratio objective, no critic.
  ppo            TRL's PPOTrainer with a learned value head.

self_critical, grpo and reinforce_pp share the reward, the temperature head, the
frozen SFT reference policy and the KL coefficient. Besides the advantage they differ
in three ways that follow from the estimator: grpo draws G samples per prompt, the two
clipped-ratio estimators take several updates per batch while self_critical takes one,
and reinforce_pp folds the KL penalty into the reward where the other two add it to the
loss. Every estimator samples and scores without dropout, so the update is computed
under the distribution the samples were drawn from.

tau fidelity: for encoder-decoder models tau = f(x), pooled from the encoder. For
decoder-only models tau is f(prompt) at generation time, and the self_critical, grpo
and reinforce_pp scoring forwards restrict the pooling to the prompt as well. Only the
ppo (TRL) scoring forward pools tau over prompt+response (an approximation).
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
from transformers import AutoTokenizer
from trl import PPOConfig, PPOTrainer

from calib.baselines.detectors import batch_logit_scores
from calib.config import ExperimentConfig
from calib.data import TaskBundle, load_bundle
from calib.framing import build_input
from calib.models import detect_family, load_temp_value_model
from calib.rl.rewards import average_logprob_of_reference, compute_entropy_rewards

logger = logging.getLogger(__name__)


@dataclass
class PadCollator:
    """Pad input_ids/attention_mask on the tokenizer's side; carry reference+is_ood."""
    tokenizer: object

    def __call__(self, features):
        side = getattr(self.tokenizer, "padding_side", "right")
        pad_id = self.tokenizer.pad_token_id
        maxlen = max(len(f["input_ids"]) for f in features)
        ids, attn = [], []
        for f in features:
            n = len(f["input_ids"])
            p = [pad_id] * (maxlen - n)
            a = [0] * (maxlen - n)
            if side == "left":
                ids.append(p + f["input_ids"]); attn.append(a + [1] * n)
            else:
                ids.append(f["input_ids"] + p); attn.append([1] * n + a)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "reference": [f["reference"] for f in features],
            "is_ood": [bool(f["is_ood"]) for f in features],
        }


class _MapWrapper(torch.utils.data.Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return self.ds.num_rows

    def __getitem__(self, i):
        return self.ds[i]


def _build_rl_dataset(cfg, bundle, tokenizer, family):
    # the hub stores these train splits grouped by intent: draw the subset at random
    n_id = min(cfg.id_sample_size, len(bundle.id_train))
    id_ds = bundle.id_train.shuffle(seed=cfg.seed).select(range(n_id))
    ood_pool = bundle.ood_train
    n_ood = min(n_id, len(ood_pool)) if ood_pool is not None else 0
    ood_ds = ood_pool.shuffle(seed=cfg.seed).select(range(n_ood)) if n_ood else None

    def to_rows(ds):
        rows = []
        for ex in ds:
            inp = build_input(cfg.task_token, ex["text"], family)
            enc = tokenizer(inp, truncation=True, max_length=cfg.max_input_len)
            if len(enc["input_ids"]) == 0:
                continue
            rows.append({"input_ids": enc["input_ids"],
                         "attention_mask": enc["attention_mask"],
                         "reference": ex["target"], "is_ood": bool(ex["is_ood"])})
        return rows

    from datasets import Dataset as HFDataset
    rows = to_rows(id_ds) + (to_rows(ood_ds) if ood_ds is not None else [])
    ds = HFDataset.from_list(rows).shuffle(seed=cfg.seed)
    return ds


def run_entropy_rl(
    cfg: ExperimentConfig,
    sft_path: str,
    bundle: Optional[TaskBundle] = None,
    out_dir: Optional[str] = None,
) -> str:
    family = cfg.model_family if cfg.model_family != "auto" else detect_family(sft_path)
    tokenizer = AutoTokenizer.from_pretrained(sft_path, cache_dir=cfg.cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if family == "decoder_only":
        tokenizer.padding_side = "left"

    if bundle is None:
        bundle = load_bundle(cfg.dataset, cfg.cache_dir, seed=cfg.seed,
                             smoke=cfg.smoke, smoke_size=cfg.smoke_size,
                             holdout_val=cfg.holdout_val, val_size=cfg.val_size)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    warm_start = None

    from calib.models.peft import apply_peft, merge_peft, trainable_param_stats
    _soft_prompt = cfg.ft_regime in ("prompt", "prefix")
    if _soft_prompt:
        # value-head-free path (TRL's value-head wrapper rejects prompt-learning PEFT)
        from calib.models.peft import _task_type
        from calib.models.plain_wrapper import load_plain_temp_model
        from peft import PrefixTuningConfig, PromptTuningConfig
        tt = _task_type(family)
        pc = (PromptTuningConfig(task_type=tt, num_virtual_tokens=cfg.peft.num_virtual_tokens)
              if cfg.ft_regime == "prompt"
              else PrefixTuningConfig(task_type=tt, num_virtual_tokens=cfg.peft.num_virtual_tokens))
        model = load_plain_temp_model(sft_path, family, cfg.entropy.tau_min, cfg.entropy.tau_max, peft_cfg=pc)
        ref_model = load_plain_temp_model(sft_path, family, cfg.entropy.tau_min, cfg.entropy.tau_max, peft_cfg=pc)
        if cfg.peft.warm_start_epochs:
            from calib.train.sft import warm_start_adapter
            warm_start = warm_start_adapter(model.pretrained_model, tokenizer, bundle.id_train,
                                            cfg, family, device)
        # KL=0 at init: ref == policy (copy adapter + temp head)
        ref_model.pretrained_model.load_state_dict(model.pretrained_model.state_dict())
        ref_model.temperature_head.load_state_dict(model.temperature_head.state_dict())
        for p in ref_model.parameters():
            p.requires_grad_(False)
        ref_model.eval()
        peft_stats = trainable_param_stats(model)
    else:
        model, family = load_temp_value_model(sft_path, family=family,
                                              tau_min=cfg.entropy.tau_min, tau_max=cfg.entropy.tau_max)
        ref_model, _ = load_temp_value_model(sft_path, family=family,
                                             tau_min=cfg.entropy.tau_min, tau_max=cfg.entropy.tau_max)
        # CRITICAL: ref temp head == policy so KL(policy||ref)=0 at step 0.
        ref_model.temperature_head.load_state_dict(model.temperature_head.state_dict())
        for p in ref_model.parameters():
            p.requires_grad_(False)
        ref_model.eval()
        # PEFT (LoRA) applies to the RL phase; SFT stays full + shared.
        if cfg.ft_regime != "full":
            model.pretrained_model = apply_peft(model.pretrained_model, cfg, family)
        peft_stats = trainable_param_stats(model)

    # Train in fp32 at every size. A model cast to bf16 has no fp32 master weights, and
    # updates of ~lr*grad (1e-6..1e-5) round away against bf16 weights: >0.7B models
    # trained this way did not change at all (KL stayed 0). A 1.5B model in fp32 with Adam
    # needs ~30 GB, well within one H200/B200.

    rl_ds = _build_rl_dataset(cfg, bundle, tokenizer, family)
    n_id = sum(1 for r in rl_ds["is_ood"] if not r)
    logger.info("Entropy-RL %s (%s): %d examples (ID=%d, OOD=%d)",
                cfg.model_alias, family, len(rl_ds), n_id, len(rl_ds) - n_id)

    algo = cfg.train.rl_algo
    if algo in ("self_critical", "reinforce"):
        step = _self_critical_train(cfg, model, ref_model, tokenizer, family, rl_ds, device)
    elif algo in ("grpo", "reinforce_pp"):
        step = _clipped_ratio_train(cfg, model, ref_model, tokenizer, family, rl_ds, device)
    elif algo == "ppo":
        step = _ppo_train(cfg, model, ref_model, tokenizer, family, rl_ds)
    else:
        raise ValueError(f"Unknown train.rl_algo '{algo}'")

    out_dir = out_dir or os.path.join(cfg.output_root, cfg.exp_id, "model")
    os.makedirs(out_dir, exist_ok=True)
    if cfg.ft_regime == "lora":
        model.pretrained_model = merge_peft(model.pretrained_model)  # LoRA merges into base
    # prompt/prefix: save the (non-mergeable) adapter + temp head; eval reloads base+adapter
    model.save_pretrained(out_dir, max_shard_size="40GB")
    tokenizer.save_pretrained(out_dir)
    with open(os.path.join(out_dir, "rl_meta.json"), "w") as f:
        json.dump({"method": "entropy_rl", "rl_algo": cfg.train.rl_algo, "family": family,
                   "sft_path": sft_path, "steps": step, "seed": cfg.seed,
                   "group_size": cfg.train.group_size if algo == "grpo" else 1,
                   "ft_regime": cfg.ft_regime, "soft_prompt": _soft_prompt,
                   "trainable_params": peft_stats[0],
                   "total_params": peft_stats[1], "trainable_pct": peft_stats[2],
                   "adapter_lr": cfg.peft.adapter_lr, "warm_start": warm_start}, f, indent=2)
    logger.info("Saved entropy-RL model -> %s", out_dir)
    return out_dir


def _ppo_train(cfg, model, ref_model, tokenizer, family, rl_ds) -> int:
    bs = min(cfg.train.batch_size, len(rl_ds))
    mbs = min(cfg.train.mini_batch_size, bs)
    bs = (bs // mbs) * mbs or mbs
    ppo_config = PPOConfig(
        learning_rate=cfg.train.lr, batch_size=bs, mini_batch_size=mbs,
        ppo_epochs=cfg.train.ppo_epochs, cliprange=0.2,
        init_kl_coef=cfg.train.init_kl_coef, target_kl=cfg.train.target_kl,
        adap_kl_ctrl=cfg.train.adap_kl_ctrl, kl_penalty="kl", log_with=None,
    )
    ppo_trainer = PPOTrainer(
        config=ppo_config, model=model, ref_model=ref_model, tokenizer=tokenizer,
        dataset=_MapWrapper(rl_ds), data_collator=PadCollator(tokenizer),
    )
    base_for_q = model.pretrained_model
    device = ppo_trainer.accelerator.device

    gen_kwargs = dict(
        do_sample=True, top_k=0, top_p=1.0, num_beams=1,
        min_new_tokens=1, max_new_tokens=cfg.max_target_len,
        pad_token_id=tokenizer.pad_token_id,
        output_scores=True, return_dict_in_generate=True,
    )

    eos_id = tokenizer.eos_token_id
    max_steps = cfg.smoke_rl_steps if cfg.smoke else 10 ** 9
    step = 0
    model.train()
    for epoch in range(1 if cfg.smoke else cfg.train.rl_epochs):
        for batch in ppo_trainer.dataloader:
            if step >= max_steps:
                break
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            is_ood = batch["is_ood"]
            refs = batch["reference"]

            out = model.generate(input_ids=input_ids, attention_mask=attn, **gen_kwargs)
            scores_list = [s.to(device) for s in out.scores]
            T = len(scores_list)
            P = input_ids.size(1)
            if family == "encoder_decoder":
                gen_tokens = out.sequences[:, 1 : 1 + T]
            else:
                gen_tokens = out.sequences[:, P : P + T]

            B = gen_tokens.size(0)
            gen_mask = _eos_mask(gen_tokens, eos_id, T, device)
            H = batch_logit_scores(scores_list, gen_mask)["entropy"]

            Q = np.zeros(B)
            idm = np.array([not o for o in is_ood])
            if idm.any():
                idx = np.where(idm)[0]
                q = average_logprob_of_reference(
                    base_for_q, tokenizer, input_ids[idx], attn[idx],
                    [refs[i] for i in idx], family, cfg.max_target_len, device)
                Q[idx] = q.float().cpu().numpy()

            rewards = compute_entropy_rewards(H, is_ood, Q, cfg.entropy)
            reward_tensors = [torch.tensor(r, dtype=torch.float32, device=device) for r in rewards]

            if family == "encoder_decoder":
                query_tensors = [q for q in input_ids]
                response_tensors = [r for r in out.sequences]
            else:
                query_tensors, response_tensors = [], []
                for i in range(B):
                    am = attn[i].bool()
                    query_tensors.append(input_ids[i][am])
                    resp = out.sequences[i][P:]
                    if eos_id is not None and (resp == eos_id).any():
                        cut = int((resp == eos_id).int().argmax()) + 1
                        resp = resp[:cut]
                    response_tensors.append(resp if len(resp) > 0 else out.sequences[i][P:P + 1])

            stats = ppo_trainer.step(query_tensors, response_tensors, reward_tensors)
            gap = (np.mean(H[~idm]) - np.mean(H[idm])) if (idm.any() and (~idm).any()) else float("nan")
            kl = stats.get("objective/kl", stats.get("ppo/mean_non_score_reward", float("nan")))
            logger.info("ppo step %d | reward=%.3f H_id=%.3f H_ood=%.3f gap=%+.3f kl=%.3f",
                        step, float(np.mean(rewards)),
                        float(np.mean(H[idm])) if idm.any() else float("nan"),
                        float(np.mean(H[~idm])) if (~idm).any() else float("nan"),
                        gap, float(kl))
            step += 1
        if step >= max_steps:
            break
    return step


# --------------------------------------------------------------------------- #
# Shared scoring helpers, then self-critical (REINFORCE with greedy baseline).
# Advantage = R(sample) - R(greedy); a self-consistent KL-to-reference penalty is
# computed from the same forward pass.
# --------------------------------------------------------------------------- #
def _eos_mask(gen_tokens, eos_id, T, device):
    B = gen_tokens.size(0)
    mask = torch.ones(B, T, device=device)
    if eos_id is not None and T > 0:
        is_eos = (gen_tokens == eos_id).int()
        first_eos = torch.where(is_eos.any(1), is_eos.argmax(1),
                                torch.full((B,), T - 1, device=device))
        ar = torch.arange(T, device=device).unsqueeze(0)
        mask = (ar <= first_eos.unsqueeze(1)).float()
    return mask


def _raw_entropy_reward(H, q, is_ood, ent_cfg):
    H = np.asarray(H, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    ood = np.asarray([bool(o) for o in is_ood])
    return np.where(ood,
                    ent_cfg.lambda_e * (H - ent_cfg.h0),
                    ent_cfg.lambda_q * q - ent_cfg.lambda_c * H)


def _token_logp(logits, targets, pad_id):
    logp = torch.log_softmax(logits.float(), dim=-1)
    tok = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    mask = (targets != pad_id).float()
    return tok, mask


def _accepts_position_ids(model) -> bool:
    from calib.models.plain_wrapper import mask_position_ids
    base = getattr(model, "pretrained_model", model)
    return bool(mask_position_ids(base, torch.ones(1, 1, dtype=torch.long)))


_BANNED_LOGIT = -1e3   # generation scores at or below this were masked out by a logits processor


def banned_tokens(scores):
    """Tokens that generation's logits processors excluded, as {step: bool [B, V]},
    read off the processed scores (min_new_tokens bars EOS at the first step; BART
    forces BOS first and EOS at the length limit). Only steps with a ban are kept."""
    out = {}
    for t, sc in enumerate(scores):
        b = sc <= _BANNED_LOGIT
        if b.any():
            out[t] = b
    return out


def _token_logps(model, ref_model, query_ids, query_attn, full_seqs,
                 family, P, pad_id, off=0, eos_id=None, as_sampled=False, banned=None):
    """Per-token log-probs of a sampled response under the policy (with grad) and
    under the frozen reference, from one teacher-forced forward each.
    Returns (policy_logp, ref_logp, mask), all [B, T]; mask is 0 on padding.
    `ref_model=None` skips the reference forward and returns ref_logp=None.

    With `as_sampled` the scores reproduce the distribution `generate` sampled from,
    which importance ratios require: decoder-only position ids follow the attention
    mask (left padding), the tokens in `banned` (see `banned_tokens`) are excluded,
    and the mask runs through the first EOS instead of testing for the pad id (which
    is the EOS id for tokenizers without a pad token). A forced token then has
    log-prob 0 under every model and contributes no gradient.
    """
    if family == "encoder_decoder":
        resp = full_seqs
        dec_in = resp[:, :-1]
        targets = resp[:, 1:].contiguous()
        logits = model(input_ids=query_ids, attention_mask=query_attn, decoder_input_ids=dec_in)[0]
        rlogits = None
        if ref_model is not None:
            with torch.no_grad():
                rlogits = ref_model(input_ids=query_ids, attention_mask=query_attn, decoder_input_ids=dec_in)[0]
    else:
        full = full_seqs
        targets = full[:, P:].contiguous()
        kw = {}
        if as_sampled:
            # the prompt is left-padded; everything from column P on was generated
            amask = torch.cat([query_attn, torch.ones_like(targets)], dim=1)
            if off == 0 and _accepts_position_ids(model):
                kw["position_ids"] = (amask.cumsum(-1) - 1).clamp_min(0)
        else:
            amask = (full != pad_id).long()
        # `off` accounts for prompt-tuning virtual tokens prepended to causal logits.
        logits = model(input_ids=full, attention_mask=amask, **kw)[0][:, off + P - 1: off + full.size(1) - 1, :]
        rlogits = None
        if ref_model is not None:
            with torch.no_grad():
                rlogits = ref_model(input_ids=full, attention_mask=amask, **kw)[0][:, off + P - 1: off + full.size(1) - 1, :]
    if as_sampled and banned:
        ban = torch.zeros(logits.shape, dtype=torch.bool, device=logits.device)
        for t, b in banned.items():
            ban[:, t] = b
        logits = logits.masked_fill(ban, float("-inf"))
        rlogits = rlogits.masked_fill(ban, float("-inf")) if rlogits is not None else None
    tok, mask = _token_logp(logits, targets, pad_id)
    rtok = None
    if rlogits is not None:
        with torch.no_grad():
            rtok, _ = _token_logp(rlogits, targets, pad_id)
    if as_sampled:
        mask = _eos_mask(targets, eos_id, targets.size(1), targets.device)
        # padding after EOS can be a banned token (-inf); keep it out of the arithmetic
        tok = tok.masked_fill(mask == 0, 0.0)
        rtok = rtok.masked_fill(mask == 0, 0.0) if rtok is not None else None
    return tok, rtok, mask


def _score_sampled(model, ref_model, query_ids, query_attn, full_seqs, family, P,
                   pad_id, eos_id, banned, off=0):
    """`_token_logps` for sequences `generate` just sampled, under the distribution
    it sampled from: for decoder-only models tau is pooled over the prompt only, as
    at generation time. `ref_model=None` skips the reference."""
    wrapped = [m for m in (model, ref_model) if m is not None]
    if family == "decoder_only":
        lengths = torch.full((full_seqs.size(0),), P, device=full_seqs.device)
        for m in wrapped:
            m.set_tau_prompt_lengths(lengths)
    try:
        return _token_logps(model, ref_model, query_ids, query_attn, full_seqs, family, P,
                            pad_id, off=off, eos_id=eos_id, as_sampled=True, banned=banned)
    finally:  # generate() pools tau over its own input
        if family == "decoder_only":
            for m in wrapped:
                m.set_tau_prompt_lengths(None)


def _seq_logprob_and_kl(model, ref_model, query_ids, query_attn, full_seqs,
                        family, P, pad_id, off=0, eos_id=None, banned=None):
    """Mean-token logprob of the sampled response under the policy (with grad) and
    the penalty for leaving the reference over those tokens (same forward).

    The penalty is `reference_kl`, not the plain log-ratio log(pi/pi_ref): with the
    reference frozen the log-ratio has the gradient of logp itself, so as a loss term
    it only shifts the advantage by a constant and never pulls the policy back.

    The policy is scored without dropout, like the reference. Otherwise the ratio to
    the reference is dropout noise even when the two are identical, and the penalty,
    which is exponential in that ratio, swamps the reward gradient."""
    was_training = model.training
    model.eval()
    try:
        tok, rtok, mask = _score_sampled(model, ref_model, query_ids, query_attn, full_seqs,
                                         family, P, pad_id, eos_id, banned, off=off)
    finally:
        model.train(was_training)
    logp = (tok * mask).sum(1) / mask.sum(1).clamp_min(1)
    return logp, reference_kl(tok, rtok, mask)


def _build_optimizer(cfg, model):
    """Adam with separate head / backbone learning rates. Returns (opt, backbone_params)."""
    from calib.models.peft import rl_param_groups
    groups, backbone_params = rl_param_groups(cfg, model)
    return torch.optim.Adam(groups), backbone_params


def _self_critical_train(cfg, model, ref_model, tokenizer, family, rl_ds, device) -> int:
    from torch.nn.utils import clip_grad_norm_
    from torch.utils.data import DataLoader
    from calib.models.plain_wrapper import peft_prompt_offset

    model.to(device)
    ref_model.to(device)
    off = peft_prompt_offset(getattr(model, "pretrained_model", model), family)
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    bs = min(cfg.train.batch_size, len(rl_ds))
    loader = DataLoader(_MapWrapper(rl_ds), batch_size=bs, shuffle=True,
                        collate_fn=PadCollator(tokenizer))

    opt, backbone_params = _build_optimizer(cfg, model)
    for p in backbone_params:  # phase 1: head-only warm-up
        p.requires_grad_(False)
    backbone_frozen = True
    lambda_kl = cfg.train.init_kl_coef

    s_kw = dict(do_sample=True, top_k=0, top_p=1.0, num_beams=1, min_new_tokens=1,
                max_new_tokens=cfg.max_target_len, pad_token_id=pad_id,
                output_scores=True, return_dict_in_generate=True)
    g_kw = dict(do_sample=False, num_beams=1, min_new_tokens=1,
                max_new_tokens=cfg.max_target_len, pad_token_id=pad_id,
                output_scores=True, return_dict_in_generate=True)
    max_steps = cfg.smoke_rl_steps if cfg.smoke else 10 ** 9
    step = 0
    # sample from and score the same policy: no dropout, as at evaluation
    model.eval()

    def _H_preds(out, P):
        sl = [s.to(device) for s in out.scores]
        T = len(sl)
        gt = out.sequences[:, 1:1 + T] if family == "encoder_decoder" else out.sequences[:, P:P + T]
        H = batch_logit_scores(sl, _eos_mask(gt, eos_id, T, device))["entropy"]
        preds = [p.strip().lower() for p in tokenizer.batch_decode(gt, skip_special_tokens=True)]
        return H, preds

    for epoch in range(1 if cfg.smoke else cfg.train.rl_epochs):
        for batch in loader:
            if step >= max_steps:
                break
            if backbone_frozen and step >= cfg.train.warmup_head_steps:
                for p in backbone_params:
                    p.requires_grad_(True)
                backbone_frozen = False

            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            is_ood = batch["is_ood"]
            tgt = [r.strip().lower() for r in batch["reference"]]
            idm = np.array([not o for o in is_ood])
            P = input_ids.size(1)

            with torch.no_grad():
                s_out = model.generate(input_ids=input_ids, attention_mask=attn, **s_kw)
                g_out = model.generate(input_ids=input_ids, attention_mask=attn, **g_kw)
            banned = banned_tokens(s_out.scores)
            H_s, preds_s = _H_preds(s_out, P)
            H_g, preds_g = _H_preds(g_out, P)
            q_s = np.array([1.0 if (not o and preds_s[i] == tgt[i]) else 0.0 for i, o in enumerate(is_ood)])
            q_g = np.array([1.0 if (not o and preds_g[i] == tgt[i]) else 0.0 for i, o in enumerate(is_ood)])

            A = _raw_entropy_reward(H_s, q_s, is_ood, cfg.entropy) - \
                _raw_entropy_reward(H_g, q_g, is_ood, cfg.entropy)
            A = (A - A.mean()) / (A.std() + 1e-6)  # standardized advantage
            A_t = torch.tensor(A, dtype=torch.float32, device=device)

            # micro-batched backward: full-batch advantage, accumulate grads over
            # mini-batches so peak logits memory (B x L x vocab, large for qwen) is
            # capped. Loss is summed and divided by B == full-batch mean.
            B = input_ids.size(0)
            mbs = max(1, min(cfg.train.mini_batch_size, B))
            opt.zero_grad()
            pg_acc, kl_acc = 0.0, 0.0
            for i in range(0, B, mbs):
                sl = slice(i, i + mbs)
                logp, kl = _seq_logprob_and_kl(model, ref_model, input_ids[sl], attn[sl],
                                               s_out.sequences[sl], family, P, pad_id, off=off,
                                               eos_id=eos_id,
                                               banned={t: b[sl] for t, b in banned.items()})
                loss_mb = (-(A_t[sl] * logp) + lambda_kl * kl).sum() / B
                loss_mb.backward()
                pg_acc += float((-(A_t[sl] * logp)).sum())
                kl_acc += float(kl.sum())
            clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            loss_pg, kl_mean = pg_acc / B, kl_acc / B

            gap = (np.mean(H_s[~idm]) - np.mean(H_s[idm])) if (idm.any() and (~idm).any()) else float("nan")
            logger.info("sc step %d | pg=%.3f kl=%+.3f H_id=%.3f H_ood=%.3f gap=%+.3f q_id=%.2f",
                        step, float(loss_pg), float(kl_mean),
                        float(np.mean(H_s[idm])) if idm.any() else float("nan"),
                        float(np.mean(H_s[~idm])) if (~idm).any() else float("nan"),
                        gap, float(np.mean(q_s[idm])) if idm.any() else float("nan"))
            step += 1
        if step >= max_steps:
            break
    return step


# --------------------------------------------------------------------------- #
# Clipped importance-ratio estimators without a critic: GRPO and REINFORCE++.
# Both sample from the current policy, record the behaviour log-probs, and take
# `cfg.train.ppo_epochs` clipped-surrogate updates per batch. They differ in the
# advantage and in where the KL-to-reference penalty enters:
#   grpo          A = per-prompt z-score of the reward over G samples;
#                 KL is a separate loss term.
#   reinforce_pp  the per-token KL estimate is subtracted from the reward, the
#                 advantage is the (undiscounted) return-to-go normalised over
#                 every token in the batch; no separate KL term.
# --------------------------------------------------------------------------- #
_LOG_RATIO_CLAMP = 20.0
_MIN_STD = 1e-4     # below this spread a z-score would only amplify float noise


def group_relative_advantage(rewards: torch.Tensor, group_size: int, eps: float = 1e-6) -> torch.Tensor:
    """GRPO advantage. `rewards` is [B * G] with the G samples of each prompt
    contiguous; returns the per-prompt z-score, same shape (0 for a group with
    identical rewards)."""
    r = rewards.view(-1, group_size)
    std = r.std(dim=1, keepdim=True, unbiased=False)
    a = (r - r.mean(dim=1, keepdim=True)) / (std + eps)
    # a group whose samples all earned the same reward carries no signal
    return torch.where(std < _MIN_STD, torch.zeros_like(a), a).reshape(-1)


def kl_shaped_advantage(rewards: torch.Tensor, logp_old: torch.Tensor, logp_ref: torch.Tensor,
                        mask: torch.Tensor, kl_coef: float, eps: float = 1e-6) -> torch.Tensor:
    """REINFORCE++ advantage, [N, T]. Token t receives -kl_coef * log(pi_old/pi_ref)
    and the last real token additionally receives the sequence reward; the advantage
    is the return-to-go (gamma = 1), z-scored over all real tokens in the batch."""
    kl_tok = (logp_old - logp_ref) * mask
    # sum of the KL terms from t to the end of the sequence
    kl_to_go = kl_tok.flip(1).cumsum(1).flip(1)
    ret = (rewards.unsqueeze(1) - kl_coef * kl_to_go) * mask
    n = mask.sum().clamp_min(1)
    mean = ret.sum() / n
    std = ((((ret - mean) ** 2) * mask).sum() / n).sqrt()
    if std < _MIN_STD:
        return torch.zeros_like(ret)
    return (ret - mean) / (std + eps) * mask


def clipped_surrogate(logp: torch.Tensor, logp_old: torch.Tensor, adv: torch.Tensor,
                      mask: torch.Tensor, clip_range: float) -> torch.Tensor:
    """PPO-style clipped objective, averaged over the real tokens of each sequence.
    `adv` is [N] (one value per sequence) or [N, T]. Returns the per-sequence loss [N]."""
    if adv.dim() == 1:
        adv = adv.unsqueeze(1)
    ratio = torch.exp((logp - logp_old).clamp(-_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP))
    surr = torch.minimum(ratio * adv, ratio.clamp(1.0 - clip_range, 1.0 + clip_range) * adv)
    return -(surr * mask).sum(1) / mask.sum(1).clamp_min(1)


def reference_kl(logp: torch.Tensor, logp_ref: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """GRPO's non-negative per-token KL estimator, pi_ref/pi - log(pi_ref/pi) - 1,
    averaged over the real tokens of each sequence. Returns [N]."""
    d = (logp_ref - logp).clamp(-_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP)
    return ((torch.exp(d) - d - 1.0) * mask).sum(1) / mask.sum(1).clamp_min(1)


def _clipped_ratio_train(cfg, model, ref_model, tokenizer, family, rl_ds, device) -> int:
    from torch.nn.utils import clip_grad_norm_
    from torch.utils.data import DataLoader
    from calib.models.plain_wrapper import peft_prompt_offset

    algo = cfg.train.rl_algo
    G = cfg.train.group_size if algo == "grpo" else 1
    if algo == "grpo" and G < 2:
        raise ValueError("grpo needs train.group_size >= 2 (the advantage is relative to the group)")
    clip_range = cfg.train.clip_range
    kl_coef = cfg.train.init_kl_coef
    n_updates = max(1, cfg.train.ppo_epochs)

    model.to(device)
    ref_model.to(device)
    off = peft_prompt_offset(getattr(model, "pretrained_model", model), family)
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    bs = min(cfg.train.batch_size, len(rl_ds))
    loader = DataLoader(_MapWrapper(rl_ds), batch_size=bs, shuffle=True,
                        collate_fn=PadCollator(tokenizer))

    opt, backbone_params = _build_optimizer(cfg, model)
    for p in backbone_params:  # phase 1: head-only warm-up
        p.requires_grad_(False)
    backbone_frozen = True

    s_kw = dict(do_sample=True, top_k=0, top_p=1.0, num_beams=1, min_new_tokens=1,
                max_new_tokens=cfg.max_target_len, pad_token_id=pad_id,
                output_scores=True, return_dict_in_generate=True)
    max_steps = cfg.smoke_rl_steps if cfg.smoke else 10 ** 9
    step = 0
    # Importance ratios need the scoring forward to reproduce the sampling policy:
    # no dropout, and (decoder-only) tau pooled over the prompt only, as in generate.
    model.eval()

    def score(sl, seqs, input_ids, attn, P, banned, with_ref):
        return _score_sampled(model, ref_model if with_ref else None, input_ids[sl], attn[sl],
                              seqs[sl], family, P, pad_id, eos_id,
                              {t: b[sl] for t, b in banned.items()}, off=off)

    for epoch in range(1 if cfg.smoke else cfg.train.rl_epochs):
        for batch in loader:
            if step >= max_steps:
                break
            if backbone_frozen and step >= cfg.train.warmup_head_steps:
                for p in backbone_params:
                    p.requires_grad_(True)
                backbone_frozen = False

            # G samples per prompt, kept contiguous: rows [i*G, (i+1)*G) share prompt i
            input_ids = batch["input_ids"].to(device).repeat_interleave(G, dim=0)
            attn = batch["attention_mask"].to(device).repeat_interleave(G, dim=0)
            is_ood = [o for o in batch["is_ood"] for _ in range(G)]
            tgt = [r.strip().lower() for r in batch["reference"] for _ in range(G)]
            idm = np.array([not o for o in is_ood])
            P = input_ids.size(1)
            N = input_ids.size(0)
            mbs = max(1, min(cfg.train.mini_batch_size, N))

            with torch.no_grad():
                s_out = model.generate(input_ids=input_ids, attention_mask=attn, **s_kw)
            scores = [s.to(device) for s in s_out.scores]
            T = len(scores)
            gen = s_out.sequences[:, 1:1 + T] if family == "encoder_decoder" else s_out.sequences[:, P:P + T]
            H = batch_logit_scores(scores, _eos_mask(gen, eos_id, T, device))["entropy"]
            preds = [p.strip().lower() for p in tokenizer.batch_decode(gen, skip_special_tokens=True)]
            q = np.array([1.0 if (not o and preds[i] == tgt[i]) else 0.0 for i, o in enumerate(is_ood)])
            R = torch.tensor(_raw_entropy_reward(H, q, is_ood, cfg.entropy),
                             dtype=torch.float32, device=device)
            banned = banned_tokens(scores)
            del scores

            # behaviour-policy and reference log-probs of the sampled tokens
            old_parts, ref_parts, mask_parts = [], [], []
            with torch.no_grad():
                for i in range(0, N, mbs):
                    sl = slice(i, i + mbs)
                    tok, rtok, m = score(sl, s_out.sequences, input_ids, attn, P, banned, with_ref=True)
                    old_parts.append(tok); ref_parts.append(rtok); mask_parts.append(m)
            logp_old = torch.cat(old_parts)
            logp_ref = torch.cat(ref_parts)
            mask = torch.cat(mask_parts)

            if algo == "grpo":
                adv = group_relative_advantage(R, G)                               # [N]
            else:
                adv = kl_shaped_advantage(R, logp_old, logp_ref, mask, kl_coef)    # [N, T]

            pg_acc = kl_acc = 0.0
            for _ in range(n_updates):
                opt.zero_grad()
                pg_acc = kl_acc = 0.0
                # micro-batched backward: gradients accumulate over mini-batches so
                # peak logits memory stays bounded; the loss is the mean over N.
                for i in range(0, N, mbs):
                    sl = slice(i, i + mbs)
                    # the reference is frozen: reuse its cached log-probs
                    tok, _, m = score(sl, s_out.sequences, input_ids, attn, P, banned, with_ref=False)
                    rtok = logp_ref[sl]
                    pg = clipped_surrogate(tok, logp_old[sl], adv[sl], m, clip_range)
                    if algo == "grpo":
                        kl = reference_kl(tok, rtok, m)
                        loss_mb = pg + kl_coef * kl
                    else:  # the KL already shaped the advantage; report it only
                        kl = (((tok - rtok) * m).sum(1) / m.sum(1).clamp_min(1)).detach()
                        loss_mb = pg
                    (loss_mb.sum() / N).backward()
                    pg_acc += float(pg.sum())
                    kl_acc += float(kl.sum())
                clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()

            H_id = float(np.mean(H[idm])) if idm.any() else float("nan")
            H_ood = float(np.mean(H[~idm])) if (~idm).any() else float("nan")
            logger.info("%s step %d | pg=%.3f kl=%+.4f R=%.3f H_id=%.3f H_ood=%.3f gap=%+.3f q_id=%.2f",
                        algo, step, pg_acc / N, kl_acc / N, float(R.mean()), H_id, H_ood,
                        H_ood - H_id, float(np.mean(q[idm])) if idm.any() else float("nan"))
            step += 1
        if step >= max_steps:
            break
    return step
