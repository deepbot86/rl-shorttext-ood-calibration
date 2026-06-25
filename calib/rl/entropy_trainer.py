"""calib.rl.entropy_trainer — entropy-aware PPO post-training.

Refactor of the working rl_finetune_intent.py PPO loop into the shared package,
generalized to encoder-decoder AND decoder-only via the family-aware wrappers.
Reuses TRL's PPOTrainer + the temperature/value-head wrapper. Two-phase warm-up
(head-only then joint) is exposed via cfg.train.warmup_head_steps.

tau fidelity: for encoder-decoder, tau = f(x) cleanly (pooled from the encoder
query). For decoder-only, TRL's internal scoring forward sees prompt+response, so
tau pools the full sequence (documented approximation); at generation time tau is
still f(prompt).
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
from datasets import concatenate_datasets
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
    n_id = min(cfg.id_sample_size, len(bundle.id_train))
    id_ds = bundle.id_train.select(range(n_id))
    ood_pool = bundle.ood_train
    n_ood = min(n_id, len(ood_pool)) if ood_pool is not None else 0
    ood_ds = ood_pool.select(range(n_ood)) if n_ood else None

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

    # Large models (>1B) don't fit full-FT RL in fp32 (Adam states) on a 24GB A10G;
    # bf16 halves param/grad/optimizer memory (losses upcast to fp32 internally).
    n_params = sum(p.numel() for p in model.pretrained_model.parameters())
    if n_params > 7e8 and not _soft_prompt:
        model = model.to(torch.bfloat16)
        ref_model = ref_model.to(torch.bfloat16)
        logger.info("large model (%.2fB params): using bf16 for RL", n_params / 1e9)

    if bundle is None:
        bundle = load_bundle(cfg.dataset, cfg.cache_dir, seed=cfg.seed,
                             smoke=cfg.smoke, smoke_size=cfg.smoke_size)
    rl_ds = _build_rl_dataset(cfg, bundle, tokenizer, family)
    n_id = sum(1 for r in rl_ds["is_ood"] if not r)
    logger.info("Entropy-RL %s (%s): %d examples (ID=%d, OOD=%d)",
                cfg.model_alias, family, len(rl_ds), n_id, len(rl_ds) - n_id)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if cfg.train.rl_algo in ("self_critical", "reinforce"):
        step = _self_critical_train(cfg, model, ref_model, tokenizer, family, rl_ds, device)
    else:
        step = _ppo_train(cfg, model, ref_model, tokenizer, family, rl_ds)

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
                   "ft_regime": cfg.ft_regime, "soft_prompt": _soft_prompt,
                   "trainable_params": peft_stats[0],
                   "total_params": peft_stats[1], "trainable_pct": peft_stats[2]}, f, indent=2)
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
# Self-critical (REINFORCE with greedy baseline) — the stable default.
# Advantage = R(sample) - R(greedy); a self-consistent KL-to-reference penalty is
# computed from the SAME forward pass (no TRL accounting -> no negative-KL artifact).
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


def _seq_logprob_and_kl(model, ref_model, query_ids, query_attn, full_seqs,
                        family, P, pad_id, off=0):
    """Mean-token logprob of the sampled response under the policy (with grad) and
    a single-sample KL(policy||ref) estimate over those tokens (consistent forward)."""
    if family == "encoder_decoder":
        resp = full_seqs
        dec_in = resp[:, :-1]
        targets = resp[:, 1:].contiguous()
        logits = model(input_ids=query_ids, attention_mask=query_attn, decoder_input_ids=dec_in)[0]
        with torch.no_grad():
            rlogits = ref_model(input_ids=query_ids, attention_mask=query_attn, decoder_input_ids=dec_in)[0]
    else:
        full = full_seqs
        amask = (full != pad_id).long()
        targets = full[:, P:].contiguous()
        # `off` accounts for prompt-tuning virtual tokens prepended to causal logits.
        logits = model(input_ids=full, attention_mask=amask)[0][:, off + P - 1: off + full.size(1) - 1, :]
        with torch.no_grad():
            rlogits = ref_model(input_ids=full, attention_mask=amask)[0][:, off + P - 1: off + full.size(1) - 1, :]
    tok, mask = _token_logp(logits, targets, pad_id)
    with torch.no_grad():
        rtok, _ = _token_logp(rlogits, targets, pad_id)
    denom = mask.sum(1).clamp_min(1)
    logp = (tok * mask).sum(1) / denom
    kl = ((tok - rtok) * mask).sum(1) / denom
    return logp, kl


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

    head_params = list(model.temperature_head.parameters())
    backbone_params = [p for n, p in model.named_parameters()
                       if "temperature_head" not in n and "v_head" not in n and p.requires_grad]
    opt = torch.optim.Adam([
        {"params": head_params, "lr": cfg.train.lr},
        {"params": backbone_params, "lr": cfg.train.lr * cfg.train.backbone_lr_scale},
    ])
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
    model.train()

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
                                               s_out.sequences[sl], family, P, pad_id, off=off)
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
