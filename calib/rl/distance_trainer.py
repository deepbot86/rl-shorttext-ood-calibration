"""calib.rl.distance_trainer — Distance-Aware RL Calibration (DARL), Algorithm 1.

Implements the paper's loop on top of the stable self-critical core:

  init G_A = GMM(ID embeddings), G_T = G_A
  for epoch:
    for minibatch x:
      (y, tau) ~ policy ; (y_greedy) ~ greedy           # self-critical pair
      d_min = min(d_{G_A}, d_{G_T})(embed(x,y))
      R = q(y) - lambda_d[d_min - tau_d]_+ - lambda_e[H(y) - tau_e]_+      (ID)
      R = lambda_repel * min(d_min / tau_d, margin) - lambda_e[...]_+       (OOD)
      advantage = R(sample) - R(greedy); REINFORCE update + KL-to-ref penalty
      EMA-refresh G_T on accepted ID roll-outs
    every K_sync epochs: resync G_T on accepted roll-outs
  save policy + dual GMM (eval scores inputs by d_min under the anchor)

The distance term needs no gradient (REINFORCE treats reward as a scalar), so all
embedding / d_min computation is no-grad; gradients flow only through logp(sample).
`combined` adds the entropy-RL OOD signal on top of the distance reward.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Optional

import numpy as np
import torch

from calib.baselines.detectors import batch_logit_scores
from calib.config import ExperimentConfig
from calib.data import TaskBundle, load_bundle
from calib.models import detect_family, extract_embeddings, load_temp_value_model
from calib.models.embeddings import select_space
from calib.models.plain_wrapper import mask_position_ids
from calib.models.temp_head import masked_mean
from calib.rl.entropy_trainer import (
    PadCollator, _MapWrapper, _build_rl_dataset, _eos_mask, _score_sampled, _seq_logprob_and_kl,
    banned_tokens, clipped_surrogate, group_relative_advantage, reference_kl,
)
from calib.rl.gmm import DualGMM

logger = logging.getLogger(__name__)


@torch.no_grad()
def _embed_from_ids(base, query_ids, query_attn, full_seqs, family, pad_id, P, eos_id=None,
                    space="concat"):
    """Pooled [z_enc; z_dec] from token ids already in hand (no re-tokenization).
    Runs in eval mode so dropout doesn't inflate distances vs the eval-mode anchor fit.
    The response is pooled through its first EOS, like the anchor embeddings."""
    was_training = base.training
    base.eval()
    try:
        if family == "encoder_decoder":
            enc = base.get_encoder()(input_ids=query_ids, attention_mask=query_attn, return_dict=True)
            z_enc = masked_mean(enc.last_hidden_state, query_attn)
            dmask = (full_seqs != pad_id).long()
            out = base(input_ids=query_ids, attention_mask=query_attn,
                       decoder_input_ids=full_seqs, output_hidden_states=True,
                       return_dict=True, use_cache=False)
            z_dec = masked_mean(out.decoder_hidden_states[-1], dmask)
        else:
            # left-padded prompt, then the response up to and including its first EOS.
            # (`!= pad_id` would drop that EOS for tokenizers whose pad is the EOS.)
            gen = full_seqs[:, P:]
            gmask = _eos_mask(gen, eos_id, gen.size(1), gen.device).long()
            amask = torch.cat([query_attn.long(), gmask], dim=1)
            out = base(input_ids=full_seqs, attention_mask=amask,
                       output_hidden_states=True, return_dict=True, use_cache=False,
                       **mask_position_ids(base, amask))
            hidden = out.hidden_states[-1]
            T = full_seqs.size(1)
            ar = torch.arange(T, device=full_seqs.device).unsqueeze(0)
            z_enc = masked_mean(hidden, (ar < P).long() * amask)
            z_dec = masked_mean(hidden, (ar >= P).long() * amask)
        z = select_space(z_enc, z_dec, space)
        return z.float().cpu().numpy().astype(np.float64)
    finally:
        if was_training:
            base.train()


def _anchor_split(n_available: int, anchor_fit_size: int, held_out_size: int = 500):
    """(#examples the anchor mixture is fit on, #held out for the tau_d quantile).
    The held-out examples come on top of the fit set when the split is large enough,
    otherwise a fifth of what is available is set aside."""
    n_fit = min(anchor_fit_size, n_available)
    n_held = min(held_out_size, n_available - n_fit)
    if n_held < 100 and n_available > 1:        # too few left over for a quantile
        n_held = max(1, n_available // 5)
        n_fit = n_available - n_held
    return n_fit, n_held


def _accept_id_rollouts(rewards, is_id, running_mean, rate: float = 0.01):
    """(mask of accepted roll-outs, updated running mean of ID rewards)."""
    if is_id.any():
        r_id = float(rewards[is_id].mean())
        running_mean = r_id if running_mean is None else (1 - rate) * running_mean + rate * r_id
    if running_mean is None:
        return np.zeros_like(is_id), None
    return is_id & (rewards > running_mean), running_mean


def _distance_reward(d_min, H, q, is_ood, cfg, combined, tau_d):
    """ID/OOD-aware contrastive distance reward (distances normalized by tau_d):
      ID : pull toward manifold  -> - lambda_d * relu(dn - 1)   (+ quality q)
      OOD: push away to a margin  -> + lambda_repel * min(dn, margin)
    plus an entropy hinge.
    """
    dist = cfg.distance
    ood = np.asarray([bool(o) for o in is_ood]).astype(np.float64)
    idm = 1.0 - ood
    dn = np.asarray(d_min, dtype=np.float64) / max(tau_d, 1e-6)
    R = (dist_q := cfg.entropy.lambda_q) * q * idm
    R = R - dist.lambda_d * idm * np.maximum(0.0, dn - 1.0)
    R = R + dist.lambda_repel * ood * np.minimum(dn, dist.margin)
    R = R - dist.lambda_e * np.maximum(0.0, H - dist.tau_e)
    if combined:  # add entropy-RL OOD signal (reward OOD uncertainty)
        R = R + ood * cfg.entropy.lambda_e * (H - cfg.entropy.h0)
    return R


def _grpo_step(cfg, model, ref_model, batch, *, gmm, tau_d, combined, family, tokenizer, opt,
               device, G, base, s_kw):
    """One GRPO update: G sampled roll-outs per prompt (contiguous rows), each scored by the
    distance reward; the advantage is the z-score within the prompt's group; clipped-ratio
    objective plus the reference KL, `train.ppo_epochs` passes over the batch.
    Returns (d_min, H, q, z, R, id_mask, mean KL) of the sampled roll-outs."""
    from torch.nn.utils import clip_grad_norm_
    pad_id, eos_id = tokenizer.pad_token_id, tokenizer.eos_token_id
    input_ids = batch["input_ids"].to(device).repeat_interleave(G, dim=0)
    attn = batch["attention_mask"].to(device).repeat_interleave(G, dim=0)
    is_ood = [o for o in batch["is_ood"] for _ in range(G)]
    tgt = [r.strip().lower() for r in batch["reference"] for _ in range(G)]
    idm = np.array([not o for o in is_ood])
    P, N = input_ids.size(1), input_ids.size(0)
    mbs = max(1, min(cfg.train.mini_batch_size, N))

    with torch.no_grad():
        s_out = model.generate(input_ids=input_ids, attention_mask=attn, **s_kw)
    scores = [x.to(device) for x in s_out.scores]
    T = len(scores)
    gen = s_out.sequences[:, 1:1 + T] if family == "encoder_decoder" else s_out.sequences[:, P:P + T]
    H = batch_logit_scores(scores, _eos_mask(gen, eos_id, T, device))["entropy"]
    preds = [p.strip().lower() for p in tokenizer.batch_decode(gen, skip_special_tokens=True)]
    q = np.array([1.0 if (not o and preds[i] == tgt[i]) else 0.0 for i, o in enumerate(is_ood)])
    banned = banned_tokens(scores)
    del scores

    z = _embed_from_ids(base, input_ids, attn, s_out.sequences, family, pad_id, P, eos_id,
                        cfg.distance.embed_space)
    d = gmm.d_min(z)
    R = _distance_reward(d, H, q, is_ood, cfg, combined, tau_d)
    adv = group_relative_advantage(torch.tensor(R, dtype=torch.float32, device=device), G)

    def score(sl, with_ref):
        return _score_sampled(model, ref_model if with_ref else None, input_ids[sl], attn[sl],
                              s_out.sequences[sl], family, P, pad_id, eos_id,
                              {t: b[sl] for t, b in banned.items()})

    old, ref, msk = [], [], []
    with torch.no_grad():
        for i in range(0, N, mbs):
            tok, rtok, m = score(slice(i, i + mbs), with_ref=True)
            old.append(tok); ref.append(rtok); msk.append(m)
    logp_old, logp_ref = torch.cat(old), torch.cat(ref)

    kl_acc = 0.0
    for _ in range(max(1, cfg.train.ppo_epochs)):
        opt.zero_grad()
        kl_acc = 0.0
        for i in range(0, N, mbs):
            sl = slice(i, i + mbs)
            tok, _, m = score(sl, with_ref=False)
            pg = clipped_surrogate(tok, logp_old[sl], adv[sl], m, cfg.train.clip_range)
            kl = reference_kl(tok, logp_ref[sl], m)
            ((pg + cfg.train.init_kl_coef * kl).sum() / N).backward()
            kl_acc += float(kl.sum())
        clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
    return d, H, q, z, R, idm, kl_acc / N


def run_distance_rl(
    cfg: ExperimentConfig,
    sft_path: str,
    bundle: Optional[TaskBundle] = None,
    out_dir: Optional[str] = None,
    combined: bool = False,
    anchor_fit_size: int = 2000,
) -> str:
    from torch.nn.utils import clip_grad_norm_
    from torch.utils.data import DataLoader

    family = cfg.model_family if cfg.model_family != "auto" else detect_family(sft_path)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(sft_path, cache_dir=cfg.cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if family == "decoder_only":
        tokenizer.padding_side = "left"

    model, family = load_temp_value_model(sft_path, family=family,
                                          tau_min=cfg.entropy.tau_min, tau_max=cfg.entropy.tau_max)
    ref_model, _ = load_temp_value_model(sft_path, family=family,
                                         tau_min=cfg.entropy.tau_min, tau_max=cfg.entropy.tau_max)
    ref_model.temperature_head.load_state_dict(model.temperature_head.state_dict())
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_model.eval()

    from calib.models.peft import apply_peft, merge_peft, trainable_param_stats
    if cfg.ft_regime != "full":
        model.pretrained_model = apply_peft(model.pretrained_model, cfg, family)
    peft_stats = trainable_param_stats(model)

    # Train in fp32 at every size. A model cast to bf16 has no fp32 master weights, and
    # updates of ~lr*grad (1e-6..1e-5) round away against bf16 weights: >0.7B models
    # trained this way did not change at all (KL stayed 0). A 1.5B model in fp32 with Adam
    # needs ~30 GB, well within one H200/B200.

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    ref_model.to(device)
    base = model.pretrained_model
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    if bundle is None:
        bundle = load_bundle(cfg.dataset, cfg.cache_dir, seed=cfg.seed,
                             smoke=cfg.smoke, smoke_size=cfg.smoke_size,
                             holdout_val=cfg.holdout_val, val_size=cfg.val_size)

    # --- anchor GMM on ID-train embeddings (frozen) ---
    # The distance threshold tau_d is a quantile over ID examples the mixture was NOT
    # fit on: with about as many fit points as embedding dimensions, in-sample
    # distances are far smaller than those of any fresh ID input.
    id_all = bundle.id_train.shuffle(seed=cfg.seed)
    n_fit, n_held = _anchor_split(len(id_all), anchor_fit_size)
    id_tr = id_all.select(range(n_fit + n_held))
    ze, zd = extract_embeddings(model, tokenizer, id_tr["text"], targets=id_tr["target"],
                                prefix=cfg.task_token, max_input_len=cfg.max_input_len,
                                max_target_len=cfg.max_target_len)
    Z_id = select_space(ze, zd, cfg.distance.embed_space)
    gmm = DualGMM(n_components=cfg.distance.n_components, reg_covar=cfg.distance.reg_covar,
                  ema_alpha=cfg.distance.ema_alpha, dual=cfg.distance.dual_gmm,
                  use_ema=cfg.distance.use_ema, seed=cfg.seed, clamp=cfg.distance.clamp_dmin)
    gmm.init_anchor(Z_id[:n_fit], tau_quantile=cfg.distance.tau_quantile, Z_held_out=Z_id[n_fit:])
    if cfg.distance.tau_d <= 0:
        cfg.distance.tau_d = gmm.tau_d  # use the data-driven ID quantile
    tau_d = cfg.distance.tau_d

    rl_ds = _build_rl_dataset(cfg, bundle, tokenizer, family)
    bs = min(cfg.train.batch_size, len(rl_ds))
    loader = DataLoader(_MapWrapper(rl_ds), batch_size=bs, shuffle=True,
                        collate_fn=PadCollator(tokenizer))

    from calib.models.peft import rl_param_groups
    groups, backbone_params = rl_param_groups(cfg, model)
    opt = torch.optim.Adam(groups)
    for p in backbone_params:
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
    algo = cfg.train.rl_algo
    G = cfg.train.group_size if algo == "grpo" else 1
    if algo == "grpo" and G < 2:
        raise ValueError("grpo needs train.group_size >= 2 (the advantage is relative to the group)")
    step = 0
    ema_R = None
    accepted_buf: list = []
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

            if algo == "grpo":
                d_s, H_s, q_s, z_s, R_s, idm, kl_mean = _grpo_step(
                    cfg, model, ref_model, batch, gmm=gmm, tau_d=tau_d, combined=combined,
                    family=family, tokenizer=tokenizer, opt=opt, device=device, G=G, base=base,
                    s_kw=s_kw)
            else:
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

                z_s = _embed_from_ids(base, input_ids, attn, s_out.sequences, family, pad_id, P, eos_id,
                                      cfg.distance.embed_space)
                z_g = _embed_from_ids(base, input_ids, attn, g_out.sequences, family, pad_id, P, eos_id,
                                      cfg.distance.embed_space)
                d_s = gmm.d_min(z_s)
                d_g = gmm.d_min(z_g)

                R_s = _distance_reward(d_s, H_s, q_s, is_ood, cfg, combined, tau_d)
                R_g = _distance_reward(d_g, H_g, q_g, is_ood, cfg, combined, tau_d)
                A = R_s - R_g
                A = (A - A.mean()) / (A.std() + 1e-6)
                A_t = torch.tensor(A, dtype=torch.float32, device=device)

                B = input_ids.size(0)
                mbs = max(1, min(cfg.train.mini_batch_size, B))
                opt.zero_grad()
                kl_acc = 0.0
                for i in range(0, B, mbs):
                    sl = slice(i, i + mbs)
                    logp, kl = _seq_logprob_and_kl(model, ref_model, input_ids[sl], attn[sl],
                                                   s_out.sequences[sl], family, P, pad_id,
                                                   eos_id=eos_id,
                                                   banned={t: b[sl] for t, b in banned.items()})
                    loss_mb = (-(A_t[sl] * logp) + lambda_kl * kl).sum() / B
                    loss_mb.backward()
                    kl_acc += float(kl.sum())
                clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                kl_mean = kl_acc / B

            # accepted ID roll-outs -> EMA refresh + resync buffer. An ID roll-out is
            # accepted when its reward beats the running mean of ID rewards (started
            # from the first batch). OOD rewards live on another scale and stay out.
            acc, ema_R = _accept_id_rollouts(R_s, idm, ema_R)
            if acc.any():
                gmm.ema_update(z_s[acc])
                accepted_buf.append(z_s[acc])

            d_gap = (np.mean(d_s[~idm]) - np.mean(d_s[idm])) if (idm.any() and (~idm).any()) else float("nan")
            logger.info("darl step %d | d_id=%.1f d_ood=%.1f d_gap=%+.1f H_id=%.3f q_id=%.2f kl=%+.3f",
                        step, float(np.mean(d_s[idm])) if idm.any() else float("nan"),
                        float(np.mean(d_s[~idm])) if (~idm).any() else float("nan"),
                        d_gap, float(np.mean(H_s[idm])) if idm.any() else float("nan"),
                        float(np.mean(q_s[idm])) if idm.any() else float("nan"), float(kl_mean))
            step += 1
        # K_sync hard resync on accepted roll-outs
        if accepted_buf and ((epoch + 1) % max(1, cfg.distance.k_sync) == 0):
            gmm.resync(np.concatenate(accepted_buf, axis=0))
            accepted_buf = []
        if step >= max_steps:
            break

    out_dir = out_dir or os.path.join(cfg.output_root, cfg.exp_id, "model")
    os.makedirs(out_dir, exist_ok=True)
    if cfg.ft_regime != "full":
        model.pretrained_model = merge_peft(model.pretrained_model)
    model.save_pretrained(out_dir, max_shard_size="40GB")  # single-file: TRL can't reload sharded local ckpts
    tokenizer.save_pretrained(out_dir)
    gmm.save(os.path.join(out_dir, "dual_gmm.pkl"))
    with open(os.path.join(out_dir, "rl_meta.json"), "w") as f:
        json.dump({"method": "combined" if combined else "distance_rl", "family": family,
                   "sft_path": sft_path, "steps": step, "seed": cfg.seed,
                   "ft_regime": cfg.ft_regime, "trainable_params": peft_stats[0],
                   "total_params": peft_stats[1], "trainable_pct": peft_stats[2],
                   "tau_d": cfg.distance.tau_d, "n_components": cfg.distance.n_components,
                   "rl_algo": algo, "group_size": G}, f, indent=2)
    logger.info("Saved DARL model + dual GMM -> %s", out_dir)
    return out_dir
