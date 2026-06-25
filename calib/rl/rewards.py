"""calib.rl.rewards — entropy-aware reward shaping (entropy-rl-calibration skill).

Paper-faithful defaults (Eq. R_id / R_ood):
    R_id  = lambda_q * Q(x,y) - lambda_c * H_tau(x)        (ID: confident)
    R_ood = lambda_e * (H_tau(x) - H_0)                     (OOD: uncertain)
The contrastive / z-score / EMA shaping that the original rl_finetune_intent.py
used is preserved behind EntropyReward flags (off by default), as ablations.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch


def calculate_sequence_entropy(tokenwise_logits: List[torch.Tensor]) -> float:
    """Mean token entropy across a sequence (log(p+1e-9) for numerical safety —
    matches the original scripts)."""
    if not tokenwise_logits:
        return 0.0
    ent_sum = 0.0
    for logit in tokenwise_logits:
        probs = torch.softmax(logit, dim=-1)
        ent_sum += -(probs * torch.log(probs + 1e-9)).sum().item()
    return ent_sum / len(tokenwise_logits)


@torch.no_grad()
def average_logprob_of_reference(
    base, tokenizer, input_ids, attention_mask, ref_texts, family,
    max_target_len: int = 32, device=None,
):
    """Per-sample mean log-prob of the reference under the BASE model (no tau) —
    a robust ID quality anchor Q. Returns a tensor [N]."""
    if device is None:
        device = input_ids.device
    pad_id = tokenizer.pad_token_id

    if family == "encoder_decoder":
        lab = tokenizer(list(ref_texts), max_length=max_target_len, truncation=True,
                        padding=True, return_tensors="pt")["input_ids"].to(device)
        dec_in = base.prepare_decoder_input_ids_from_labels(labels=lab)
        out = base(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device),
                   decoder_input_ids=dec_in, use_cache=False, return_dict=True)
        logp = torch.log_softmax(out.logits, dim=-1)
        tgt = lab[:, 1:].contiguous()
        logp = logp[:, :-1, :]
        mask = (tgt != pad_id)
        lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        return (lp * mask).sum(1) / mask.sum(1).clamp_min(1)

    # decoder-only: teacher-force prompt+ref per example
    out_lp = []
    for i, ref in enumerate(ref_texts):
        am = attention_mask[i].bool()
        p_ids = input_ids[i][am].tolist()  # unpadded prompt
        r_ids = tokenizer(" " + ref, truncation=True, max_length=max_target_len,
                          add_special_tokens=False)["input_ids"]
        if len(r_ids) == 0:
            out_lp.append(torch.tensor(0.0, device=device))
            continue
        full = torch.tensor([p_ids + r_ids], device=device)
        logits = base(input_ids=full, use_cache=False, return_dict=True).logits[0]
        logp = torch.log_softmax(logits, dim=-1)
        lp = 0.0
        for j, rt in enumerate(r_ids):
            pos = len(p_ids) + j - 1
            lp += logp[pos, rt]
        out_lp.append(lp / len(r_ids))
    return torch.stack(out_lp).to(device)


def compute_entropy_rewards(
    H: np.ndarray,
    is_ood: List[bool],
    Q: Optional[np.ndarray],
    ent_cfg,
) -> List[float]:
    """Map per-example entropy H (+ ID quality Q) to PPO rewards."""
    H = np.asarray(H, dtype=np.float64)
    n = len(H)
    ood = np.asarray([bool(o) for o in is_ood])
    idm = ~ood
    Q = np.zeros(n) if Q is None else np.asarray(Q, dtype=np.float64)

    R = np.zeros(n, dtype=np.float64)
    # paper-faithful base reward
    R[idm] = ent_cfg.lambda_q * Q[idm] - ent_cfg.lambda_c * H[idm]
    R[ood] = ent_cfg.lambda_e * (H[ood] - ent_cfg.h0)

    # optional contrastive gap shaping (ablation)
    if ent_cfg.use_contrastive and idm.any() and ood.any():
        mean_id, mean_ood = H[idm].mean(), H[ood].mean()
        R[ood] += ent_cfg.beta * (H[ood] - (mean_id + ent_cfg.margin))
        R[idm] += ent_cfg.beta * ((mean_ood - ent_cfg.margin) - H[idm])

    # optional group-wise z-score normalization (ablation)
    if ent_cfg.normalize_rewards:
        for m in (idm, ood):
            if m.sum() > 1:
                s = R[m].std()
                R[m] = (R[m] - R[m].mean()) / (s if s > 1e-6 else 1.0)
        R = np.clip(R, -2.0, 2.0)

    R = np.nan_to_num(R, nan=0.0, posinf=2.0, neginf=-2.0)
    return [float(x) for x in R]
