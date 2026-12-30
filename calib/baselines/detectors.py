"""calib.baselines.detectors — baseline OOD scores and calibrators.

Scoring conventions (consistent with calib.metrics): every OOD score is oriented
so HIGHER = more OOD.

Output-distribution baselines (MSP, energy, entropy) are all functions of the
per-step token logits collected during a single generation pass, so the eval
harness computes them together via `batch_logit_scores`. Mahalanobis uses the
pooled embeddings from calib.models.extract_embeddings. MC-Dropout and temperature
scaling need the model directly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch

from calib.models.plain_wrapper import mask_position_ids

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Output-distribution scores from generation logits
# --------------------------------------------------------------------------- #
# temperatures tried by fit_temperature; batch_logit_scores can report the entropy at each,
# so the entropy at the fitted global temperature needs no second decoding pass
TS_GRID = np.geomspace(0.25, 8.0, 40)


def batch_logit_scores(
    scores_list: List[torch.Tensor],
    gen_mask: Optional[torch.Tensor] = None,
    temperatures: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Aggregate per-step logits into per-example OOD/confidence scores.

    scores_list: list length T, each tensor [B, V] (HF generate `scores`).
    gen_mask:    [B, T] 1 for real generated steps, 0 for padding (optional).

    Returns per-example numpy arrays (length B):
      entropy   : mean token entropy            (higher => more OOD)
      msp_conf  : geometric-mean max-softmax prob (sequence confidence in (0,1])
      msp_ood   : 1 - msp_conf                   (higher => more OOD)
      energy    : mean token energy -logsumexp(logits) (higher => more OOD)
      entropy_grid : [B, len(temperatures)] mean token entropy of logits / T, if given
    """
    if len(scores_list) == 0:
        return {k: np.zeros(0) for k in ("entropy", "msp_conf", "msp_ood", "energy")}
    T = len(scores_list)
    B = scores_list[0].size(0)
    device = scores_list[0].device
    if gen_mask is None:
        gen_mask = torch.ones(B, T, device=device)
    gen_mask = gen_mask.to(device).float()

    ent = torch.zeros(B, T, device=device)
    logmax = torch.zeros(B, T, device=device)   # log of max softmax prob
    energy = torch.zeros(B, T, device=device)
    temps = None if temperatures is None else torch.tensor(np.asarray(temperatures, dtype=np.float32),
                                                             device=device)
    ent_g = None if temps is None else torch.zeros(B, T, len(temps), device=device)
    for t, logit in enumerate(scores_list):
        logit = logit.float()
        logp = torch.log_softmax(logit, dim=-1)
        p = logp.exp()
        # stable entropy: 0*log0 := 0 (log_softmax gives -inf on zero-prob entries,
        # and 0 * -inf = NaN otherwise). This is the source of the peaked-dist NaN.
        plogp = torch.where(p > 0, p * logp, torch.zeros_like(p))
        ent[:, t] = -plogp.sum(-1)
        logmax[:, t] = logp.max(-1).values
        energy[:, t] = -torch.logsumexp(logit, dim=-1)
        if temps is not None:
            for g, tg in enumerate(temps):
                lp = torch.log_softmax(logit / tg, dim=-1)
                ent_g[:, t, g] = -torch.where(lp > -float("inf"), lp.exp() * lp,
                                              torch.zeros_like(lp)).sum(-1)

    denom = gen_mask.sum(1).clamp_min(1)
    entropy = (ent * gen_mask).sum(1) / denom
    geo_logconf = (logmax * gen_mask).sum(1) / denom   # mean log max-prob
    msp_conf = geo_logconf.exp()                        # geometric mean prob
    energy_mean = (energy * gen_mask).sum(1) / denom

    out = {
        "entropy": entropy.detach().cpu().numpy(),
        "msp_conf": msp_conf.detach().cpu().numpy(),
        "msp_ood": (1.0 - msp_conf).detach().cpu().numpy(),
        "energy": energy_mean.detach().cpu().numpy(),
    }
    if ent_g is not None:
        out["entropy_grid"] = ((ent_g * gen_mask.unsqueeze(-1)).sum(1) / denom.unsqueeze(-1)).cpu().numpy()
    return out


# --------------------------------------------------------------------------- #
# Temperature scaling (Guo et al.) — a calibration baseline
# --------------------------------------------------------------------------- #
def fit_temperature(
    logits: np.ndarray, labels: np.ndarray, grid: Optional[np.ndarray] = None
) -> float:
    """Fit a single scalar temperature T minimizing NLL on (logits, labels).

    logits: [N, V] (e.g. first-token logits on an ID calibration split).
    labels: [N] gold token ids. Returns T (>0). Grid search keeps it dependency-free
    and robust for the small calibration sets we have.
    """
    if len(logits) == 0:
        return 1.0
    if grid is None:
        grid = TS_GRID
    L = torch.tensor(logits, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    best_T, best_nll = 1.0, float("inf")
    for T in grid:
        logp = torch.log_softmax(L / float(T), dim=-1)
        nll = -logp[torch.arange(len(y)), y].mean().item()
        if nll < best_nll:
            best_nll, best_T = nll, float(T)
    return best_T


# --------------------------------------------------------------------------- #
# MC-Dropout (Gal & Ghahramani) — predictive uncertainty baseline
# --------------------------------------------------------------------------- #
@torch.no_grad()
def mc_dropout_predictive_entropy(
    model, input_ids, attention_mask, decoder_start_id=None, n_passes: int = 10
) -> np.ndarray:
    """Predictive entropy of the first label token's distribution under MC-Dropout.

    Runs `n_passes` stochastic forward passes with dropout active, averages the
    softmax over the first label token, and returns its entropy per example
    (higher => more OOD). One step is cheap and a standard proxy.
    """
    base = getattr(model, "pretrained_model", model)
    was_training = base.training
    # train mode, not just the nn.Dropout modules: BART and OPT apply dropout through
    # nn.functional.dropout(training=self.training). These models have no batch norm.
    base.train()

    enc_dec = bool(getattr(base.config, "is_encoder_decoder", False))
    B = input_ids.size(0)
    try:
        if enc_dec:
            if decoder_start_id is None:
                decoder_start_id = base.config.decoder_start_token_id
            dec_in = torch.full((B, 1), decoder_start_id, device=input_ids.device)
            # BART always emits a forced BOS first; condition on it so the step that
            # is scored is the first label token
            forced_bos = getattr(base.config, "forced_bos_token_id", None)
            if forced_bos is None:
                forced_bos = getattr(base.generation_config, "forced_bos_token_id", None)
            if forced_bos is not None:
                dec_in = torch.cat([dec_in, torch.full_like(dec_in, forced_bos)], dim=1)
            kw = dict(decoder_input_ids=dec_in)
        else:   # the last column is the last prompt token only if padding is on the left
            kw = mask_position_ids(base, attention_mask)
        probs_sum = None
        for _ in range(n_passes):
            out = base(input_ids=input_ids, attention_mask=attention_mask, **kw)
            p = torch.softmax(out.logits[:, -1, :].float(), dim=-1)
            probs_sum = p if probs_sum is None else probs_sum + p
    finally:
        base.train(was_training)
    mean_p = (probs_sum / n_passes).clamp_min(1e-12)
    pred_entropy = -(mean_p * mean_p.log()).sum(-1)
    return pred_entropy.detach().cpu().numpy()


# --------------------------------------------------------------------------- #
# Static Mahalanobis (Ren et al. 2023)
# --------------------------------------------------------------------------- #
@dataclass
class MahalanobisDetector:
    """Single-Gaussian Mahalanobis distance, fit once and NEVER adapted (this is
    the static baseline DARL is compared against). float64, shared precision."""
    reg_covar: float = 1e-4

    def fit(self, Z: np.ndarray) -> "MahalanobisDetector":
        Z = np.asarray(Z, dtype=np.float64)
        self.mu_ = Z.mean(axis=0)
        cov = np.cov(Z, rowvar=False)
        cov = cov + self.reg_covar * np.eye(cov.shape[0])
        self.prec_ = np.linalg.inv(cov)
        return self

    def score(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        d = Z - self.mu_
        return np.einsum("nd,de,ne->n", d, self.prec_, d)  # higher => more OOD
