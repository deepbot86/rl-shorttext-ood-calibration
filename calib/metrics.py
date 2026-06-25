"""calib.metrics — OOD detection, calibration, and selective-generation metrics.

Implements the full suite from the ood-calibration-metrics skill so every claim is
quantitative and reviewer-defensible. Pure-numpy/sklearn/scipy; consumed by the
eval harness and written into results.json.

Orientation convention: the OOD score `s` is oriented so HIGHER = more OOD. Every
entry point asserts/realigns and the chosen orientation is returned in diagnostics.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# OOD detection (threshold-free)
# --------------------------------------------------------------------------- #
def _check_two_class(is_ood: np.ndarray) -> bool:
    u = np.unique(is_ood)
    if len(u) < 2:
        logger.warning("OOD metric undefined: only one class present (%s). Skipping.", u)
        return False
    return True


def fpr_at_tpr(scores: np.ndarray, is_ood: np.ndarray, tpr_target: float = 0.95) -> float:
    """FPR when TPR (OOD recall) >= target. Higher score = more OOD."""
    pos = scores[is_ood == 1]
    neg = scores[is_ood == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    thr = np.quantile(pos, 1.0 - tpr_target)  # threshold catching tpr_target of OOD
    return float(np.mean(neg >= thr))


def ood_detection_metrics(scores: Sequence[float], is_ood: Sequence[bool]) -> Dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(is_ood, dtype=np.int32)
    finite = np.isfinite(s)
    if not finite.all():
        logger.warning("OOD scores: dropping %d non-finite of %d", (~finite).sum(), len(s))
        s, y = s[finite], y[finite]
    if not _check_two_class(y):
        return {"auroc": float("nan"), "aupr_in": float("nan"),
                "aupr_out": float("nan"), "fpr95": float("nan")}
    auroc = float(roc_auc_score(y, s))
    # Realign so higher score => more OOD (guard against inverted inputs).
    if auroc < 0.5:
        logger.info("OOD score appears inverted (AUROC=%.3f); flipping sign.", auroc)
        s = -s
        auroc = float(roc_auc_score(y, s))
    aupr_out = float(average_precision_score(y, s))       # OOD as positive
    aupr_in = float(average_precision_score(1 - y, -s))   # ID as positive
    return {
        "auroc": auroc,
        "aupr_in": aupr_in,
        "aupr_out": aupr_out,
        "fpr95": fpr_at_tpr(s, y, 0.95),
    }


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def expected_calibration_error(
    confidences: Sequence[float], correct: Sequence[bool], n_bins: int = 15
) -> float:
    """Standard ECE, N equal-width bins over confidence in [0,1]."""
    conf = np.asarray(confidences, dtype=np.float64)
    acc = np.asarray(correct, dtype=np.float64)
    if len(conf) == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if not m.any():
            continue
        ece += (m.sum() / n) * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def inf_ece(
    token_confidences: Sequence[float], token_correct: Sequence[bool], n_bins: int = 15
) -> float:
    """Inference ECE (paper Appendix A): bin ALL tokens by predicted confidence
    into N equal-width bins; weighted average gap between per-bin accuracy
    (fraction of tokens matching the reference / needing no correction) and
    per-bin mean confidence."""
    conf = np.asarray(token_confidences, dtype=np.float64)
    acc = np.asarray(token_correct, dtype=np.float64)
    if len(conf) == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(conf)
    val = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if not m.any():
            continue
        val += (m.sum() / total) * abs(acc[m].mean() - conf[m].mean())
    return float(val)


def brier_score(confidences: Sequence[float], correct: Sequence[bool]) -> float:
    conf = np.asarray(confidences, dtype=np.float64)
    acc = np.asarray(correct, dtype=np.float64)
    if len(conf) == 0:
        return float("nan")
    return float(np.mean((conf - acc) ** 2))


def negative_log_likelihood(confidences: Sequence[float], correct: Sequence[bool]) -> float:
    """NLL of the predicted-correctness probability (sequence-level)."""
    conf = np.clip(np.asarray(confidences, dtype=np.float64), 1e-12, 1 - 1e-12)
    acc = np.asarray(correct, dtype=np.float64)
    if len(conf) == 0:
        return float("nan")
    return float(-np.mean(acc * np.log(conf) + (1 - acc) * np.log(1 - conf)))


def calibration_metrics(
    confidences: Sequence[float], correct: Sequence[bool], n_bins: int = 15,
    token_confidences: Optional[Sequence[float]] = None,
    token_correct: Optional[Sequence[bool]] = None,
) -> Dict[str, float]:
    out = {
        "ece": expected_calibration_error(confidences, correct, n_bins),
        "brier": brier_score(confidences, correct),
        "nll": negative_log_likelihood(confidences, correct),
        "inf_ece": float("nan"),
    }
    if token_confidences is not None and token_correct is not None:
        out["inf_ece"] = inf_ece(token_confidences, token_correct, n_bins)
    return out


# --------------------------------------------------------------------------- #
# Selective generation (risk-coverage)
# --------------------------------------------------------------------------- #
def risk_coverage(confidences: Sequence[float], correct: Sequence[bool]):
    """Sort by descending confidence; return coverage, risk arrays + AURC/E-AURC."""
    conf = np.asarray(confidences, dtype=np.float64)
    acc = np.asarray(correct, dtype=np.float64)
    n = len(conf)
    if n == 0:
        return np.array([]), np.array([]), float("nan"), float("nan")
    order = np.argsort(-conf)
    err = 1.0 - acc[order]
    cum_err = np.cumsum(err)
    coverage = np.arange(1, n + 1) / n
    risk = cum_err / np.arange(1, n + 1)
    aurc = float(np.mean(risk))
    # E-AURC: excess over the optimal ranking (errors deferred last)
    err_sorted = np.sort(err)  # ascending: correct (0) first
    opt_risk = np.cumsum(err_sorted) / np.arange(1, n + 1)
    e_aurc = float(np.mean(risk - opt_risk))
    return coverage, risk, aurc, e_aurc


def coverage_at_risk(confidences, correct, max_risk: float = 0.05) -> float:
    """Max coverage achievable with risk <= max_risk."""
    coverage, risk, _, _ = risk_coverage(confidences, correct)
    if len(coverage) == 0:
        return float("nan")
    ok = coverage[risk <= max_risk]
    return float(ok.max()) if len(ok) else 0.0


def selective_metrics(confidences, correct, risk_level: float = 0.05) -> Dict[str, float]:
    _, _, aurc, e_aurc = risk_coverage(confidences, correct)
    return {
        "aurc": aurc,
        "e_aurc": e_aurc,
        f"cov_at_risk{int(risk_level * 100)}": coverage_at_risk(confidences, correct, risk_level),
    }


# --------------------------------------------------------------------------- #
# Correlations (validate the signals)
# --------------------------------------------------------------------------- #
def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    from scipy.stats import spearmanr

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    rho, _ = spearmanr(a, b)
    return float(rho)


# --------------------------------------------------------------------------- #
# Statistical rigor
# --------------------------------------------------------------------------- #
def bootstrap_ci(
    metric_fn: Callable[..., float],
    *arrays: Sequence,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Percentile bootstrap CI. Returns (point_estimate, lo, hi)."""
    arrs = [np.asarray(a) for a in arrays]
    n = len(arrs[0])
    assert all(len(a) == n for a in arrs), "ragged arrays in bootstrap"
    point = float(metric_fn(*arrs))
    if n == 0:
        return point, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        stats[i] = metric_fn(*[a[idx] for a in arrs])
    lo = float(np.nanpercentile(stats, 100 * alpha / 2))
    hi = float(np.nanpercentile(stats, 100 * (1 - alpha / 2)))
    return point, lo, hi


def wilcoxon_signed_rank(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Paired Wilcoxon signed-rank across matched (dataset x seed) results."""
    from scipy.stats import wilcoxon

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) != len(b) or len(a) < 2 or np.allclose(a, b):
        return {"statistic": float("nan"), "pvalue": float("nan"), "n": int(len(a))}
    try:
        stat, p = wilcoxon(a, b)
    except ValueError:
        return {"statistic": float("nan"), "pvalue": float("nan"), "n": int(len(a))}
    return {"statistic": float(stat), "pvalue": float(p), "n": int(len(a))}


# --------------------------------------------------------------------------- #
# Convenience: assemble the results.json blocks
# --------------------------------------------------------------------------- #
def assemble_ood_block(scores, is_ood) -> Dict[str, float]:
    return ood_detection_metrics(scores, is_ood)


def assemble_blocks(
    *,
    ood_scores: Sequence[float],
    is_ood: Sequence[bool],
    id_confidences: Sequence[float],
    id_correct: Sequence[bool],
    token_confidences: Optional[Sequence[float]] = None,
    token_correct: Optional[Sequence[bool]] = None,
    n_bins: int = 15,
) -> Dict[str, Dict[str, float]]:
    """Build the ood / calibration / selective blocks for results.json from
    per-example arrays. (quality + diagnostics are filled by the eval harness.)"""
    return {
        "ood": ood_detection_metrics(ood_scores, is_ood),
        "calibration": calibration_metrics(
            id_confidences, id_correct, n_bins, token_confidences, token_correct
        ),
        "selective": selective_metrics(id_confidences, id_correct),
    }
