"""calib.baselines — strong OOD/calibration baselines we must beat or match.

MSP (Hendrycks), temperature scaling (Guo), energy score (Liu), MC-Dropout (Gal),
and the static Mahalanobis / RMD detector (Ren et al. 2023) that DARL claims to
beat. These let the main table be method-vs-strong-baselines, not just ours-vs-base.
"""

from calib.baselines.detectors import (
    MahalanobisDetector,
    RelativeMahalanobisDetector,
    batch_logit_scores,
    fit_temperature,
    mc_dropout_predictive_entropy,
)

__all__ = [
    "MahalanobisDetector",
    "RelativeMahalanobisDetector",
    "batch_logit_scores",
    "fit_temperature",
    "mc_dropout_predictive_entropy",
]
