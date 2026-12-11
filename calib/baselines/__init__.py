"""calib.baselines — post-hoc OOD / calibration baselines.

MSP (Hendrycks), temperature scaling (Guo), energy score (Liu), MC-Dropout (Gal),
and the static Mahalanobis detector (Ren et al. 2023).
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
