"""calib.data — uniform short-text dataset interface and ID/near-OOD/far-OOD splits."""

from calib.data.loaders import (
    TaskBundle,
    holdout_split,
    load_bundle,
    list_pairings,
    CANONICAL_COLUMNS,
)
from calib.data.lengths import report_length_stats

__all__ = [
    "TaskBundle",
    "holdout_split",
    "load_bundle",
    "list_pairings",
    "CANONICAL_COLUMNS",
    "report_length_stats",
]
