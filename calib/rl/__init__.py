"""calib.rl — RL post-training: entropy-aware and distance-aware (DARL) calibration."""

from calib.rl.rewards import (
    average_logprob_of_reference,
    calculate_sequence_entropy,
    compute_entropy_rewards,
)
from calib.rl.entropy_trainer import run_entropy_rl
from calib.rl.distance_trainer import run_distance_rl

__all__ = [
    "average_logprob_of_reference",
    "calculate_sequence_entropy",
    "compute_entropy_rewards",
    "run_entropy_rl",
    "run_distance_rl",
]
