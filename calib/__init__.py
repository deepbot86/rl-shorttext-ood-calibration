"""calib — RL-tuned calibration for short-text OOD detection.

Package layout: `config` (run configuration and bookkeeping), `data` (datasets and
ID / near-OOD / far-OOD pairings), `models` (temperature-head wrappers, embeddings,
PEFT), `train` (supervised fine-tuning), `rl` (entropy- and distance-aware RL
calibration), `baselines` (post-hoc detectors), `eval` and `metrics`.
"""

__version__ = "0.1.0"
