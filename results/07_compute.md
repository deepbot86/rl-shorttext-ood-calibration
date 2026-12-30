# Compute

The minimum needed to rerun the reported test results (Tables 1–6), starting from the released tuned settings
(`configs/tuned_choice.yaml`, `configs/grpo_final_tier*.yaml`); the hyperparameter search is not included.

| Experiment | Runs | GPU-hours |
|---|---|---|
| Baselines: fine-tuned models without RL (Tables 1–4) | 135 | 12 |
| Entropy-RL and DARL, GRPO (Tables 1–4) | 270 | 167 |
| Combined, self-critical (Tables 1–4) | 135 | 16 |
| RL-estimator comparison, untuned (Table 5) | 54 | 7 |
| Fine-tuning regimes, LoRA / prompt / prefix (Table 6) | 30 | 8 |
| **Total** | **624** | **≈210** |

- Every run uses a single NVIDIA H200 or B200 GPU. Models range from 124M to 1.5B parameters.
- Most runs need under 24 GB of GPU memory; GRPO runs of the 1.1B and 1.5B models peak at about 32 GB.
- A single run takes 5–110 minutes; each baseline run includes the model's fine-tuning.
- GPU-hours are measured from the run logs of the reported runs.
