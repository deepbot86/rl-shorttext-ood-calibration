---
name: experiment-orchestration
description: Plan and run the full evaluation sweep on a single 8x A10G node - a tiered experiment grid, one job per GPU via a queue, smoke tests, run tracking, resumption, and compute budgeting. Use when launching, scheduling, monitoring, or resuming experiments across the model x dataset x method x ft-regime x seed matrix.
---

# Experiment orchestration on 8× A10G

## Hardware model
One `ml.g5.48xlarge` = 8× A10G (24 GB each). All target models are ≤1.1B, so the right
pattern is **one independent run per GPU**, 8 concurrent — not model sharding. Pin with
`CUDA_VISIBLE_DEVICES=<i>`. Keep ≥2 GB headroom; if a config OOMs, drop batch size or
enable gradient checkpointing before considering sharding.

## The experiment matrix
Axes: `model × dataset × method × ft_regime × seed`.
- **methods**: `entropy_rl`, `distance_rl`, `combined`, plus baselines `msp`,
  `temp_scaling`, `energy`, `mc_dropout`, `mahalanobis_static`.
- **ft_regime**: `full`, `lora`, `prompt`, `prefix`.
- **seeds**: 3 (Tier 1/2), 5 for the final main table.

The full cross-product is large, so run in tiers. **Do not launch the whole product** —
scope explicitly with the user.

### Tier 1 — main results (run first; this is the paper's backbone)
- models: `bart-base`, `t5-base`, `gpt2`, `qwen2.5-0.5b` (2 enc-dec + 2 decoder-only).
- datasets: `clinc150` (near-OOD = OOS; far-OOD = sst2), `banking77` (near-OOD = held-out
  intents; far-OOD = atis).
- methods: `entropy_rl`, `distance_rl`, `combined`, and the strongest baselines
  (`mahalanobis_static`, `msp`, `temp_scaling`).
- ft_regime: `full` only.
- seeds: 3.
→ Produces the main OOD/calibration/selective-generation table.

### Tier 2 — PEFT ablation
- Fix model = `t5-base` and `gpt2`, dataset = `clinc150`, methods = `entropy_rl`,
  `distance_rl`, `combined`.
- ft_regime: all four (`full`, `lora`, `prompt`, `prefix`). seeds: 3.
→ Produces the "effect of fine-tuning regime" table + trainable-params column.

### Tier 3 — method ablations & breadth (budget permitting)
- Hyperparameter sweeps (λ_c, λ_e, λ_d, H_0, K, K_sync, β, rl_algo) on one model/dataset.
- Extra models (`flan-t5-base`, `opt-350m`, `pythia-410m`, `smollm2-360m`,
  `tinyllama-1.1b`) and datasets (`snips`, `trec`, `mrpc/qqp`, `sst2`) for the appendix
  generalization table.
- 5-seed re-run of the final main table.

## Run identity & directory layout
```
runs/<exp_id>/        exp_id = {model}__{dataset}__{method}__{ft}__s{seed}
  config.json         resolved config (frozen)
  results.json        all metrics (schema in ood-calibration-metrics skill)
  train.log
  model/              checkpoint (delete after metrics extracted to save disk, optional)
  plots/              entropy KDE, risk-coverage, etc.
```
A run is **idempotent**: if `results.json` exists and is complete, the queue skips it
(resume-friendly). Never overwrite a finished run silently.

## The queue runner (`run_sweep.py`)
- Read a tier config (`configs/tier1.yaml`) → expand to a list of run specs.
- Filter out runs that already have a complete `results.json`.
- Maintain 8 worker slots; each worker pops a spec, runs
  `CUDA_VISIBLE_DEVICES=<slot> python train_eval.py --config <spec> --seed <s>`, captures
  exit code, and on failure writes `FAILED` marker + stderr tail (does not crash the queue).
- Stream concise progress to `$AGENT_DISPLAY_OUT`; keep full logs on disk.
- Print a final summary table: total / done / failed, and the failed exp_ids.
A simple `concurrent.futures.ProcessPoolExecutor(max_workers=8)` over GPU slots, or
`accelerate launch` per job, both work. Prefer plain subprocess-per-GPU for isolation
(one job crashing can't take down others).

## Always smoke-test first
Before any tier, run `--smoke` (50 examples, 5 PPO steps, 1 GPU) for each *new*
(model, method) pair. The smoke run must produce a valid `results.json` (with tiny
numbers) end-to-end. Only then enqueue the tier.

## Budgeting (estimate before launching)
Per Tier-1 run, expect roughly: SFT (reuse cached SFT checkpoints across methods/seeds —
SFT does not depend on the calibration method, so fit once per model×dataset and reuse) +
RL post-training (the expensive part) + eval. Estimate wall-clock from the smoke run's
per-step time × planned steps, multiply by runs/8 (concurrency). **Report the estimate and
get user approval before launching.** Cache and share SFT checkpoints aggressively — this
is the single biggest time saver.

## Monitoring & resumption
- `nvidia-smi` snapshot util to confirm 8 GPUs are busy and within memory.
- On instance restart, re-run the queue; idempotency resumes where it stopped.
- Keep a `sweep_state.json` with per-spec status for fast status reporting.

## Pitfalls
- W&B: the existing scripts call `wandb.init`. Set `WANDB_MODE=offline` (or disable) for
  the sweep to avoid 8 concurrent online runs rate-limiting; sync later if wanted.
- HF dataset cache contention: point all jobs at one `cache_dir` and pre-download datasets
  once before launching parallel jobs (avoids 8 simultaneous downloads).
- Don't let checkpoints fill the disk — extract metrics, then optionally prune `model/`.
