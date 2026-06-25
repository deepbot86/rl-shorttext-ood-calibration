---
inclusion: always
---

# Project: RL-Tuned Calibration for Short-Text OOD Detection

## What this project is
This is the experimental codebase for an ACL-track paper on **calibrating generative
NLP models on short-text inputs** so they can detect out-of-distribution (OOD) queries
and *selectively generate* (answer when confident, abstain when not).

The paper proposes **two reinforcement-learning post-training calibrators** and the
entire evaluation section exists to validate them rigorously:

1. **Entropy-Aware RL** — a small temperature head learns to keep token-level entropy
   *low* on in-distribution (ID) inputs and *high* on OOD inputs. Reward shaping rewards
   confident generation on ID and uncertain/abstaining generation on OOD.
2. **Distance-Aware RL (DARL-XL)** — a Mahalanobis reward shapes embeddings toward a
   Gaussian-mixture manifold for ID inputs and repels OOD points, stabilized by a
   Double-DQN-style anchor/target GMM pair with periodic covariance refresh.

These are the *only two contributions the evaluation must defend*. Everything else in
the paper is motivation.

## Reframing directive (READ FIRST — affects every experiment we design)
The earlier draft framed this as a multi-task seq2seq *search query understanding*
system (MAESTRO) with spell-correction and tagging. **We are deliberately narrowing the
scope.** The new framing is:

> Seq2seq encoder–decoder models and small decoder-only LMs are increasingly used for
> NLP applications that operate on *short text* (intent queries, search queries, short
> classification/paraphrase inputs). Short text causes severe miscalibration and
> fragility under distribution shift. We propose two lightweight RL calibrators that fix
> this in-model, removing the need for a bolt-on OOD detector.

Consequences for experiments:
- **Do NOT** build or evaluate search-specific tasks (spell correction, query tagging,
  reformulation, auto-complete). Drop them.
- **Do** use general short-text benchmarks (intent classification with OOS, short
  paraphrase, short sentiment, short question classification) framed as a generic
  short-text generation/understanding problem.
- The first part of the paper (motivation) should be *short*. The last ~2 pages are
  evaluation. Bias all effort toward rigorous, reproducible evaluation that a tough
  ACL reviewer would accept.

## What "rigorous, ACL-acceptable" means here (the bar)
Every headline claim needs:
- **≥3 random seeds** per configuration; report mean ± std.
- **Significance**: paired bootstrap 95% CIs (and Wilcoxon signed-rank for paired model
  comparisons) on the main results table.
- **Strong baselines**, not just our-method-vs-base. Minimum: MSP, temperature scaling,
  energy score, MC-Dropout, and the *static* Mahalanobis detector (Ren et al. 2023) we
  claim to beat.
- **Multiple model families and sizes**: at least 2 encoder–decoder families AND
  several small decoder-only models.
- **Both near-OOD and far-OOD** evaluation, not a single easy OOD set.
- **Honest reporting**: if a method loses on some setting, report it. A reviewer trusts a
  table with mixed results more than one where our method wins everywhere.

## Hardware and runtime environment
- **Instance**: a single `ml.g5.48xlarge` — **8× NVIDIA A10G (24 GB each, 192 GB total)**.
- All target models are small (≤1.1B params), so full fine-tuning fits on one A10G for
  most configs; LoRA/prompt/prefix tuning fit trivially.
- Treat the 8 GPUs as a **job queue for an embarrassingly-parallel sweep**: one
  (model × dataset × method × ft-regime × seed) run per GPU at a time. Do NOT default to
  multi-GPU sharding for these small models — data-parallel-per-job throughput is higher.
- Use `CUDA_VISIBLE_DEVICES` to pin each job to one GPU. Keep ~2 GB headroom per GPU.
- Working/results paths live under the SageMaker home (the existing scripts use
  `/home/ec2-user/SageMaker/...`); keep that convention.

## Existing assets to reuse (do not rewrite from scratch)
The user already has working code — extend it, don't replace it:
- `bart_entropy_rl.py` — BART-base + `BartWithTempAndValueHead` (temperature head + TRL
  value head), entropy-aware PPO, ID=MRPC / OOD=QQP, entropy KDE plots.
- `rl_finetune_intent.py` — CLINC150 (`clinc_oos`, OOS = intent id 150), seq2seq with a
  `TASK_INTENT_CLASSIFICATION` token, SFT then entropy-aware RL, ID-vs-OOS entropy plots.
- `rl_finetune_paraphrasing.py`, `rl_finetune_sentiment__2_.py` — same recipe on
  paraphrase and sentiment.
- `clinic150.ipynb` — exploratory CLINC150 work.

**Known gaps the agent must close** (these are the real engineering tasks):
1. **Distance-Aware RL (DARL-XL) is not implemented yet** — only entropy-aware exists.
   Implement Algorithm 1 from the paper: GMM fit on encoder+decoder embeddings, dual
   anchor/target GMMs, `d_min`, PPO reward `R = q(y) − λ_d[d_min−τ_d]_+ − λ_e[H(y)−τ_e]_+`,
   `K_sync` resync on accepted roll-outs, EMA covariance refresh.
2. **No proper OOD/calibration metrics** — only entropy histograms. Add AUROC, AUPR,
   FPR@95, ECE, Inf-ECE (defined in the paper appendix), Brier, NLL, and risk–coverage /
   AURC for selective generation.
3. **Only BART (encoder–decoder)** — add T5/Flan-T5 and small decoder-only models. The
   temperature head and embedding extraction must generalize to decoder-only architectures.
4. **No PEFT comparison** — add full FT vs LoRA vs prompt tuning vs prefix tuning.
5. **No multi-seed / no significance testing / no result aggregation.**

## Core conventions
- **Language/stack**: Python + PyTorch, HuggingFace `transformers`, `datasets`, `peft`,
  `trl`, `evaluate`, `scikit-learn`, `numpy`, `matplotlib`/`seaborn`. The user writes
  Python/PyTorch by default.
- **Reproducibility**: every run takes a single JSON/YAML config and a `--seed`; log the
  resolved config, git commit, and library versions into the run's output dir.
- **No silent failures**: if a dataset, model, or metric can't load, fail loudly with a
  clear message. Never fabricate numbers or fill missing results with placeholders.
- **Results format**: every run writes `results.json` (all metrics) + `config.json` to
  `runs/<exp_id>/`. Aggregation reads these; it never re-runs models.
- **Determinism caveats**: set seeds for torch/numpy/python and `transformers.set_seed`,
  but note in the paper that PPO sampling is stochastic — that's why we use ≥3 seeds.

## How the agent should work
1. Load the relevant skill(s) for the task at hand (see `.kiro/skills/`).
2. For any new component, write a tiny **smoke test on 1 GPU with a 50-example subset**
   before launching the full sweep. Never burn the 8-GPU queue on un-smoke-tested code.
3. Scope to the **tiered experiment grid** in the orchestration skill (Tier 1 first).
4. Aggregate → generate LaTeX tables/figures → draft the evaluation section text.
5. Keep the user in the loop before launching anything that will run for hours.
