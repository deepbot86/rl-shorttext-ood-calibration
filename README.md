# Calibrating Short-Text Generative Models for OOD Detection with Reinforcement Learning

![banner](assets/banner.png)

Evaluation code and experiment harness for the paper **“Calibrating Short-Text
Generative Models for Out-of-Distribution Detection with Reinforcement Learning.”**
This repository contains everything needed to reproduce the paper's **evaluation
section**: the two proposed in-model RL calibrators, the baseline detectors, the full
metric suite, the multi-seed sweep runner, and the scripts that turn raw run outputs into
the paper's tables and figures.

> **TL;DR.** Small generative LMs used on *short text* (search/intent queries) are badly
> miscalibrated and hallucinate under distribution shift. Instead of bolting on a separate
> OOD detector, we calibrate the model *in place* with two lightweight RL post-training
> methods and enable **selective generation** (answer when confident, abstain when not).
> The two calibrators turn out to be **architecture-complementary**: distance-aware RL is
> best for encoder–decoder models, entropy-aware RL for decoder-only models.

---

## The two calibrators

| Calibrator | Mechanism | Reward | Best for |
|---|---|---|---|
| **Entropy-Aware RL** | A lightweight temperature head `g_φ` predicts an input-dependent softmax temperature `τ(x)` (adds ~0.5% params). | Reward confident, low-entropy generation on in-distribution (ID) inputs; high entropy / `⟨REFUSE⟩` on OOD inputs. Self-critical REINFORCE under a KL penalty to the SFT policy. | **Decoder-only** models |
| **Distance-Aware RL (DARL)** | A `K`-component Gaussian mixture over encoder/decoder embeddings; a Mahalanobis distance `d_min` to the nearest component is the OOD signal. A frozen **anchor** mixture + an EMA/`K_sync`-refreshed **target** mixture (Double-DQN-style) keep the reward stable as embeddings drift. | `R = q(y) − λ_d·[d_min−τ_d]₊ − λ_e·[H(y)−τ_e]₊`, optimized with PPO. At inference `d_min` is isotonic-calibrated to generate or abstain. | **Encoder–decoder** models |

`combined` runs apply both signals together. Full algorithm and derivations are in the
paper (`research_paper.tex`, Appendices C–F).

---

## Results at a glance

All numbers below are produced **only** from real `runs/*/results.json` files (mean ± std
over 3 seeds) and are reported in full in the paper tables. Headline findings:

- **Encoder–decoder:** DARL matches the strong *static* Mahalanobis detector — e.g. both
  reach **0.967 near-OOD AUROC on BART/CLINC150** — but with **no separate inference
  module**, and edges it on FPR@95.
- **Decoder-only:** embedding-distance methods degrade (≈0.62–0.81 AUROC) while
  **Entropy-RL is strongest**, beating every baseline on Qwen2.5-0.5B (0.964 vs. MSP 0.953
  on CLINC150).
- The entropy mechanism transfers across **124M → 1.5B** decoder-only models, including the
  instruction-tuned OLMo-2-1B.
- **LoRA matches full fine-tuning** for the calibration phase (~2–3% of params); prompt /
  prefix tuning underperform.
- Both calibrators **preserve ID accuracy** (within ~1.5 pts of SFT) and do not worsen ECE.

The two calibrators do **not** dominate everywhere — the honest, architecture-complementary
picture is reported as measured (see `paper/table_significance.tex` for paired bootstrap CIs).

---

## What's in this repo

```
.
├── calib/                       # the evaluation package
│   ├── config.py                # ExperimentConfig + resolved exp_id / run dirs
│   ├── data/                    # dataset loaders, ID/OOD pairings, length stats
│   ├── train/sft.py             # shared supervised fine-tuning (cached per model×dataset×seed)
│   ├── rl/
│   │   ├── entropy_trainer.py   # Entropy-Aware RL (temperature head + self-critical REINFORCE)
│   │   ├── distance_trainer.py  # DARL (PPO with Mahalanobis reward)
│   │   ├── gmm.py               # dual anchor/target Gaussian mixture + EMA refresh
│   │   └── rewards.py           # reward shaping
│   ├── models/                  # temp head, embedding extraction, PEFT, backbone wrappers
│   ├── baselines/detectors.py   # MSP, temperature scaling, energy, MC-Dropout, static Mahalanobis/RMD
│   ├── metrics.py               # AUROC, AUPR, FPR@95, ECE, Inf-ECE, Brier, NLL, AURC / risk–coverage
│   └── eval.py                  # runs detection + calibration + selective-generation eval
├── train_eval.py                # one (model × dataset × method × ft-regime × seed) run
├── run_sweep.py                 # embarrassingly-parallel queue: one job per GPU, 8 concurrent
├── aggregate.py                 # runs/*/results.json  ->  agg.csv (+ console comparison)
├── make_tables.py               # agg.csv -> paper/table_main.tex, paper/table_decoder.tex
├── make_significance.py         # paired bootstrap CIs -> paper/table_significance.tex
├── make_peft_table.py           # PEFT ablation -> paper/table_peft.tex
├── make_figures.py              # ROC, entropy-shift, d_min–ppl, risk–coverage, PEFT figures
├── make_*.py                    # teaser / concept / motivation figure generators
├── configs/                     # tier YAMLs defining the sweep grids (see below)
├── tests/                       # smoke tests + paper-number validation scripts
├── paper/                       # LaTeX evaluation section, generated tables + figures, agg.csv
├── research_paper.tex           # the full paper source
├── skills/  AGENTS.md  .kiro/   # Kiro CLI agent workspace (see docs/agent-workspace.md)
└── requirements.txt
```

**Not committed** (regenerated locally; see `.gitignore`): `runs/` (~380 GB of per-run
outputs), `sft_cache/` (~157 GB shared SFT checkpoints), `cache_dir/` (~18 GB HF cache),
and all model-weight files.

---

## Setup

Hardware used for the paper: a single `ml.g5.48xlarge` = **8× NVIDIA A10G (24 GB each)**.
All target models are ≤1.5B params, so the harness runs **one independent job per GPU**
(8 concurrent), pinned via `CUDA_VISIBLE_DEVICES` — not model sharding.

```bash
# Python 3.10. Install a torch build matching your CUDA first, e.g. for CUDA 12.4:
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Exact versions for every result are also frozen per run in
`runs/<exp_id>/pip_freeze.txt`.

### Datasets

In-distribution: **CLINC150** (150 intents + built-in out-of-scope class) and
**Banking77** (train on a fixed 50-intent subset; hold out 27 as near-OOD). OOD protocol:

- **near-OOD** (semantic shift): OOS / held-out intents.
- **far-OOD** (different task, length-matched): **TREC, SST-2, ATIS**.

Splits are seed-fixed and identical across methods. Datasets download via 🤗 `datasets`
into `cache_dir/` on first use. To avoid 8 jobs hitting the Hub at once, pre-download once
before launching a parallel sweep (the sweep then runs fully offline).

---

## Reproducing the paper's evaluation

The pipeline is: **smoke-test → run sweep → aggregate → build tables/figures.** Runs are
**idempotent** — a config whose `results.json` already exists is skipped, so the sweep is
resumable.

### 0. Smoke-test any new component first (≈1 GPU, 50 examples)

```bash
CUDA_VISIBLE_DEVICES=0 python train_eval.py \
    --tier configs/tier1.yaml \
    --model facebook/bart-base --dataset clinc150 \
    --method distance_rl --ft-regime full --seed 0 --smoke
```

This must produce a valid (tiny-numbers) `runs/<exp_id>/results.json` end to end before you
spend the GPU queue.

### 1. Run the sweeps (one job per GPU, 8 concurrent)

```bash
# Tier 1 — the main results table (4 models × 2 datasets × 4 run-types × 3 seeds)
python run_sweep.py --tier configs/tier1.yaml

# Tier 2 — decoder-only breadth (124M–1.1B) and PEFT (LoRA) ablation
python run_sweep.py --tier configs/tier_decoder_extra.yaml
python run_sweep.py --tier configs/tier2_peft.yaml
python run_sweep.py --tier configs/tier2b_softprompt.yaml   # prompt/prefix tuning

# ATIS far-OOD + the 1.5B instruction-tuned OLMo-2 cells
python run_sweep.py --tier configs/tier_atis.yaml
python run_sweep.py --tier configs/tier_olmo.yaml
```

Useful flags: `--gpus 0,1,2,3` (subset of GPUs), `--max-runs N` (dry-run the first N
specs), `--smoke` (50-example runs across the whole tier). Progress and per-spec status are
written to `runs/sweep_state.json`; per-run logs to `runs/<exp_id>/train.log`; failures get
a `FAILED` marker without crashing the queue.

Each tier config (`configs/*.yaml`) pins the full set of hyperparameters merged into every
run (SFT epochs/LR, RL algorithm, KL coefficient, entropy `λ`/`H₀`, DARL
`n_components`/`λ_d`/`margin`/`K_sync`, eval `max_test`/`md_fit_size`/`mc_passes`), so the
grids are fully specified by version-controlled files.

### 2. Aggregate raw results

```bash
python aggregate.py --runs runs --out paper/agg.csv
```

Reads only completed `results.json` files (never re-runs models), writes a tidy
`paper/agg.csv`, and prints a per-`(model, dataset)` near-OOD AUROC / ECE comparison of our
methods vs. the baselines.

### 3. Build the LaTeX tables and figures

```bash
python make_tables.py          # -> paper/table_main.tex, paper/table_decoder.tex
python make_significance.py    # -> paper/table_significance.tex (paired bootstrap 95% CIs)
python make_peft_table.py      # -> paper/table_peft.tex
python make_figures.py         # -> paper/fig_roc.pdf, fig_entropy_shift.pdf, fig_dmin_ppl.pdf,
                               #    fig_risk_coverage.pdf, fig_peft.pdf
```

Tables are generated **only** from `paper/agg.csv` (i.e. from real runs); the best entry per
column group is bolded automatically. The evaluation section that consumes them is
`paper/evaluation.tex` (included by `research_paper.tex`).

### 4. (Optional) Validate against the reported numbers

```bash
python tests/validate_darl_bart_clinc.py      # checks BART/CLINC150 DARL near-OOD AUROC ≈ 0.967
python tests/validate_entropy_bart_clinc.py
```

---

## Metrics

`calib/eval.py` + `calib/metrics.py` compute, per run:

- **Detection:** AUROC, AUPR (in/out), FPR@95 — for both near- and far-OOD.
- **Calibration:** ECE, **Inf-ECE** (token-level inference ECE, defined in the paper
  appendix), Brier, NLL, temperature-scaled ECE.
- **Selective generation:** AURC / risk–coverage, coverage@risk.
- **ID quality (safety check):** accuracy, macro-F1.
- **Diagnostics:** ID vs. OOD mean entropy + gap, Spearman(`d_min`, perplexity).

Every run also logs its resolved `config.json`, environment (`env.json`), and a
`pip_freeze.txt` snapshot for reproducibility.

---

## Models evaluated

Encoder–decoder: **BART-base**, **T5-base**.
Decoder-only (124M–1.5B): **GPT-2**, **Qwen2.5-0.5B**, **OPT-350M**, **Pythia-410M**,
**SmolLM2-360M**, **TinyLlama-1.1B**, **OLMo-2-1B-Instruct** (Tülu-3 recipe).

All are supervised-fine-tuned on in-distribution data only (no OOD leakage), then
post-trained with each calibrator. SFT is shared across calibration methods and cached in
`sft_cache/`.

---

## Agent workspace (Kiro CLI)

This repository doubles as a [Kiro CLI](https://github.com/aws/amazon-q-developer-cli) agent
workspace used to build and run the evaluation: `AGENTS.md` (always-on operating rules),
`.kiro/steering/project.md` (project context + the "ACL-rigorous" bar), `.kiro/agents/`
(the `calibration-eval` agent), and `skills/` (on-demand procedures for dataset prep,
backbones/PEFT, the two calibrators, metrics, orchestration, and paper artifacts). The
original workspace README is preserved at [`docs/agent-workspace.md`](docs/agent-workspace.md).

---

## Citation

```bibtex
@inproceedings{sharma2025shorttext_ood_rl,
  title     = {Calibrating Short-Text Generative Models for Out-of-Distribution
               Detection with Reinforcement Learning},
  author    = {Sharma, Siddharth and Genc, Sahika},
  year      = {2025},
  note      = {Evaluation code: https://github.com/deepbot86/rl-shorttext-ood-calibration}
}
```

Reproducibility principle followed throughout: **tables and figures are built only from real
`results.json` files — no placeholder or remembered numbers.**
