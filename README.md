# Calibrating Short-Text Generative Models for OOD Detection with Reinforcement Learning

Experiment code for RL-based calibration of small generative language models on short
text (intent / query classification framed as generation). A model is first fine-tuned
on in-distribution (ID) data, then post-trained with a calibration reward so that a score
computed from the model itself (token entropy, or the distance of its embeddings to the
ID data) separates ID from out-of-distribution (OOD) inputs.

| Method (`--method`) | Signal | Training |
|---|---|---|
| `entropy_rl` | Token entropy under an input-dependent temperature `τ(x)` predicted by a small head | Reward low entropy and correct answers on ID inputs, high entropy on OOD inputs, under a KL penalty to the fine-tuned policy |
| `distance_rl` (DARL) | Mahalanobis distance `d_min` of the model's pooled embeddings to a mixture fitted on ID data (K means, one shared covariance) | ID inputs: reward a correct answer, penalise distance above a threshold. OOD inputs: reward distance up to a margin. During training the distance is the minimum over a frozen anchor mixture and a target mixture whose means track the policy; evaluation scores against the anchor |
| `combined` | `d_min`, as for DARL | DARL loop with the temperature head and an entropy penalty added |
| `baselines` | MSP, energy, MC-Dropout, static Mahalanobis | None: evaluated on the fine-tuned model |

All RL methods use near-OOD training examples as negatives; the baselines do not.

## Layout

```
calib/
  config.py               run configuration, run ids, run-directory bookkeeping
  framing.py              prompt template
  data/                   dataset loaders and ID / near-OOD / far-OOD pairings
  train/sft.py            supervised fine-tuning (cached per model x dataset x seed)
  rl/entropy_trainer.py   Entropy-RL: self-critical, GRPO, REINFORCE++ and PPO estimators
  rl/distance_trainer.py  DARL and the combined method
  rl/gmm.py               anchor / target Gaussian mixtures
  rl/rewards.py           reward shaping
  models/                 temperature-head wrappers, embedding extraction, PEFT
  baselines/detectors.py  post-hoc OOD detectors
  metrics.py, eval.py     detection, calibration and selective-generation evaluation
configs/                  sweep grids (one YAML per experiment) and OOD pairings
train_eval.py             one run: fine-tune (cached) -> calibrate -> evaluate
run_sweep.py              runs a grid, one job per GPU
aggregate.py              results.json files -> agg.csv and console tables
scripts/                  agg.csv -> LaTeX tables
tests/                    unit tests (CPU) and GPU smoke / validation scripts
```

## Setup

Python 3.10 or 3.11.

```bash
# install a torch build matching your CUDA version first if needed, e.g. CUDA 12.4:
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Every model is at most 1.5B parameters and each run fits on a single 24 GB GPU; the
sweep runs one job per GPU.

Models and datasets are downloaded from the Hugging Face Hub into `cache_dir/` on first
use. Fine-tuned checkpoints are cached in `sft_cache/` and run outputs go to `runs/`;
all three locations can be changed in a config's `base` block (`cache_dir`,
`sft_cache_root`, `output_root`). When several jobs start at once it is safer to populate
the cache with one run first and then launch the sweep with `--offline`.

Models above about 1.1B parameters (TinyLlama-1.1B, OLMo-2) are fine-tuned with 8-bit
AdamW, which needs `bitsandbytes` and a CUDA GPU. OLMo-2 (`configs/tier_olmo.yaml`,
`tier_atis_olmo.yaml`, `tier_massive_olmo.yaml`) additionally needs `transformers>=4.47`.

## Checking the installation

```bash
pytest tests/test_sweep_configs.py tests/test_rl_algos.py tests/test_pipeline_consistency.py
```

These run on CPU in under a minute without downloading anything: they check that every
config expands to the expected runs, train the `self_critical`, `grpo` and
`reinforce_pp` estimators for a few steps on tiny randomly initialised encoder-decoder
and decoder-only models, and check that fine-tuning, calibration and evaluation tokenise,
pad and pool the same way.

To list the runs of a grid without launching anything:

```bash
python run_sweep.py --tier configs/tier3_rlalgo.yaml --dry-run
```

To run one configuration end to end on 50 examples (one GPU, real models):

```bash
CUDA_VISIBLE_DEVICES=0 python train_eval.py --tier configs/tier3_rlalgo.yaml \
    --model gpt2 --dataset clinc150 --method entropy_rl --rl-algo grpo --seed 0 \
    --smoke --output-root runs_tier3_smoke
```

`run_sweep.py --smoke` does the same for every run of a grid. Smoke runs get a `smoke__`
prefix on their run id and are ignored by `aggregate.py`, so they cannot be taken for
results.

## Experiments

Each YAML in `configs/` defines a grid (`axes`) and the hyperparameters shared by every
run in it (`base`, `eval`).

| Config | Grid | Runs |
|---|---|---|
| `tier1.yaml` | BART-base, T5-base, GPT-2, Qwen2.5-0.5B x CLINC150, Banking77 x 4 methods x 3 seeds | 96 |
| `tier_decoder_extra.yaml` | OPT-350M, Pythia-410M, SmolLM2-360M, TinyLlama-1.1B-Chat, same protocol | 96 |
| `tier_olmo.yaml` | OLMo-2-1B-Instruct, same protocol | 24 |
| `tier2_peft.yaml` | LoRA for the calibration phase (T5-base, GPT-2) | 36 |
| `tier2b_softprompt.yaml` | prompt and prefix tuning for Entropy-RL | 12 |
| `tier_atis.yaml`, `tier_atis_olmo.yaml` | ATIS as the ID dataset, all nine models | 96 + 12 |
| `tier3_rlalgo.yaml` | Entropy-RL under three policy-gradient estimators | 54 |
| `tier_massive.yaml`, `tier_massive_olmo.yaml` | MASSIVE (en-US) as the ID dataset, all nine models | 96 + 12 |

```bash
python run_sweep.py --tier configs/tier1.yaml              # all GPUs 0-7
python run_sweep.py --tier configs/tier1.yaml --gpus 0,1   # a subset
```

Runs are idempotent: a run whose `results.json` exists is skipped, so an interrupted
sweep can be restarted with the same command. Progress is written to
`<output_root>/sweep_state.json`, each run logs to `<output_root>/<run id>/train.log`,
and a failed run leaves a `FAILED` marker without stopping the queue. A single run can
be started directly:

```bash
CUDA_VISIBLE_DEVICES=0 python train_eval.py --tier configs/tier1.yaml \
    --model facebook/bart-base --dataset clinc150 --method distance_rl --seed 0
```

### OOD protocol

`configs/ood_pairings.yaml` is read by both training and evaluation.

| ID dataset | Near-OOD | Far-OOD |
|---|---|---|
| CLINC150 (150 intents) | built-in out-of-scope class | TREC, SST-2 |
| Banking77 (50 intents) | the 27 held-out intents | ATIS, CLINC150 out-of-scope |
| ATIS (frequent intents) | held-out rare intents | CLINC150 out-of-scope, SST-2 |
| MASSIVE en-US (40 intents) | the 20 held-out intents | MASSIVE de-DE (all 60 intents), SNIPS |

Held-out intents are drawn with the run seed, so the ID / near-OOD class partition
differs between seeds and is the same for every method within a seed. Near-OOD training
examples are used by the RL phase only; supervised fine-tuning sees ID data only.

### Entropy-RL estimator ablation (`tier3_rlalgo.yaml`)

The ablation keeps the reward, the temperature head, the frozen reference policy and the
KL coefficient fixed and changes the policy-gradient estimator (`train.rl_algo`, or
`--rl-algo` for a single run):

| `rl_algo` | Baseline / advantage | Update | KL to the reference |
|---|---|---|---|
| `self_critical` | reward of the sample minus reward of the greedy decode, standardised over the batch | one on-policy REINFORCE step per batch | separate loss term |
| `grpo` | `group_size` samples per prompt; z-score of the reward within each prompt's group ([Shao et al., 2024](https://arxiv.org/abs/2402.03300)) | `ppo_epochs` clipped importance-ratio steps per batch | separate loss term |
| `reinforce_pp` | return-to-go of the KL-shaped reward, normalised over all tokens in the batch ([Hu et al., 2025](https://arxiv.org/abs/2501.03262)) | `ppo_epochs` clipped importance-ratio steps per batch | subtracted from the reward per token |

Two differences follow from the estimators themselves: `grpo` draws `group_size` (4)
samples per prompt, and the two clipped-ratio estimators take `ppo_epochs` (2) updates
per batch where `self_critical` takes one. All three sample and score without dropout.

The grid is 3 models (T5-base, Qwen2.5-0.5B, GPT-2) x 2 datasets x 3 estimators x 3
seeds. Runs with a non-default estimator get their own run id
(`...__entropy_rl-grpo__...`), and the config writes to `runs_tier3/` so that the
`self_critical` arm is trained alongside the other two. Fine-tuned checkpoints are shared
with `tier1.yaml` through `sft_cache/`.

```bash
python run_sweep.py --tier configs/tier3_rlalgo.yaml
python aggregate.py --runs runs_tier3     # prints the per-estimator table
```

## Results and tables

Every run writes `results.json` (plus the resolved `config.json`, `env.json` and a
`pip_freeze.txt`) with:

- detection: AUROC, AUPR, FPR@95 for near- and far-OOD, for the run's own score and for
  every baseline detector. A score whose AUROC comes out below 0.5 is sign-flipped before
  the metrics are computed (`calib/metrics.py::ood_detection_metrics`), for every method alike, so
  reported AUROCs are never below 0.5;
- calibration: ECE, token-level inference ECE, Brier, NLL;
- selective generation: AURC, excess AURC, coverage at 5% risk;
- ID quality: accuracy, macro-F1;
- diagnostics: mean ID / near-OOD entropy and their gap.

```bash
python aggregate.py --runs runs                        # -> runs/agg.csv + console tables
python scripts/make_tables.py runs/agg.csv tables      # main and decoder-only tables
python scripts/make_peft_table.py runs/agg.csv tables  # fine-tuning-regime ablation
python scripts/make_significance.py runs/agg.csv tables  # paired t intervals over seeds
```

Notes on what the numbers mean:

- The Mahalanobis baseline and DARL use the same embedding: the mean encoder (or prompt)
  state concatenated with the mean decoder (or response) state, with the gold label
  teacher-forced for the ID reference set and the model's own greedy output at test time.
- DARL's distance threshold `tau_d` is the 0.95 quantile of `d_min` over ID training
  examples held out from the mixture fit.
- MC-Dropout needs dropout in the model. Checkpoints trained without it (the default for
  the Qwen, Llama-family and Pythia configurations) give identical passes, so the score
  reduces to the entropy of the first label token.
- Labels longer than `max_target_len` (12) tokens are truncated in fine-tuning and can
  then never be matched exactly; fine-tuning logs them and records them in
  `sft_meta.json`. Raising `max_target_len` needs new fine-tuned checkpoints: a cached
  one trained with other settings is refused rather than reused.

`aggregate.py` only reads completed runs and reports the mean and sample standard
deviation over seeds. Its method comparison and the LaTeX tables use full fine-tuning and
the default estimator; the table scripts cover CLINC150, Banking77 and ATIS.

## GPU smoke and validation scripts

The `tests/smoke_*.py` scripts exercise data loading, fine-tuning, both calibrators, PEFT
and evaluation on about 50 examples with real models, and
`tests/validate_*_bart_clinc.py` run one full BART / CLINC150 configuration each. They
download models and datasets, are meant for a GPU, write to their own `runs_*`
directories, and read the Hugging Face cache location from `CALIB_CACHE_DIR` (default
`cache_dir`):

```bash
CUDA_VISIBLE_DEVICES=0 python tests/smoke_train.py
```
