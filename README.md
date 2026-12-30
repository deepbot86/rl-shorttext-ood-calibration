# Calibrating Short-Text Generative Models for OOD Detection with Reinforcement Learning

<p align="center">
  <a href="paper/fig1_teaser_col.pdf">
    <img src="assets/fig1_teaser_col.png" width="560" alt="Figure 1: Entropy-RL uses mean token entropy and DARL uses distance to a stored Gaussian mixture to decide when to answer (set an alarm) or abstain (write a haiku).">
  </a>
</p>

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
scripts/                  tier generators for tuning / final runs, table script (paper_tables.py)
tests/                    unit tests (CPU) and GPU smoke / validation scripts
```

## Setup

Python 3.10 or 3.11 (the reported runs used Python 3.11.11).

```bash
# install a torch build matching your CUDA version first if needed, e.g. CUDA 12.4:
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Every model is at most 1.5B parameters and every run uses one GPU; the sweep runs one job per
GPU. Most runs need under 24 GB; GRPO runs of the 1.1B and 1.5B models (TinyLlama, OLMo-2) peak at about
32 GB, so a 40 GB or larger GPU is recommended for those.

Models and datasets are downloaded from the Hugging Face Hub into `cache_dir/` on first
use. Fine-tuned checkpoints are cached in `sft_cache/` and run outputs go to `runs/`;
all three locations can be changed in a config's `base` block (`cache_dir`,
`sft_cache_root`, `output_root`). When several jobs start at once it is safer to populate
the cache with one run first and then launch the sweep with `--offline`.

Models above about 1.1B parameters (TinyLlama-1.1B, OLMo-2) are fine-tuned with 8-bit
AdamW, which needs `bitsandbytes` and a CUDA GPU. OLMo-2 (every `configs/*olmo*.yaml`) needs
`transformers>=4.47`: install `requirements-newmodels.txt` (transformers 4.50.3) in a separate environment
for those configs. Every other config uses `requirements.txt`. The OLMo-2 environment's `bitsandbytes` (0.45.3)
compiles a small CUDA helper on first use, so it also needs a C compiler (for example `apt-get install gcc`;
the PyTorch `-devel` images include one).

## Checking the installation

```bash
pytest tests/test_sweep_configs.py tests/test_rl_algos.py tests/test_pipeline_consistency.py tests/test_tuning.py
```

These run on CPU in about two minutes without downloading anything: they check that every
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

Each YAML in `configs/` defines a grid (`axes`) and the hyperparameters shared by every run in it (`base`,
`eval`). Every tuning config is generated by a script in `scripts/`; the generated files are included, so the
test runs can be launched without repeating the tuning.

| Step | Configs | Runs | What it is |
|---|---|---|---|
| Untuned grid | `tier1.yaml`, `tier_decoder_extra.yaml`, `tier_olmo.yaml`, `tier_massive.yaml`, `tier_massive_olmo.yaml` | 96, 96, 24, 96, 12 | the original default setting, 3 seeds; base config of everything below |
| Tuning, stage 1 | `tune_stage1.yaml` | 795 | seeded random search, 5 models x 3 datasets, validation split |
| Tuning, stage 2 | `tune_stage2.yaml` | 405 | TPE proposals warm-started from stage 1 |
| Tuning, stage 2b | `tune_confirm.yaml` | 360 | the best settings re-run on seeds 1-2 |
| Tuned picks | `tuned_choice.yaml` | — | one setting per method x model family (encoder-decoder / decoder-only) |
| Test runs, self-critical (Tables 1-4) | `final_tier1.yaml`, `final_tier_decoder_extra.yaml`, `final_tier_massive.yaml`, `final_tier_olmo.yaml`, `final_tier_massive_olmo.yaml` | 5 seeds | tuned settings + the baselines |
| GRPO check | `tune_grpo_a*.yaml`, `tune_grpo_b*.yaml` | 270 | GRPO group size x learning rate, validation split |
| Test runs, GRPO (Tables 1-4, Entropy-RL / DARL) | `grpo_final_tier*.yaml` | 405 | each self-critical test run with only the GRPO keys changed |
| Estimators (Table 5) | `tier3_rlalgo.yaml` (+ `tier1.yaml`) | 54 | untuned Entropy-RL under three estimators |
| Adapter tuning (Table 6) | `tune_peft_lora.yaml`, `tune_peft_soft.yaml` | 48, 24 | adapter learning rates, validation split |
| Adapter test runs (Table 6) | `tier_peft_lora.yaml`, `tier_peft_prompt.yaml`, `tier_peft_prefix.yaml`, `grpo_tier_peft_*.yaml` | 60, 10, 10, 30 | LoRA / prompt / prefix tuning in the RL phase |

```bash
python run_sweep.py --tier configs/final_tier1.yaml              # all GPUs 0-7
python run_sweep.py --tier configs/final_tier1.yaml --gpus 0,1   # a subset
./run_all.sh tables     # every test config behind Tables 1-6 except OLMo-2, with a smoke check first
./run_all.sh olmo       # the OLMo-2 test configs (requirements-newmodels.txt environment)
```

Runs are idempotent: a run whose `results.json` exists is skipped, so an interrupted
sweep can be restarted with the same command. Progress is written to
`<output_root>/sweep_state.json`, each run logs to `<output_root>/<run id>/train.log`,
and a failed run leaves a `FAILED` marker without stopping the queue. A single run can
be started directly:

```bash
CUDA_VISIBLE_DEVICES=0 python train_eval.py --tier configs/final_tier1.yaml \
    --model facebook/bart-base --dataset clinc150 --method distance_rl --seed 0 --variant tuned-distance_rl-ed
```

Configs that share an output directory share fine-tuned checkpoints: the GRPO and self-critical test runs of
a (model, dataset, seed) start from the same fine-tuned model. `run_all.sh` puts every config under one
`DATA_ROOT` (`cache_dir/`, `sft_cache/`, `runs/`).

### Re-running the tuning (optional)

```bash
python scripts/make_tune_tiers.py                                    # configs/tune_stage1.yaml
python run_sweep.py --tier configs/tune_stage1.yaml
python scripts/propose_stage2.py --runs runs --tier configs/tune_stage1.yaml \
    --out configs/tune_stage2.yaml --n 8                              # needs optuna
python run_sweep.py --tier configs/tune_stage2.yaml
python scripts/select_tuned.py --runs runs --tier configs/tune_stage1.yaml configs/tune_stage2.yaml \
    --emit configs/tune_confirm.yaml --top 3 --seeds 1 2
python run_sweep.py --tier configs/tune_confirm.yaml
python scripts/make_final_tiers.py --runs runs \
    --tiers configs/tune_stage1.yaml configs/tune_stage2.yaml configs/tune_confirm.yaml   # tuned_choice + final_tier*
python scripts/make_grpo_tiers.py a --method entropy_rl   # then distance_rl, combined; run them
python scripts/make_grpo_tiers.py b --runs runs --method entropy_rl   # stage b; run it
python scripts/make_grpo_tiers.py decide --runs runs --method entropy_rl
python scripts/make_grpo_final_tiers.py                   # grpo_final_tier*, grpo_tier_peft_*
python scripts/make_peft_tiers.py tune                    # run tune_peft_*, then:
python scripts/make_peft_tiers.py final --runs runs       # tier_peft_*
```

## OOD protocol

`configs/ood_pairings.yaml` is read by both training and evaluation.

| ID dataset | Near-OOD | Far-OOD |
|---|---|---|
| CLINC150 (150 intents) | built-in out-of-scope class | TREC, SST-2 |
| Banking77 (50 intents) | the 27 held-out intents | ATIS, CLINC150 out-of-scope |
| MASSIVE en-US (40 intents) | the 20 held-out intents | MASSIVE de-DE (all 60 intents), SNIPS |

Held-out intents are drawn with the run seed, so the ID / near-OOD class partition
differs between seeds and is the same for every method within a seed. Near-OOD training
examples are used by the RL phase only; supervised fine-tuning sees ID data only.

## RL estimators and Table 5 (`tier3_rlalgo.yaml`)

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
(`...__entropy_rl-grpo__...`), and the `self_critical` arm is the Entropy-RL runs of `tier1.yaml`
(same run ids, fine-tuned checkpoints shared through `sft_cache/`). Table 5 uses this untuned setting.

The tuned test runs of Tables 1-4 and 6 use **GRPO for Entropy-RL and DARL** and **self-critical for Combined**
(`configs/grpo_final_tier*.yaml` vs `configs/final_tier*.yaml`). The GRPO keys were chosen on the validation
split against the tuned self-critical setting, under a decision rule fixed before any GRPO result
(`scripts/make_grpo_tiers.py`): Entropy-RL and DARL passed; Combined failed it on accuracy, and on the test
split GRPO lowers Combined's accuracy sharply on decoder-only models, so Combined keeps self-critical.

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

`python aggregate.py --runs runs` writes `runs/agg.csv` and prints console tables; the paper tables come
from `scripts/paper_tables.py` (see "Reproducing the tables").

Notes on what the numbers mean:

- The Mahalanobis baseline and DARL use the same embedding: the mean encoder (or prompt)
  state concatenated with the mean decoder (or response) state, with the gold label
  teacher-forced for the ID reference set and the model's own greedy output at test time.
- DARL's distance threshold `tau_d` is the 0.95 quantile of `d_min` over ID training
  examples held out from the mixture fit.
- MC-Dropout needs dropout in the model. Checkpoints trained without it (the default for
  the Qwen, Llama-family and Pythia configurations) give identical passes, so the score
  reduces to the entropy of the first label token.
- `max_target_len` is 24 tokens, above the longest label of any dataset under any of the
  nine tokenizers (21, a Banking77 intent under T5). Labels longer than `max_target_len`
  would be truncated in fine-tuning and could never be matched exactly; fine-tuning logs
  any such label and records it in `sft_meta.json`. Changing `max_target_len` needs new
  fine-tuned checkpoints: a cached one trained with other settings is refused.

`aggregate.py` and `paper_tables.py` only read completed runs and report the mean and sample standard
deviation over seeds; validation (`val__`) and smoke (`smoke__`) runs are never used.

## Hyperparameter tuning (validation split)

`configs/tune_stage1.yaml` (written by `scripts/make_tune_tiers.py`) is a seeded random
search over the DARL, Entropy-RL and Combined hyperparameters, and over the embedding
used by the static Mahalanobis baseline. The search runs on 5 models x 3 datasets and is
evaluated on validation data carved out of the training split (`base.holdout_val`):
- 600 ID training examples are held out, at most 20% of the split;
- 600 near-OOD training examples are held out, at most 50% of the pool.

Neither held-out set is used for fine-tuning, RL or the Gaussian fits. Far-OOD is
dropped and no test split is read. Validation runs have a `val__` run id and their own
fine-tuned checkpoints, and `aggregate.py` keeps them out of the method tables.

`select_tuned.py` compares each variant with `default` on the same (model, dataset, seed)
and ranks variants by the mean paired gain minus one standard error. It selects one
setting per method and architecture family, never per (model, dataset).

## Reproducing the tables

With every test config run into one directory (`runs/`, or `$DATA_ROOT/runs` with `run_all.sh`):

| Table | Command |
|---|---|
| Settings behind the tuned rows | `python scripts/paper_tables.py settings --estimator mixed` |
| 1 (CLINC150, Banking77) | `python scripts/paper_tables.py table1 --paper-only --estimator mixed --runs runs` |
| 2 (decoder-only models) | `python scripts/paper_tables.py table2 --paper-only --estimator mixed --runs runs` |
| 3 (MASSIVE) | `python scripts/paper_tables.py table3 --estimator mixed --runs runs` |
| 4 (paired significance) | `python scripts/paper_tables.py table4 --estimator mixed --runs runs` |
| 5 (RL estimators, untuned) | `python scripts/paper_tables.py table5 --runs runs` |
| 6 (fine-tuning regime) | `python scripts/paper_tables.py table6 --estimator mixed --runs runs` |

`--estimator mixed` takes Entropy-RL and DARL from the GRPO test runs and Combined from the self-critical
ones; `--estimator sc` and `--estimator grpo` give the all-self-critical and all-GRPO versions. The outputs
of these commands for the reported runs are in `results/`.

## Compute

Every run uses one GPU (NVIDIA H200 141 GB or B200 180 GB). Rerunning only the reported test results
(Tables 1-6) from the released tuned settings takes 624 runs and about 210 GPU-hours (`results/07_compute.md`).
Measured from the run logs, all the configs above, including the tuning, took about 525 GPU-hours:

| Part | GPU-hours |
|---|---|
| Test runs, GRPO (Tables 1-4, 6) | 225 |
| Test runs, self-critical (Tables 1-4, 6) | 54 |
| Untuned grids and baselines | 42 |
| Table 5 estimators | 5 |
| Tuning, stages 1 / 2 / 2b | 96 |
| GRPO check (validation) | 97 |
| Adapter tuning | 5 |

A single test run takes 5-110 minutes depending on the model, dataset and estimator (GRPO runs of the 1B
models are the slowest).

## Models, datasets and licences

All models are public Hugging Face checkpoints; fine-tuned and calibrated weights are not
included. Licences as listed on each model / dataset card:

| Model | Hub id | Licence |
|---|---|---|
| BART-base | `facebook/bart-base` | Apache-2.0 |
| T5-base | `google-t5/t5-base` | Apache-2.0 |
| GPT-2 | `gpt2` | MIT |
| Qwen2.5-0.5B | `Qwen/Qwen2.5-0.5B` | Apache-2.0 |
| OPT-350M | `facebook/opt-350m` | OPT model licence (research use) |
| Pythia-410M | `EleutherAI/pythia-410m` | Apache-2.0 |
| SmolLM2-360M | `HuggingFaceTB/SmolLM2-360M` | Apache-2.0 |
| TinyLlama-1.1B-Chat | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | Apache-2.0 |
| OLMo-2-1B-Instruct | `allenai/OLMo-2-0425-1B-Instruct` | Apache-2.0 |

| Dataset | Hub id (config) | Licence |
|---|---|---|
| CLINC150 | `clinc_oos` (`plus`) | CC BY 3.0 |
| Banking77 | `banking77` | CC BY 4.0 |
| MASSIVE | `AmazonScience/massive` (`en-US`, `de-DE`) | CC BY 4.0 |
| ATIS | `tuetschek/atis` | see dataset card |
| TREC | `trec` | see dataset card |
| SST-2 | `glue` (`sst2`) | see dataset card |
| SNIPS built-in intents | `snips_built_in_intents` | CC0 1.0 |

## GPU smoke scripts

The `tests/smoke_*.py` scripts exercise data loading, fine-tuning, both calibrators, PEFT
and evaluation on about 50 examples with real models. They download models and datasets, are meant for a GPU, write to their own `runs_*`
directories, and read the Hugging Face cache location from `CALIB_CACHE_DIR` (default
`cache_dir`):

```bash
CUDA_VISIBLE_DEVICES=0 python tests/smoke_train.py
```
