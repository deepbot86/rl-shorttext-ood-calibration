---
name: dataset-prep
description: Prepare short-text benchmarks and ID/near-OOD/far-OOD splits for calibration and OOD-detection evaluation (CLINC150, Banking77, SNIPS, ATIS, TREC, SST-2, MRPC/QQP). Use whenever building data loaders, defining OOD pairings, or adding a new short-text dataset to the eval suite.
---

# Short-text dataset preparation

## Goal
Produce a uniform data interface for every experiment: each task yields an **ID train**,
**ID test**, **near-OOD test**, and **far-OOD test** set, plus a binary `is_ood` flag and
(for generation framing) a target string. Short text only — median input length should be
a handful of tokens.

## Canonical interface
Every dataset loader returns a dict of `datasets.Dataset` with columns:
- `text` (str): the raw short input.
- `target` (str): the supervision string for generation framing (the intent label as a
  word/phrase, the paraphrase, the sentiment word, etc.). For pure classification heads
  this can be reused as the label.
- `label` (int): integer class id where applicable (use -1 for OOD/unlabeled).
- `is_ood` (bool): False for ID, True for OOD examples.

Always prepend the task token used by the existing SFT code (e.g.
`TASK_INTENT_CLASSIFICATION`) for the seq2seq generation framing, matching
`rl_finetune_intent.py`.

## Datasets (all short text)
| Dataset | HF id | Task | Notes |
|---|---|---|---|
| CLINC150 | `clinc_oos` (`plus`) | 150 intents + OOS | **OOS = intent id 150** is the built-in OOD class. This is the primary benchmark. |
| Banking77 | `banking77` | 77 fine-grained banking intents | No native OOD; use held-out-intent split for near-OOD. |
| SNIPS | `snips_built_in_intents` | 7 voice-assistant intents | Very short utterances. |
| ATIS | `tuetschek/atis` | flight intents | Short, narrow domain — good as a far-OOD source for non-travel ID sets. |
| TREC | `trec` | question type (6 coarse) | Short questions. |
| SST-2 | `glue/sst2` | binary sentiment | Reuse existing sentiment recipe. |
| MRPC / QQP | `glue/mrpc`, `glue/qqp` | paraphrase | Reuse existing paraphrase recipe (ID=MRPC label==1, OOD=QQP). |

Pin a dataset revision/commit hash for reproducibility and cache under the project
`cache_dir` (existing scripts use a SageMaker `cache_dir` — keep it).

## OOD protocol (this is what reviewers scrutinize — get it right)
Define two regimes per ID dataset:

- **Near-OOD** (semantic shift, same surface form / domain family):
  - CLINC150 in-scope (ID) vs **CLINC150 OOS** (near-OOD). Canonical.
  - Banking77: train on a random 50-intent subset (ID); the held-out 27 intents are
    near-OOD. Fix the split with a seed and record it.
  - SNIPS / ATIS: leave-one-intent-out.
- **Far-OOD** (domain shift, different task entirely):
  - ID = CLINC150 intents → far-OOD = SST-2 reviews and/or TREC questions.
  - ID = Banking77 → far-OOD = ATIS flight queries.
  - Keep far-OOD inputs length-matched (short) so the model can't cheat on length.

Document every ID↔OOD pairing in `configs/ood_pairings.yaml`. The same pairing file is
read by training (to set `is_ood`) and by evaluation (to score detection).

## Balancing and sizing
- For RL training, follow the existing convention: sample an `id_sample_size` of ID
  examples and balance the OOD pool to match (see `rl_finetune_intent.py`,
  `concatenate_datasets(...).shuffle(seed=42)`).
- For evaluation, do **not** rebalance — report on the natural test distribution and use
  threshold-free metrics (AUROC/AUPR) plus FPR@95 so class imbalance doesn't distort.

## Length sanity check
Add a `report_length_stats()` util that prints token-length percentiles per split. The
paper's whole premise is short text; include a small table (median/95th-pct length) in
the appendix to substantiate it.

## Pitfalls
- CLINC150 `clinc_oos` label names: map numeric intent → name via
  `dataset["train"].features["intent"].names`; id 150 is `oos`. The existing code does
  this — reuse it.
- Don't leak OOD classes into SFT. SFT sees ID only; OOD appears only in the RL phase and
  at eval.
- GLUE `test` splits are unlabeled for some tasks — use `validation` for scored eval when
  labels are needed.
