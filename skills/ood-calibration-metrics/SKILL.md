---
name: ood-calibration-metrics
description: Compute the OOD-detection, calibration, and selective-generation metrics the paper needs - AUROC, AUPR, FPR@95, ECE, Inf-ECE, Brier, NLL, risk-coverage / AURC - plus seeds, bootstrap CIs, and significance tests. Use whenever turning model outputs into reportable numbers or building the results tables.
---

# OOD-detection, calibration & selective-generation metrics

The existing code only plots entropy histograms. This skill defines the full metric suite
so every claim is quantitative and reviewer-defensible. Implement once in `metrics.py`,
consumed by every run via `results.json`.

## Inputs
Each eval produces, per test example: the OOD score `s` (entropy, `-confidence`, or
`d_min` depending on method), the binary `is_ood` label, the predicted label/sequence, the
gold label, and the per-token confidences (for ECE/Inf-ECE).

## OOD detection (threshold-free; the headline metrics)
- **AUROC** — area under ROC of `s` separating ID vs OOD. Primary number.
- **AUPR-In** and **AUPR-Out** — average precision treating ID and OOD respectively as
  the positive class (report both; far-OOD vs near-OOD imbalance differs).
- **FPR@95TPR** — false-positive rate at 95% true-positive rate. Lower is better; the
  metric reviewers look at for "does it work at a usable operating point."
Use `sklearn.metrics.roc_auc_score`, `average_precision_score`, and a manual FPR@TPR.
Orient `s` consistently (higher = more OOD); assert and log the orientation.

## Calibration
- **ECE** — standard expected calibration error, N=15 equal-width bins over max-softmax
  confidence (sequence-level: use the geometric-mean token prob or the first-token prob;
  document the choice).
- **Inf-ECE** — the paper's token-level inference ECE (Appendix A). Bin **all tokens** by
  predicted confidence into N equal-width bins; per bin compute `conf(D_n)` (mean predicted
  prob) and `acc(D_n)` (fraction of tokens needing no correction / matching the reference);
  `Inf-ECE = sum_n (|D_n| / sum|D_m|) * |acc(D_n) - conf(D_n)|`. Implement exactly per the
  appendix formula; this is a named contribution-adjacent metric, so it must match.
- **Brier score** and **NLL** on the ID test set.
Report calibration **before vs after** each RL method to show the calibration gain.

## Selective generation (the paper's "answer when confident, abstain when not")
- **Risk–Coverage curve**: sort by confidence; at each coverage c (fraction answered),
  plot risk (error rate among answered). Use the abstention score = entropy or `d_min`.
- **AURC** (area under risk–coverage) and **E-AURC** (excess over optimal). Lower better.
- **Coverage@Risk** (e.g., max coverage with risk ≤ 5%) and **Risk@Coverage**.
- For the REFUSE variant: report ID accuracy retained vs OOD abstention rate as a
  trade-off curve.

## Task quality (the safety check)
Accuracy / macro-F1 for intent; BLEU + ROUGE-L for paraphrase; accuracy for sentiment.
The thesis is "calibration without hurting ID quality" — every results row pairs a
detection/calibration gain with the ID-quality delta so reviewers see it didn't tank.

## Statistical rigor (do not skip — this is what gets papers accepted)
- **Seeds**: run every reported config with **≥3 seeds** (5 for the main table if budget
  allows). Report `mean ± std`.
- **Bootstrap CIs**: 1000-resample bootstrap 95% CI on AUROC / AURC / ECE for the main
  table; store the CI in `results.json`.
- **Significance**: for "method A vs method B" claims, paired bootstrap or **Wilcoxon
  signed-rank** across the matched (dataset × seed) results; report p-values and mark
  significant cells. Don't claim "better" on overlapping CIs.
- **Correlation**: Spearman ρ between `d_min` and perplexity (validates the distance
  method); Pearson/Spearman between entropy and correctness (validates entropy method).

## results.json schema (write this exact shape)
```json
{
  "exp_id": "...", "model": "...", "dataset": "...", "method": "...",
  "ft_regime": "full|lora|prompt|prefix", "seed": 0,
  "ood": {"auroc": .., "aupr_in": .., "aupr_out": .., "fpr95": ..},
  "calibration": {"ece": .., "inf_ece": .., "brier": .., "nll": ..},
  "selective": {"aurc": .., "e_aurc": .., "cov_at_risk5": ..},
  "quality": {"accuracy": .., "macro_f1": .., "bleu": .., "rougeL": ..},
  "diagnostics": {"id_entropy_mean": .., "ood_entropy_mean": .., "entropy_gap": ..,
                  "spearman_dmin_ppl": ..},
  "trainable_params": .., "trainable_pct": .., "infer_latency_ms": ..,
  "git_sha": "...", "config": {...}
}
```

## Pitfalls
- AUROC is undefined if a split has one class only — guard and skip with a clear log.
- ECE is sensitive to bin count — fix N and state it; report adaptive-binning ECE in the
  appendix as a robustness check.
- For decoder-only models, "token accuracy" for Inf-ECE means matching the reference
  continuation; define the reference clearly per task.
