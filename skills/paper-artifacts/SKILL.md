---
name: paper-artifacts
description: Aggregate completed runs into ACL-ready LaTeX tables and figures and draft the evaluation section text, including the reframed (non-search-specific) narrative. Use after runs finish, when building results.json aggregations into booktabs tables, plots, or paper prose.
---

# Paper artifacts: tables, figures, and the evaluation section

## Inputs
Only completed `runs/*/results.json`. Aggregation **never** re-runs models and **never**
invents a missing number — if a cell has no run, leave it blank/`--` and flag it.

## Aggregation
`aggregate.py`:
- Load all `results.json`, build a tidy DataFrame (one row per run).
- Group by `(model, dataset, method, ft_regime)`, aggregate over seeds →
  `mean ± std`, attach bootstrap 95% CI.
- Run the paired significance tests (Wilcoxon across matched dataset×seed) for the
  method comparisons and store p-values.
- Emit both a machine-readable `agg.csv` and the LaTeX below.

## Tables (use `booktabs`, match the EMNLP/ACL style already in the .tex)
1. **Main results table** — rows: methods (baselines then ours); column groups: per
   dataset × {AUROC, FPR@95, ECE, AURC}. Bold the best per column; mark statistically
   significant wins. Pair each with the ID-quality column so the "no quality loss" claim
   is visible.
2. **PEFT ablation table** — rows: ft_regime × method; columns: AUROC, ECE, AURC,
   **trainable %**. Headline: how little adaptation is needed for the calibration gain.
3. **Method ablation table(s)** — entropy (λ_c, λ_e, H_0, REFUSE on/off, rl_algo) and
   distance (K, dual-vs-single GMM, EMA on/off, K_sync, λ_d).
4. **Generalization / breadth table (appendix)** — all models × datasets, AUROC + ECE.
5. **Cost table** — trainable params, RL post-training time, inference latency (ours adds
   no separate OOD module; static Mahalanobis baseline does — quantify the delta).
Caption sizes: do **not** override the template's caption font (the .tex notes this).

## Figures
- **Entropy distribution shift** (ID vs OOD, before vs after RL) — already produced by
  the existing scripts; regenerate cleanly across models. This is the intuition figure.
- **Risk–coverage curves** for ours vs baselines on the main datasets.
- **ROC curves** (near-OOD and far-OOD) for ours vs static Mahalanobis.
- **`d_min` vs perplexity scatter** with the Spearman ρ annotation (validates DARL-XL).
- **Reliability diagrams** before/after calibration.
Export vector PDF at the paper's `\columnwidth`/`\textwidth`; keep fonts legible at print
size; colorblind-safe palette.

## Drafting the evaluation section (the reframed narrative)
Keep the framing tight per `project.md`: short motivation, then evaluation-heavy.
Structure the ~2 evaluation pages as:
1. **Setup** — datasets (short-text intent/paraphrase/sentiment with near/far-OOD),
   models (enc-dec + decoder-only), baselines, metrics, seeds, hardware. One short table
   of input-length stats to substantiate "short text".
2. **Main results** — Table 1. State wins/losses plainly; quote AUROC/FPR@95/ECE/AURC
   with CIs; note where the static Mahalanobis baseline is matched vs beaten.
3. **Effect of fine-tuning regime** — Table 2 (full vs LoRA vs prompt vs prefix), with the
   minimal-overhead message.
4. **Ablations** — what each reward term / GMM component contributes.
5. **Analysis** — entropy-gap growth, `d_min`↔perplexity ρ≈0.7, selective-generation
   trade-off, qualitative OOD/abstention examples.
6. **Limitations** (mandatory section) — e.g., English short text only; small models
   (≤1.1B) — scaling unverified; PPO sampling variance; OOD-label supervision needed at
   training time; results shown for classification/paraphrase/sentiment framings.

## Honesty guardrails (these protect the submission)
- Every number traces to a `results.json` + git SHA. Add a "reproducibility" appendix
  paragraph listing seeds, library versions, and the exact config files.
- If `combined` doesn't beat the better single method on some dataset, report it and
  discuss — mixed results with explanation read as more credible than a clean sweep.
- Don't round away uncertainty: report `mean ± std`; don't claim significance on
  overlapping CIs.

## Pitfalls
- Keep table widths within the two-column ACL layout — prefer `\resizebox` or split tables
  over shrinking captions/fonts.
- Reuse the existing `.tex` macros and bibliography; cite Hendrycks (MSP), Guo (temp
  scaling), Liu (energy), Gal (MC-dropout), Ren et al. 2023 (static Mahalanobis),
  Rennie (self-critical), Williams (REINFORCE).
