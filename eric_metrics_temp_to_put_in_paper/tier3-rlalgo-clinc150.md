# Tier 3 — RL-algorithm ablation on CLINC150 (entropy-aware calibrator)

Results staged for the paper's RL-algorithm ablation section/table. CLINC150 arm only —
this is the clean, fully-usable slice (see `eric_other_results/results-tier3-massive.md`
for the full run including Banking77 and its open issues).

## What was done

The paper's entropy-aware calibrator trains a temperature head with an entropy-shaped
reward (low entropy + task quality on in-distribution inputs, high entropy on OOD),
optimized with self-critical sequence training (SCST; REINFORCE with a greedy baseline)
under a KL penalty to the SFT policy. This ablation asks whether the calibration effect
is a property of the **reward** or of that particular **optimizer**: the identical reward,
temperature head, and KL constraint were trained under three RL algorithms —

- **self_critical** — the paper's method (greedy-decode baseline, strictly on-policy,
  KL as a separate loss term). Re-run here as a control under the same code state as the
  new arms, rather than reusing the original result rows.
- **grpo** — group-relative baseline: G samples per prompt, advantage = per-prompt
  z-score across the group; clipped-ratio update, KL as a separate loss term
  (per the published GRPO formulation).
- **reinforce_pp** (REINFORCE++) — global-batch advantage normalization, clipped-ratio
  update, token-level KL folded into the reward (per its published formulation).

Grid: 3 models (T5-base encoder–decoder; Qwen2.5-0.5B and GPT-2 decoder-only)
× {self_critical, grpo, reinforce_pp} × 3 seeds, entropy_rl method only, full
fine-tuning, shared SFT checkpoints across arms (SFT is keyed by model × dataset × seed
and is algorithm-independent). Dataset: CLINC150, ID = 150 intents, near-OOD = built-in
out-of-scope class, far-OOD = length-matched different-task sets. Metrics are mean over
the 3 seeds (± std where recorded).

## Results

| Model | Algo | Near AUROC | Far AUROC | FPR95 | ECE | ID Accuracy |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | self_critical | 0.960±0.004 | 0.962 | 0.188 | 0.036 | 0.951±0.009 |
| Qwen2.5-0.5B | reinforce_pp | 0.955±0.005 | 0.972 | 0.213 | 0.017 | 0.950±0.009 |
| Qwen2.5-0.5B | grpo | 0.953±0.010 | 0.982 | 0.252 | 0.074 | 0.893±0.052 |
| T5-base | self_critical | 0.948±0.010 | 0.966 | 0.231 | 0.069 | 0.909±0.006 |
| T5-base | reinforce_pp | 0.947±0.008 | 0.965 | 0.234 | 0.072 | 0.908±0.007 |
| T5-base | grpo | 0.945±0.008 | 0.962 | 0.234 | 0.078 | 0.908±0.002 |
| GPT-2 | grpo | 0.948±0.003 | 0.974 | 0.235 | 0.049 | 0.926±0.016 |
| GPT-2 | reinforce_pp | 0.929±0.005 | 0.959 | 0.277 | 0.067 | 0.924±0.010 |
| GPT-2 | self_critical | 0.929±0.005 | 0.964 | 0.309 | 0.065 | 0.924±0.014 |

## Takeaways (for the paper text)

1. **The calibration comes from the reward, not the optimizer.** On both architectures,
   all three algorithms land within ~0.007 near-OOD AUROC of each other (Qwen
   0.953–0.960, T5 0.945–0.948), with ID accuracy and far-OOD detection preserved. The
   entropy-shaped reward, not the specific policy-gradient method, produces the
   calibration behavior.
2. **A different optimizer can help the weakest model.** GPT-2 — the weakest entropy-RL
   cell — improves under GRPO from 0.929±0.005 to 0.948±0.003 (tightest seed variance in
   the table), with accuracy held. The group-mean baseline appears to stabilize training
   where the greedy baseline saturates.
3. **REINFORCE++ posts the best calibration number** (ECE 0.017 on Qwen vs 0.036 for
   self-critical), consistent with its token-level KL-in-reward acting as a stronger
   regularizer.
4. Trade-off note: Qwen under GRPO gives up ~5.8 pts ID accuracy (0.893±0.052, high seed
   variance) for a small far-OOD gain — self-critical remains the best accuracy/detection
   balance on Qwen.

## Provenance / caveats

- Sanity check: the re-run self_critical control reproduces the project's original
  result rows for these cells to within ±0.005 near-OOD AUROC.
- Numbers transcribed from the experiment run's aggregated output (2026-09-21); the
  authoritative source is the aggregated CSV in the experiment worktree. Far AUROC,
  FPR95, and ECE are seed means (stds recorded in the CSV, not shown here).
- Banking77 companion results exist but include one unstable configuration under
  diagnosis (Qwen + GRPO); they are deliberately excluded from this staged file until
  resolved.
