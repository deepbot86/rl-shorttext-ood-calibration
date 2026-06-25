---
name: entropy-rl-calibration
description: Implement and run the Entropy-Aware RL calibrator — a learnable temperature head trained so token-level entropy stays low on in-distribution inputs and high on OOD inputs, via self-critical/REINFORCE/PPO with the paper's ID/OOD reward shaping and optional REFUSE token. Use when extending or running the entropy-aware method or its ablations.
---

# Entropy-Aware RL calibration

## What it is
A temperature head `g_phi` predicts a per-input temperature
`tau(x) = tau_min + (tau_max - tau_min) * sigmoid(g_phi(pooled_hidden))`. Logits are
divided by `tau(x)` inside `forward()` so the policy is optimized over the *same*
distribution it samples. RL post-training rewards low-entropy confident generation on ID
and high-entropy (uncertain) generation on OOD.

This already exists for BART (`bart_entropy_rl.py`, `rl_finetune_intent.py`). The job is
to (a) clean it into the shared package, (b) generalize to decoder-only models (see the
backbones-and-peft skill), and (c) add the metrics + ablations needed for the paper.

## Mean sequence entropy
`H_tau(x) = (1/T) * sum_t H[p_tau(y_t | y_<t, x)]`, where `H[p] = -sum_i p_i log p_i`.
Reuse `calculate_sequence_entropy(tokenwise_logits)` from the existing scripts (sum token
entropies / T). Collect token logits from `generate(..., output_scores=True,
return_dict_in_generate=True)`.

## Reward (match the paper exactly)
- **ID**: `R_id = lambda_q * Q(x,y) - lambda_c * H_tau(x)` — `Q` is a task quality metric
  (BLEU/ROUGE for generation framing, or teacher-forced mean log-prob of the reference as
  in `average_logprob_of_reference`; exact-match/F1 for intent).
- **OOD**: `R_ood = lambda_e * (H_tau(x) - H_0)` — rewards entropy above threshold `H_0`.
- **OOD with refusal**: `R_ood_refuse = lambda_r * 1[y starts with <REFUSE>] +
  lambda_e * (H_tau(x) - H_0)`.
- **Composite**: `R = (1-ood)*R_id + ood*[ beta*R_ood + (1-beta)*R_ood_refuse ]`.
- KL-to-reference regularization goes in the **policy-gradient objective**, not the
  reward (the paper's Appendix C / Eq. pg): subtract
  `lambda_KL * grad KL(pi_theta,tau || pi_theta0)`.

Default starting hyperparameters (from existing code, tune in ablations):
`H_0=2.0, lambda_q=1.0, lambda_c≈0.1–0.3, lambda_e=0.2, lambda_r∈[0.5,1.0], beta∈[0,1],
tau_min=0.5, tau_max=2.5, init_kl_coef=0.1`.

## Optimizer
Three variants to support (the paper cites self-critical + REINFORCE; TRL gives PPO):
- **Self-critical**: advantage `A = R(sample) - R(greedy@tau_min)` — the existing
  baseline. Stable, cheap, good default.
- **REINFORCE** with the KL term (paper's stated optimizer).
- **PPO** via TRL (`PPOTrainer`, existing wiring) — keep as a comparison point.
Expose `--rl-algo {self_critical,reinforce,ppo}` and ablate it.

## Two-phase training (stability)
1. Freeze backbone `theta`, train only temperature head `phi` for `K` steps.
2. Joint fine-tune backbone + head with `10x` smaller LR on backbone (prevents
   catastrophic forgetting). Under PEFT regimes, phase 2 trains the adapter + heads only.

## What to measure (the calibration payoff)
For each (model, dataset, ft-regime, seed):
- Entropy distributions ID vs OOD (the existing KDE/box plots) — keep for the figure.
- **Entropy gap** = mean OOD entropy − mean ID entropy (should grow after RL).
- Pass the per-example entropy (or `-H` confidence) as the **OOD score** into the
  ood-calibration-metrics skill → AUROC/AUPR/FPR@95.
- Calibration (ECE, Inf-ECE) before vs after RL.
- ID task quality before vs after (must not collapse — this is the key safety check).
- Selective-generation risk–coverage using entropy as the abstention score.

## Ablations for the paper
- λ_c and λ_e sweeps (confidence vs uncertainty pressure).
- `H_0` sweep.
- τ range `[tau_min, tau_max]`.
- With vs without the `<REFUSE>` head (β = 1 vs β < 1).
- RL algo (self-critical vs REINFORCE vs PPO).
- Temperature head capacity (linear vs 2-layer MLP).

## Pitfalls
- Keep τ-scaling in `forward()` AND in `generate()` (via the
  `PerSampleTemperatureLogitsProcessor`) consistent — mismatch silently breaks the policy.
- The reference (KL anchor) model must be frozen and in eval mode.
- ROUGE/BLEU with `use_aggregator=False` returns per-example scalars; the existing
  `_extract_rouge_scalar` handles dict-vs-float — reuse it.
