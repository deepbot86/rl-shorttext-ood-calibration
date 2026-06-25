---
name: distance-rl-calibration
description: Implement and run Distance-Aware RL Calibration (DARL-XL) - the Mahalanobis/GMM reward method with dual anchor-target GMMs (Double-DQN style), periodic resync, and EMA covariance refresh. This method is NOT yet implemented in the user's codebase. Use when building or running the distance-aware calibrator, the combined entropy+distance method, or their ablations.
---

# Distance-Aware RL calibration (DARL-XL)

## Status: implement from scratch (the entropy method exists; this one does not)
Build it to match Algorithm 1 in the paper. It turns OOD *detection* into in-model
*calibration*: a Mahalanobis distance to a Gaussian-mixture manifold becomes an RL reward
that pulls ID embeddings toward the manifold and pushes OOD embeddings away.

## Components

### 1. Embeddings
Use `extract_embeddings(model, batch) -> (z_enc, z_dec)` from the backbones-and-peft
skill. Concatenate or treat separately; the paper fits GMMs on both encoder and decoder
states. Default: fit one GMM over the stacked `[z_enc; z_dec]` per example, plus optional
separate input/output GMMs for the appendix RMD analysis.

### 2. Gaussian Mixture Model (K components)
`p(z) = sum_k w_k N(z | mu_k, Sigma_k)`. Per-component squared Mahalanobis distance
`d_k(z) = (z - mu_k)^T Sigma_k^{-1} (z - mu_k)`; OOD score `d_min(z) = min_k d_k(z)`.
- Fit with `sklearn.mixture.GaussianMixture(n_components=K, covariance_type='full',
  reg_covar=1e-4)` on the ID training embeddings.
- Embeddings are anisotropic and correlated, so **full** covariance + `Sigma^{-1}` (the
  whitening) is the point — do not use Euclidean/`spherical`.
- Cache `Sigma_k^{-1}` (precision) once per fit; recomputing per batch is wasteful.
- `K` is an ablation knob (try 1, 4, 8, 16). `K=1` reduces to single-Gaussian Mahalanobis.

### 3. Dual GMMs (Double-DQN-style stabilization)
The reward is non-stationary because embeddings move as the policy updates. Maintain:
- **Anchor GMM** `G_A`: fit once on the initial (pre-RL) ID embeddings; **never updated**.
- **Target GMM** `G_T`: starts as a copy of `G_A`; **re-fit every `K_sync` epochs** on the
  *accepted* roll-outs (the ID-labeled, high-reward generations from the current policy).
Reward distance uses `d_min = min(d_{G_A}, d_{G_T})` so the policy cannot "cheat" by
dragging both the embeddings and the manifold together.

### 4. EMA covariance refresh (between hard syncs)
Between `K_sync` resyncs, track gradual drift with rank-one EMA updates per component:
`mu_{t+1} = alpha*mu_t + (1-alpha)*z_t`,
`Sigma_{t+1} = alpha*Sigma_t + (1-alpha)*(z_t - mu_{t+1})(z_t - mu_{t+1})^T`.
Cost is O(d^2) per batch (<5% GPU overhead — verify and report this). Use it only for
`G_T`, never `G_A`.

### 5. Reward
`R(x,y) = q(y) - lambda_d * [d_min(x,y) - tau_d]_+ - lambda_e * [H(y) - tau_e]_+`
- `q(y)`: task quality (same metrics as entropy skill).
- `[.]_+` is hinge (ReLU): only penalize distance/entropy *above* the ID thresholds
  `tau_d, tau_e`.
- For OOD examples the intended effect is large `d_min` → large penalty unless the policy
  abstains; for ID, embeddings near the manifold → near-zero penalty.
Optimize with PPO (TRL) or the same self-critical/REINFORCE path as the entropy method;
warm up by training heads/adapter for K steps before unfreezing the backbone, then joint
with 10x smaller backbone LR.

### 6. Deployment / inference scoring
At eval, compute `d_min`, fit **isotonic regression** mapping `d_min → P(OOD)` (or
`d_min → calibrated correctness`) on a held-out ID+OOD split, then selectively generate or
abstain when `d_min > threshold` (threshold chosen at a target ID coverage, e.g. 95%).

## Reference algorithm (paper Algorithm 1, restated)
```
Init G_A = GMM({z_enc, z_dec for (x,y) in D}, K);  G_T = G_A
for epoch e:
  for minibatch x:
    (y, tau) ~ policy(. | x)
    d_min = min(d_{G_A}(z), d_{G_T}(z))
    R = q(y) - lambda_d[d_min - tau_d]_+ - lambda_e[H(y) - tau_e]_+
    update phi (and theta after warm-up) via PPO with reward R
    EMA-update G_T moments
  if e % K_sync == 0:
    re-fit G_T on accepted roll-outs
Deploy: compute d_min, isotonic-calibrate, selectively generate/abstain
```

## Baseline you must also build (to claim a win)
Implement the **static** Ren et al. (2023) detector for comparison: fit Gaussians once,
compute MD and **Relative MD** (RMD = MD_in − MD_background) with a background Gaussian
from a broad corpus; score OOD; **never adapt**. DARL-XL must be compared head-to-head
against this static baseline on AUROC/AUPR/FPR@95 and on inference latency (DARL-XL adds
no separate module at inference; static adds one — quantify both).

## Key validation claim to reproduce
The paper claims **Spearman ρ ≈ 0.7 between `d_min` and perplexity** on held-out domains.
Compute and report this correlation per model/dataset — it's evidence the distance signal
tracks genuine uncertainty.

## Ablations
- `K` (mixture components): 1 / 4 / 8 / 16.
- Single GMM vs dual anchor/target.
- With vs without EMA refresh.
- `K_sync` interval.
- `lambda_d` sweep; `tau_d` threshold.
- Combined `entropy + distance` reward vs each alone (this is likely the headline row).

## Pitfalls
- Numerical: `reg_covar` and float64 for the GMM fit; clamp `d_min` to avoid exploding
  rewards on far-OOD outliers (e.g. cap or use `log1p`).
- Don't fit the GMM on GPU tensors — move embeddings to CPU numpy.
- "Accepted roll-outs" for resync = ID examples whose reward exceeds the running mean;
  define and log the acceptance rule.
- Keep `G_A` truly frozen — a subtle bug is accidentally re-fitting it.
