"""calib.rl.gmm — Gaussian-mixture manifold for DARL (full-dim, shared covariance).

Design:
  * FULL-dimension embeddings (no PCA).
  * K component MEANS + ONE shared full covariance (pooled within-cluster). K=1 is
    exactly the static Mahalanobis detector; K>1 adds multi-modal means. A single
    covariance keeps it tractable: means EMA-update per step (O(KD)); the covariance
    is refreshed at resync (one O(D^3) Cholesky), not per step.
  * d_min via Cholesky whitening: precision = L L^T, maha(z) = ||(z-mu) L||^2, so
    scoring is O(N D^2 + N K D) — fast even at D~1536.

Dual GMMs (Double-DQN style): anchor G_A frozen on initial ID embeddings; target G_T
EMA-refreshed on accepted ID roll-outs and hard-resynced every K_sync epochs. The
reward uses min(d_GA, d_GT); EVAL scores under the frozen ANCHOR (clean manifold).
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class GMMScorer:
    """K means + one shared full covariance, scored by Cholesky-whitened distance."""
    n_components: int = 8
    reg_covar: float = 1e-4
    seed: int = 0
    means_: Optional[np.ndarray] = None       # [K, D]
    chol_: Optional[np.ndarray] = None        # [D, D], precision = chol chol^T
    means_w_: Optional[np.ndarray] = None     # whitened means [K, D]

    def fit(self, Z: np.ndarray) -> "GMMScorer":
        from sklearn.cluster import KMeans

        Z = np.asarray(Z, dtype=np.float64)
        Z = Z[np.isfinite(Z).all(axis=1)]
        if len(Z) == 0:
            raise ValueError("GMMScorer.fit: all embedding rows non-finite")
        n, d = Z.shape
        k = int(min(self.n_components, max(1, n // 2)))
        if k == 1:
            labels = np.zeros(n, dtype=int)
            means = Z.mean(axis=0, keepdims=True)
        else:
            km = KMeans(n_clusters=k, n_init=4, random_state=self.seed).fit(Z)
            labels = km.labels_
            means = km.cluster_centers_
        diffs = Z - means[labels]
        cov = (diffs.T @ diffs) / max(n, 1) + self.reg_covar * np.eye(d)
        precision = np.linalg.inv(cov)
        self.means_ = means
        self.chol_ = np.linalg.cholesky(precision)
        self.means_w_ = self.means_ @ self.chol_
        return self

    def _per_component(self, Z: np.ndarray) -> np.ndarray:
        Zw = np.asarray(Z, dtype=np.float64) @ self.chol_         # [N, D]
        out = np.empty((Zw.shape[0], len(self.means_)))
        for k in range(len(self.means_)):
            diff = Zw - self.means_w_[k]
            out[:, k] = np.einsum("nd,nd->n", diff, diff)
        return out

    def d_min(self, Z: np.ndarray) -> np.ndarray:
        return self._per_component(Z).min(axis=1)

    def assign(self, Z: np.ndarray) -> np.ndarray:
        return self._per_component(Z).argmin(axis=1)

    def copy(self) -> "GMMScorer":
        g = GMMScorer(self.n_components, self.reg_covar, self.seed)
        g.means_ = self.means_.copy()
        g.chol_ = self.chol_.copy()
        g.means_w_ = self.means_w_.copy()
        return g


@dataclass
class DualGMM:
    n_components: int = 8
    reg_covar: float = 1e-4
    ema_alpha: float = 0.99
    dual: bool = True
    use_ema: bool = True
    seed: int = 0
    clamp: float = 1e6
    anchor: Optional[GMMScorer] = None
    target: Optional[GMMScorer] = None
    tau_d: float = 0.0

    def init_anchor(self, Z: np.ndarray, tau_quantile: float = 0.95,
                    Z_held_out: Optional[np.ndarray] = None) -> "DualGMM":
        """Fit the anchor on Z and set tau_d to the `tau_quantile` of d_min over
        `Z_held_out` (ID embeddings the anchor was not fit on; falls back to Z)."""
        Z = np.asarray(Z, dtype=np.float64)
        finite = np.isfinite(Z).all(axis=1)
        if not finite.all():
            logger.warning("DualGMM.init_anchor: dropping %d non-finite embedding rows",
                           int((~finite).sum()))
            Z = Z[finite]
        self.anchor = GMMScorer(self.n_components, self.reg_covar, self.seed).fit(Z)
        self.target = self.anchor.copy()
        Z_tau = Z
        if Z_held_out is not None and len(Z_held_out) > 0:
            Z_tau = np.asarray(Z_held_out, dtype=np.float64)
            Z_tau = Z_tau[np.isfinite(Z_tau).all(axis=1)]
            if len(Z_tau) == 0:
                Z_tau = Z
        in_sample = float(np.quantile(self.anchor.d_min(Z), tau_quantile))
        self.tau_d = float(np.quantile(self.anchor.d_min(Z_tau), tau_quantile))
        logger.info("DualGMM(full-dim, shared-cov): D=%d K=%d n_fit=%d tau_d(q%.2f)=%.1f "
                    "on %d held-out (in-sample %.1f)", Z.shape[1], len(self.anchor.means_),
                    len(Z), tau_quantile, self.tau_d, len(Z_tau) if Z_tau is not Z else 0, in_sample)
        return self

    def d_min(self, Z: np.ndarray, which: str = "dual") -> np.ndarray:
        Z = np.nan_to_num(np.asarray(Z, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        da = self.anchor.d_min(Z)
        if which == "anchor" or not self.dual or self.target is None:
            return np.clip(da, 0.0, self.clamp)
        return np.clip(np.minimum(da, self.target.d_min(Z)), 0.0, self.clamp)

    def ema_update(self, Z: np.ndarray):
        """Per-step EMA of the TARGET means only (cheap); covariance refreshed at resync."""
        if not self.use_ema or len(Z) < 2:
            return
        Z = np.asarray(Z, dtype=np.float64)
        t = self.target
        assign = t.assign(Z)
        a = self.ema_alpha
        for k in range(len(t.means_)):
            Zk = Z[assign == k]
            if len(Zk) == 0:
                continue
            t.means_[k] = a * t.means_[k] + (1 - a) * Zk.mean(axis=0)
        t.means_w_ = t.means_ @ t.chol_

    def resync(self, Z: np.ndarray):
        """Hard re-fit of the TARGET (means + shared covariance) on accepted roll-outs."""
        Z = np.asarray(Z, dtype=np.float64)
        if len(Z) < max(self.n_components * 2, Z.shape[1] // 4):
            logger.warning("DualGMM.resync: too few accepted roll-outs (%d); skipping.", len(Z))
            return
        try:
            self.target = GMMScorer(self.n_components, self.reg_covar, self.seed).fit(Z)
            logger.info("DualGMM: target resynced on %d accepted roll-outs", len(Z))
        except Exception as e:
            logger.warning("DualGMM.resync failed (%s); keeping previous target.", e)

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "DualGMM":
        with open(path, "rb") as f:
            return pickle.load(f)
