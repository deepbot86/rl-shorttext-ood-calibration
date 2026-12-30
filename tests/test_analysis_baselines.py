"""The evaluation's temperature grid: the entropy scores at a grid of temperatures and the fitted global
temperature reported with every baselines run.

  pytest tests/test_analysis_baselines.py
"""

import json
import math
import os
import sys

import numpy as np
import pytest
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from calib.baselines.detectors import TS_GRID, batch_logit_scores, fit_temperature  # noqa: E402


def _tier(name):
    with open(os.path.join(ROOT, "configs", name)) as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------------------- #
# global temperature scaling
# --------------------------------------------------------------------------- #
def test_entropy_grid_is_the_masked_mean_entropy_of_logits_over_each_temperature():
    torch.manual_seed(0)
    scores = [torch.randn(3, 11) * 4 for _ in range(4)]
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.float32)
    out = batch_logit_scores(scores, mask, temperatures=TS_GRID)
    assert out["entropy_grid"].shape == (3, len(TS_GRID))
    for g in (0, 17, len(TS_GRID) - 1):
        T = float(TS_GRID[g])
        H = torch.stack([-(torch.softmax(s / T, -1) * torch.log_softmax(s / T, -1)).sum(-1) for s in scores], 1)
        expect = ((H * mask).sum(1) / mask.sum(1)).numpy()
        assert out["entropy_grid"][:, g] == pytest.approx(expect, rel=1e-4, abs=1e-5)
    # a higher temperature never lowers the entropy of the same logits
    assert (np.diff(out["entropy_grid"], axis=1) >= -1e-5).all()
    # without temperatures nothing changes for the trainers' callers
    assert "entropy_grid" not in batch_logit_scores(scores, mask)


def test_fit_temperature_picks_from_the_same_grid_the_scores_use():
    rng = np.random.RandomState(0)
    logits = rng.randn(200, 7) * 6
    labels = logits.argmax(1)
    labels[:60] = rng.randint(0, 7, 60)          # overconfident: some argmaxes are wrong
    T = fit_temperature(logits, labels)
    assert np.isclose(TS_GRID, T).any() and T > 1.0


def test_baselines_eval_reports_entropy_at_the_fitted_global_temperature(tmp_path):
    from test_rl_algos import _bundle, _cfg, _save_tiny_checkpoint
    from calib.eval import run_eval

    sft = _save_tiny_checkpoint("encoder_decoder", tmp_path / "sft")
    cfg = _cfg(sft, tmp_path, "self_critical")
    cfg.method = "baselines"
    cfg.exp_id = cfg.compute_exp_id()
    res = run_eval(cfg, checkpoint=sft, bundle=_bundle(), md_fit_size=12, mc_passes=0, write=False)
    ts = res["baselines"]["entropy_ts"]
    assert 0.0 <= ts["near"]["auroc"] <= 1.0
    assert np.isclose(TS_GRID, res["calibration"]["temperature"]).any()
