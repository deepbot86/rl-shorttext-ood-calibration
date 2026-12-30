"""GRPO for DARL / Combined: G samples per prompt scored by the distance reward, the advantage
relative to the prompt's own group, a clipped-ratio update with the reference KL. The
self-critical path and every existing run id stay as they were.

  pytest tests/test_darl_grpo.py
"""

import json
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from calib.config import load_config  # noqa: E402
from test_rl_algos import _bundle, _cfg, _save_tiny_checkpoint  # noqa: E402


def _darl_cfg(sft, tmp_path, method, algo, **extra):
    cfg = _cfg(sft, tmp_path, algo)
    cfg.method, cfg.distance.n_components = method, 2
    for k, v in extra.items():
        setattr(cfg.train, k, v)
    cfg.exp_id = cfg.compute_exp_id()
    return cfg


# --------------------------------------------------------------------------- #
# config / run ids
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("method", ["distance_rl", "combined"])
def test_grpo_runs_get_their_own_run_id_and_self_critical_ids_are_unchanged(method):
    base = {"model": "gpt2", "dataset": "clinc150", "method": method, "seed": 0}
    sc = load_config(overrides={**base, "train.rl_algo": "self_critical"})
    g = load_config(overrides={**base, "train.rl_algo": "grpo"})
    assert sc.exp_id == f"gpt2__clinc150__{method}__full__s0"
    assert g.exp_id == f"gpt2__clinc150__{method}-grpo__full__s0"


@pytest.mark.parametrize("algo", ["reinforce_pp", "ppo"])
def test_distance_methods_reject_estimators_they_do_not_implement(algo):
    with pytest.raises(ValueError):
        load_config(overrides={"model": "gpt2", "dataset": "clinc150", "method": "distance_rl",
                               "train.rl_algo": algo})


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("family", ["encoder_decoder", "decoder_only"])
@pytest.mark.parametrize("method", ["distance_rl", "combined"])
def test_grpo_trains_the_policy_and_records_the_estimator(tmp_path, family, method):
    from calib.models import load_temp_value_model
    from calib.rl import run_distance_rl
    sft = _save_tiny_checkpoint(family, tmp_path / "sft")
    cfg = _darl_cfg(sft, tmp_path, method, "grpo", group_size=3, ppo_epochs=2)
    torch.manual_seed(0)
    out = run_distance_rl(cfg, sft, bundle=_bundle(), out_dir=str(tmp_path / "rl"),
                          combined=(method == "combined"), anchor_fit_size=12)
    meta = json.load(open(os.path.join(out, "rl_meta.json")))
    assert (meta["rl_algo"], meta["group_size"], meta["steps"]) == ("grpo", 3, cfg.smoke_rl_steps)
    before, _ = load_temp_value_model(sft, family=family)
    after, _ = load_temp_value_model(out, family=family)
    b, a = before.pretrained_model.state_dict(), after.pretrained_model.state_dict()
    assert all(torch.isfinite(v).all() for v in a.values() if v.is_floating_point())
    assert any(not torch.equal(b[k], a[k]) for k in a)


def test_self_critical_meta_records_the_estimator(tmp_path):
    from calib.rl import run_distance_rl
    sft = _save_tiny_checkpoint("decoder_only", tmp_path / "sft")
    cfg = _darl_cfg(sft, tmp_path, "distance_rl", "self_critical")
    out = run_distance_rl(cfg, sft, bundle=_bundle(), out_dir=str(tmp_path / "rl"), anchor_fit_size=12)
    meta = json.load(open(os.path.join(out, "rl_meta.json")))
    assert (meta["rl_algo"], meta["group_size"]) == ("self_critical", 1)


def test_grpo_advantage_is_relative_within_each_prompts_group_of_distance_rewards(tmp_path, monkeypatch):
    """Every batch is B prompts x G contiguous samples; the advantage is the group z-score of
    the distance rewards, and only sampled sequences are generated (no greedy roll-out)."""
    import calib.rl.distance_trainer as dt
    G = 3
    seen_adv, seen_rewards, greedy_calls = [], [], []
    real_adv, real_reward = dt.group_relative_advantage, dt._distance_reward

    def adv_spy(rewards, group_size, *a, **k):
        seen_adv.append((rewards.clone(), group_size))
        return real_adv(rewards, group_size, *a, **k)

    def reward_spy(d_min, H, q, is_ood, cfg, combined, tau_d):
        R = real_reward(d_min, H, q, is_ood, cfg, combined, tau_d)
        seen_rewards.append((list(is_ood), R.copy()))
        return R

    monkeypatch.setattr(dt, "group_relative_advantage", adv_spy)
    monkeypatch.setattr(dt, "_distance_reward", reward_spy)
    sft = _save_tiny_checkpoint("decoder_only", tmp_path / "sft")
    cfg = _darl_cfg(sft, tmp_path, "distance_rl", "grpo", group_size=G, ppo_epochs=1)
    from calib.models.wrappers import CausalTempValueHead
    real_generate = CausalTempValueHead.generate

    def gen_spy(self, *a, **k):
        greedy_calls.append(not k.get("do_sample", False))
        return real_generate(self, *a, **k)

    monkeypatch.setattr(CausalTempValueHead, "generate", gen_spy)
    dt.run_distance_rl(cfg, sft, bundle=_bundle(), out_dir=str(tmp_path / "rl"), anchor_fit_size=12)

    assert seen_adv and all(gs == G and r.numel() % G == 0 for r, gs in seen_adv)
    for is_ood, R in seen_rewards:
        assert len(is_ood) % G == 0
        groups = [is_ood[i:i + G] for i in range(0, len(is_ood), G)]
        assert all(len(set(gr)) == 1 for gr in groups)          # a group shares one prompt
    for (r, _), (_, R) in zip(seen_adv, seen_rewards):
        assert torch.allclose(r.cpu(), torch.tensor(R, dtype=torch.float32), atol=1e-6)
    assert greedy_calls and not any(greedy_calls)


def test_reported_method_rows_exclude_non_default_estimators_for_every_rl_method():
    import aggregate
    rows = [{"method": m, "rl_algo": a, "ft_regime": "full"}
            for m in ("entropy_rl", "distance_rl", "combined") for a in ("self_critical", "grpo", None)]
    kept = aggregate.default_estimator_rows(rows)
    assert {(r["method"], r["rl_algo"]) for r in kept} == {
        (m, a) for m in ("entropy_rl", "distance_rl", "combined") for a in ("self_critical", None)}
