"""Sweep matrices resolve to the documented run counts and run ids (no models loaded).

  pytest tests/test_sweep_configs.py
"""

import glob
import os
import subprocess
import sys
from collections import Counter

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from calib.config import config_for_run, load_config  # noqa: E402
from calib.data.ood_pairings import pairing_names  # noqa: E402
from run_sweep import expand_specs, spec_cfg  # noqa: E402

EXPECTED_RUNS = {
    "tier1.yaml": 96,
    "tier2_peft.yaml": 36,
    "tier2b_softprompt.yaml": 12,
    "tier_decoder_extra.yaml": 96,
    "tier_olmo.yaml": 24,
    "tier_atis.yaml": 96,
    "tier_atis_olmo.yaml": 12,
    "tier3_rlalgo.yaml": 54,
    "tier_massive.yaml": 96,
    "tier_massive_olmo.yaml": 12,
}


def _tier(name):
    with open(os.path.join(ROOT, "configs", name)) as f:
        return yaml.safe_load(f)


def test_every_tier_file_is_covered():
    found = {os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "configs", "tier*.yaml"))}
    assert found == set(EXPECTED_RUNS)


@pytest.mark.parametrize("name,n_runs", sorted(EXPECTED_RUNS.items()))
def test_tier_expands_to_unique_resolvable_runs(name, n_runs):
    tier = _tier(name)
    specs = expand_specs(tier)
    assert len(specs) == n_runs
    cfgs = [spec_cfg(tier, s) for s in specs]
    assert len({c.exp_id for c in cfgs}) == n_runs
    assert {c.dataset for c in cfgs} <= set(pairing_names())


def test_tier3_is_three_estimators_times_eighteen_cells():
    tier = _tier("tier3_rlalgo.yaml")
    cfgs = [spec_cfg(tier, s) for s in expand_specs(tier)]
    assert Counter(c.train.rl_algo for c in cfgs) == {"self_critical": 18, "grpo": 18, "reinforce_pp": 18}
    assert {c.method for c in cfgs} == {"entropy_rl"}
    ids = {c.exp_id for c in cfgs}
    assert "t5-base__clinc150__entropy_rl__full__s0" in ids
    assert "qwen2.5-0.5b__banking77__entropy_rl-grpo__full__s2" in ids
    assert "gpt2__clinc150__entropy_rl-reinforce_pp__full__s1" in ids


def test_estimators_share_everything_but_the_algorithm():
    tier = _tier("tier3_rlalgo.yaml")
    by_algo = {}
    for s in expand_specs(tier):
        if (s["model"], s["dataset"], s["seed"]) == ("gpt2", "clinc150", 0):
            by_algo[s["rl_algo"]] = spec_cfg(tier, s)
    ref = by_algo["self_critical"]
    for algo in ("grpo", "reinforce_pp"):
        c = by_algo[algo]
        assert c.entropy == ref.entropy
        assert c.train.init_kl_coef == ref.train.init_kl_coef == 0.2
        assert (c.train.lr, c.train.batch_size, c.train.rl_epochs) == (1e-5, 32, 4)


def test_massive_covers_nine_models_in_108_runs():
    cfgs = []
    for name in ("tier_massive.yaml", "tier_massive_olmo.yaml"):
        tier = _tier(name)
        cfgs += [spec_cfg(tier, s) for s in expand_specs(tier)]
    assert len(cfgs) == 108
    assert len({c.model for c in cfgs}) == 9
    assert {c.dataset for c in cfgs} == {"massive_en"}


@pytest.mark.parametrize("name", ["tier1.yaml", "tier3_rlalgo.yaml"])
def test_single_run_entry_point_resolves_the_run_dir_the_sweep_expects(name):
    import argparse
    import train_eval

    tier = _tier(name)
    for spec in expand_specs(tier):
        args = argparse.Namespace(smoke=False, rl_algo=spec.get("rl_algo"),
                                  **{k: v for k, v in spec.items() if k != "rl_algo"})
        mine, theirs = train_eval.build_cfg(tier, args), spec_cfg(tier, spec)
        assert (mine.exp_id, mine.output_root, mine.train.rl_algo) == \
               (theirs.exp_id, theirs.output_root, theirs.train.rl_algo)


def test_estimator_axis_applies_to_entropy_rl_only():
    tier = {"axes": {"models": ["gpt2"], "datasets": ["clinc150"],
                     "methods": ["baselines", "entropy_rl", "distance_rl"], "ft_regimes": ["full"],
                     "rl_algos": ["self_critical", "grpo"], "seeds": [0]}}
    ids = sorted(spec_cfg(tier, s).exp_id for s in expand_specs(tier))
    assert ids == ["gpt2__clinc150__baselines__full__s0", "gpt2__clinc150__distance_rl__full__s0",
                   "gpt2__clinc150__entropy_rl-grpo__full__s0", "gpt2__clinc150__entropy_rl__full__s0"]


def test_rl_algo_override_does_not_leak_into_the_shared_base():
    base = {"train": {"rl_algo": "self_critical"}}
    cfg = config_for_run(base, model="gpt2", dataset="clinc150", method="entropy_rl", rl_algo="grpo")
    assert cfg.train.rl_algo == "grpo"
    assert base == {"train": {"rl_algo": "self_critical"}}


def test_unknown_estimator_is_rejected():
    with pytest.raises(ValueError, match="rl_algo"):
        load_config(overrides={"train.rl_algo": "a2c"})


def test_dry_run_lists_every_run_and_creates_nothing(tmp_path):
    out = tmp_path / "runs"
    res = subprocess.run(
        [sys.executable, os.path.join(ROOT, "run_sweep.py"), "--tier",
         os.path.join(ROOT, "configs", "tier3_rlalgo.yaml"), "--dry-run", "--output-root", str(out)],
        capture_output=True, text=True, cwd=str(tmp_path))
    assert res.returncode == 0, res.stderr
    assert "sweep: 54 total | 0 already complete | 54 to run" in res.stdout
    assert "dry run: 54 run(s) would be launched" in res.stdout
    assert res.stdout.count("entropy_rl-grpo__full") == 18
    assert not out.exists()
