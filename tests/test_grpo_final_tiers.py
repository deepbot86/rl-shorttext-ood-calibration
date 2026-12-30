"""GRPO test tiers (scripts/make_grpo_final_tiers.py): the paper's tuned test runs (Tables 1-3 and 6) with only the
GRPO keys of the validated pick (09_grpo_check.md) changed, so each GRPO run pairs with its self-critical run on the
same SFT checkpoint and seed.

  pytest tests/test_grpo_final_tiers.py
"""

import os
import sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import make_grpo_final_tiers as gf  # noqa: E402
import make_grpo_tiers as g  # noqa: E402
from run_sweep import expand_specs, spec_cfg  # noqa: E402
from select_tuned import family_of  # noqa: E402

GRPO_KEYS = {"train.rl_algo", "train.ppo_epochs", "train.clip_range", "train.group_size", "train.lr"}


def _load(name):
    with open(os.path.join(ROOT, "configs", f"{name}.yaml")) as f:
        return yaml.safe_load(f)


def _cfgs(tier):
    return [spec_cfg(tier, s) for s in expand_specs(tier)]


@pytest.mark.parametrize("src,n", [("final_tier1", 120), ("final_tier_decoder_extra", 120), ("final_tier_olmo", 30),
                                   ("final_tier_massive", 120), ("final_tier_massive_olmo", 15),
                                   ("tier_peft_lora", 10), ("tier_peft_prompt", 10), ("tier_peft_prefix", 10)])
def test_each_grpo_run_is_its_self_critical_run_with_only_grpo_keys_changed(src, n):
    old = _load(src)
    new = gf.grpo_tier(old, src)
    old_by_cell = {(c.model, c.dataset, c.method, c.ft_regime, c.seed): c for c in _cfgs(old) if c.method in g.METHODS}
    cfgs = _cfgs(new)
    assert len(cfgs) == len({c.exp_id for c in cfgs}) == n
    assert not {c.exp_id for c in cfgs} & {c.exp_id for c in old_by_cell.values()}
    assert all(c.train.rl_algo == "grpo" and not c.holdout_val for c in cfgs)
    assert new["base"] == old["base"] and new["eval"] == old["eval"]
    olds = {v["name"]: v for v in old["axes"]["variants"]}
    for v in new["axes"]["variants"]:
        src_v = olds[v["name"].removeprefix("grpo-")]
        assert v["models"] == src_v["models"] and v["methods"] == src_v["methods"]
        o, b = v["overrides"], src_v["overrides"]
        assert {k for k in set(o) | set(b) if o.get(k) != b.get(k)} <= GRPO_KEYS
        method, fam = v["methods"][0], family_of(v["models"][0])
        pick = next(p for p in g.variants_a(g._choice(), method) if p["name"] == gf.PICKS[method][fam])["overrides"]
        tuned_lr = g._choice()[f"{method}/{fam}"]["overrides"]["train.lr"]
        assert o["train.lr"] == pytest.approx(b["train.lr"] * pick["train.lr"] / tuned_lr)
        assert all(o[k] == pick[k] for k in GRPO_KEYS - {"train.lr"})
    for c in cfgs:
        sc = old_by_cell[(c.model, c.dataset, c.method, c.ft_regime, c.seed)]
        assert c.peft == sc.peft and c.entropy == sc.entropy and c.distance == sc.distance
        assert c.train.init_kl_coef == sc.train.init_kl_coef and c.train.rl_epochs == sc.train.rl_epochs


def test_full_ft_grpo_runs_equal_the_validated_picks():
    tier = gf.grpo_tier(_load("final_tier1"), "final_tier1")
    choice = g._choice()
    for v in tier["axes"]["variants"]:
        method, fam = v["methods"][0], family_of(v["models"][0])
        pick = next(p for p in g.variants_a(choice, method) if p["name"] == gf.PICKS[method][fam])
        assert v["overrides"] == pick["overrides"]


def test_table6_keeps_only_entropy_rl_on_clinc150():
    cfgs = _cfgs(gf.grpo_tier(_load("tier_peft_lora"), "tier_peft_lora"))
    assert {(c.method, c.dataset, c.ft_regime) for c in cfgs} == {("entropy_rl", "clinc150", "lora")}
    assert {c.model for c in cfgs} == {"google-t5/t5-base", "gpt2"}


def test_picks_are_the_documented_stage_b_choices():
    assert gf.PICKS == {
        "entropy_rl": {"encoder_decoder": "grpo-ed-3", "decoder_only": "grpo-do-3"},
        "distance_rl": {"encoder_decoder": "grpod-ed-3", "decoder_only": "grpod-do-2"},
        "combined": {"encoder_decoder": "grpoc-ed-3", "decoder_only": "grpoc-do-0"},
    }
