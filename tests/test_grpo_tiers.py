"""The GRPO check (scripts/make_grpo_tiers.py) must change only GRPO keys of the tuned Entropy-RL setting,
compare against the tuned self-critical runs seed for seed, and apply the pre-registered rule.

  pytest tests/test_grpo_tiers.py
"""

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import make_grpo_tiers as g  # noqa: E402
from run_sweep import expand_specs, spec_cfg  # noqa: E402
from select_tuned import family_of  # noqa: E402


def test_stage_a_is_tuned_entropy_rl_with_only_grpo_keys_changed():
    choice = g._choice()
    tier = g._tier(g.variants_a(choice), [0])
    cfgs = [spec_cfg(tier, s) for s in expand_specs(tier)]
    assert len(cfgs) == len({c.exp_id for c in cfgs}) == 60
    assert all(c.holdout_val and c.seed == 0 and c.train.rl_algo == "grpo" for c in cfgs)
    assert all("__entropy_rl-grpo__" in c.exp_id for c in cfgs)
    for v in tier["axes"]["variants"]:
        fam = family_of(v["models"][0])
        assert all(family_of(m) == fam for m in v["models"])
        tuned = choice[f"entropy_rl/{fam}"]["overrides"]
        o = v["overrides"]
        assert {k: x for k, x in o.items() if k not in ("train.lr", "train.group_size") and k not in g.GRPO_FIXED} \
            == {k: x for k, x in tuned.items() if k != "train.lr"}
        assert o["train.lr"] / tuned["train.lr"] in g.LR_SCALES and o["train.group_size"] in g.GROUP_SIZES
    by_model = {}
    for c in cfgs:
        by_model.setdefault(c.model, set()).add((c.train.group_size, c.train.lr))
    assert all(len(v) == 4 for v in by_model.values())


def _rows(gain, acc_change, variant_of=lambda fam: f"grpo-{fam}-0", seeds=(0, 1, 2)):
    choice = g._choice()
    rows = []
    for m in g.MODELS:
        fam = g.FAMILY_TAG[family_of(m)]
        for ds in g.DATASETS:
            for s in seeds:
                base = 0.80 + 0.01 * s
                rows.append({"model": m, "dataset": ds, "seed": s, "variant": g._sc_name(choice, m),
                             "rl_algo": "self_critical", "near": base, "acc": 0.90})
                for i in range(4):
                    bonus = gain(m, ds, s) if f"grpo-{fam}-{i}" == variant_of(fam) else -0.05
                    rows.append({"model": m, "dataset": ds, "seed": s, "variant": f"grpo-{fam}-{i}",
                                 "rl_algo": "grpo", "near": base + bonus, "acc": 0.90 + acc_change})
    return rows


def test_stage_b_picks_the_variant_with_the_best_paired_gain_per_family():
    rows = _rows(lambda m, ds, s: 0.02, 0.0, variant_of=lambda fam: "grpo-ed-3" if fam == "ed" else "grpo-do-1")
    assert g.pick_b(rows, g._choice()) == {"encoder_decoder": "grpo-ed-3", "decoder_only": "grpo-do-1"}


@pytest.mark.parametrize("gain,acc,expect", [
    (lambda m, ds, s: 0.02, 0.0, True),
    (lambda m, ds, s: 0.005, 0.0, False),                  # below +0.01
    (lambda m, ds, s: 0.02, -0.02, False),                 # loses 2 accuracy points
    (lambda m, ds, s: 0.15 if ds == "banking77" and m == "gpt2" else -0.002, 0.0, False),  # one cell
])
def test_decision_rule(gain, acc, expect):
    choice = g._choice()
    rows = _rows(gain, acc)
    picks = g.pick_b(rows, choice)
    res = g.decide(rows, choice, picks)
    assert res["n_cells"] == 15 and all(n == 3 for _, _, n in res["cells"].values())
    assert res["pass"] is expect


def test_rows_from_other_seeds_or_methods_do_not_enter_the_comparison():
    choice = g._choice()
    rows = _rows(lambda m, ds, s: 0.02, 0.0)
    rows.append({"model": "gpt2", "dataset": "clinc150", "seed": 0, "variant": "e15",
                 "rl_algo": "self_critical", "near": 0.0, "acc": 0.0})        # a different SC variant
    res = g.decide(rows, choice, g.pick_b(rows, choice))
    assert res["mean_gain"] == pytest.approx(0.02)


@pytest.mark.parametrize("method,prefix", [("distance_rl", "grpod"), ("combined", "grpoc")])
def test_distance_method_screens_change_only_grpo_keys_of_their_own_tuned_setting(method, prefix):
    choice = g._choice()
    tier = g._tier(g.variants_a(choice, method), [0], method)
    cfgs = [spec_cfg(tier, s) for s in expand_specs(tier)]
    assert len(cfgs) == len({c.exp_id for c in cfgs}) == 60
    assert all(c.method == method and c.train.rl_algo == "grpo" and f"__{method}-grpo__" in c.exp_id
               and c.holdout_val for c in cfgs)
    for v in tier["axes"]["variants"]:
        assert v["name"].startswith(prefix + "-") and v["methods"] == [method]
        tuned = choice[f"{method}/{family_of(v['models'][0])}"]["overrides"]
        o = v["overrides"]
        assert {k: x for k, x in o.items() if k not in ("train.lr", "train.group_size") and k not in g.GRPO_FIXED} \
            == {k: x for k, x in tuned.items() if k != "train.lr"}


def test_distance_method_decision_pairs_with_its_own_self_critical_variant():
    choice = g._choice()
    rows = []
    for m in g.MODELS:
        tag = g.FAMILY_TAG[family_of(m)]
        for ds in g.DATASETS:
            for s in (0, 1, 2):
                rows.append({"model": m, "dataset": ds, "seed": s, "variant": g._sc_name(choice, m, "distance_rl"),
                             "rl_algo": "self_critical", "near": 0.80, "acc": 0.90})
                rows.append({"model": m, "dataset": ds, "seed": s, "variant": g._sc_name(choice, m, "entropy_rl"),
                             "rl_algo": "self_critical", "near": 0.99, "acc": 0.90})   # another method's pick
                for i in range(4):
                    rows.append({"model": m, "dataset": ds, "seed": s, "variant": f"grpod-{tag}-{i}",
                                 "rl_algo": "grpo", "near": 0.82 if i == 2 else 0.70, "acc": 0.90})
    picks = g.pick_b(rows, choice, "distance_rl")
    assert picks == {"encoder_decoder": "grpod-ed-2", "decoder_only": "grpod-do-2"}
    res = g.decide(rows, choice, picks, "distance_rl")
    assert res["mean_gain"] == pytest.approx(0.02) and res["pass"]
