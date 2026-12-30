"""Hyperparameter tuning: validation data comes from train only, tier variants reach the
resolved config, tuning runs stay apart from the paper's test runs, and the selection
script picks the variant with the best paired gain.

  pytest tests/test_tuning.py
"""

import argparse
import json
import os
import sys

import numpy as np
import pytest
import yaml
import torch
from datasets import Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from calib.config import config_for_run  # noqa: E402
from calib.data import TaskBundle, holdout_split, load_bundle  # noqa: E402
from calib.data import loaders  # noqa: E402
from calib.models.embeddings import select_space  # noqa: E402
from calib.train.sft import sft_checkpoint_path  # noqa: E402


def _rows(prefix, n_classes, per_class, is_ood):
    """Rows sorted by class, as the hub stores the train splits, each text unique."""
    return [{"text": f"{prefix} {c} {i}", "target": "oos" if is_ood else f"c{c}",
             "label": -1 if is_ood else c, "is_ood": is_ood}
            for c in range(n_classes) for i in range(per_class)]


def _toy_sources(monkeypatch):
    """Route load_bundle's dataset loading to in-memory splits with recognisable texts."""
    splits = {
        "id": {"train": Dataset.from_list(_rows("idtrain", 20, 50, False)),
               "test": Dataset.from_list(_rows("idTEST", 20, 5, False))},
        "near": {"train": Dataset.from_list(_rows("oodtrain", 1, 400, True)),
                 "test": Dataset.from_list(_rows("oodTEST", 1, 50, True))},
        "far": {"test": Dataset.from_list(_rows("farTEST", 1, 50, True))},
    }
    pairing = {"id": {"dataset": "id"}, "near_ood": {"dataset": "near"},
               "far_ood": [{"dataset": "far"}]}
    monkeypatch.setattr(loaders, "get_pairing", lambda name: pairing)
    monkeypatch.setattr(loaders, "_load_source",
                        lambda spec, *a, **k: (splits[spec["dataset"]], [f"c{c}" for c in range(20)]))
    return splits


# --------------------------------------------------------------------------- #
# validation split
# --------------------------------------------------------------------------- #
def test_validation_bundle_is_carved_from_train_and_never_reads_a_test_split(monkeypatch):
    splits = _toy_sources(monkeypatch)
    b = load_bundle("toy", "unused", seed=0, holdout_val=True, val_size=150)

    train_id, train_ood = set(splits["id"]["train"]["text"]), set(splits["near"]["train"]["text"])
    id_val, id_tr = set(b.id_test["text"]), set(b.id_train["text"])
    near_val, ood_tr = set(b.near_ood_test["text"]), set(b.ood_train["text"])

    assert len(id_val) == 150 and len(near_val) == 150
    assert id_val <= train_id and not (id_val & id_tr) and (id_val | id_tr) == train_id
    assert near_val <= train_ood and not (near_val & ood_tr) and (near_val | ood_tr) == train_ood
    assert b.far_ood_test is None
    everything = id_val | id_tr | near_val | ood_tr
    assert not any("TEST" in t for t in everything)


def test_without_holdout_the_test_splits_are_evaluated(monkeypatch):
    splits = _toy_sources(monkeypatch)
    b = load_bundle("toy", "unused", seed=0)
    assert b.id_test["text"] == splits["id"]["test"]["text"]
    assert len(b.id_train) == len(splits["id"]["train"])
    assert len(b.far_ood_test) == 50


def test_validation_split_spans_the_classes_and_depends_only_on_the_seed():
    bundle = TaskBundle(name="toy", id_train=Dataset.from_list(_rows("t", 20, 50, False)),
                        id_test=None, ood_train=Dataset.from_list(_rows("o", 1, 400, True)),
                        near_ood_test=None, far_ood_test=None)
    a, a2, b = (holdout_split(bundle, 100, s) for s in (0, 0, 1))
    assert len({r["label"] for r in a.id_test}) >= 15          # not the first 2 classes
    assert a.id_test["text"] == a2.id_test["text"]
    assert a.id_test["text"] != b.id_test["text"]


def test_validation_split_never_takes_more_than_its_share_of_a_pool():
    bundle = TaskBundle(name="toy", id_train=Dataset.from_list(_rows("t", 2, 50, False)),
                        id_test=None, ood_train=Dataset.from_list(_rows("o", 1, 40, True)),
                        near_ood_test=None, far_ood_test=None)
    held = holdout_split(bundle, 600, 0)
    assert len(held.id_test) == int(100 * loaders.ID_VAL_MAX_FRACTION)
    assert len(held.near_ood_test) == int(40 * loaders.OOD_VAL_MAX_FRACTION)
    assert len(held.id_train) == 100 - len(held.id_test)


def test_a_pool_too_small_to_hold_out_from_is_refused():
    bundle = TaskBundle(name="toy", id_train=Dataset.from_list(_rows("t", 1, 3, False)),
                        id_test=None, ood_train=None, near_ood_test=None, far_ood_test=None)
    with pytest.raises(ValueError, match="too small"):
        holdout_split(bundle, 600, 0)


def test_a_validation_run_has_its_own_run_id_and_fine_tuned_checkpoint(tmp_path):
    kw = dict(model="gpt2", dataset="clinc150", method="distance_rl", seed=0)
    base = {"output_root": str(tmp_path), "sft_cache_root": str(tmp_path / "sft")}
    test_run = config_for_run(base, **kw)
    val_run = config_for_run({**base, "holdout_val": True}, **kw)
    assert val_run.exp_id.startswith("val__") and val_run.run_dir != test_run.run_dir
    assert sft_checkpoint_path(val_run) != sft_checkpoint_path(test_run)


# --------------------------------------------------------------------------- #
# tier variants
# --------------------------------------------------------------------------- #
TIER = {
    "axes": {"models": ["gpt2"], "datasets": ["clinc150", "banking77"],
             "methods": ["distance_rl", "entropy_rl"], "ft_regimes": ["full"], "seeds": [0, 1],
             "variants": [
                 {"name": "default", "overrides": {}},
                 {"name": "ld2", "methods": ["distance_rl"], "overrides": {"distance.lambda_d": 2.0}},
                 {"name": "lc2", "methods": ["entropy_rl"], "overrides": {"entropy.lambda_c": 2.0}},
             ]},
    "base": {"holdout_val": True, "distance": {"lambda_d": 0.5}, "entropy": {"lambda_c": 1.0}},
}


def test_variants_expand_per_method_and_reach_the_resolved_config():
    from run_sweep import expand_specs, spec_cfg

    specs = expand_specs(TIER)
    # 2 datasets x 2 seeds x (distance: default+ld2, entropy: default+lc2)
    assert len(specs) == 2 * 2 * 4
    cfgs = [spec_cfg(TIER, s) for s in specs]
    assert len({c.exp_id for c in cfgs}) == len(cfgs)
    by = {(c.method, c.variant): c for c in cfgs}
    assert by[("distance_rl", "ld2")].distance.lambda_d == 2.0
    assert by[("distance_rl", "default")].distance.lambda_d == 0.5
    assert by[("entropy_rl", "lc2")].entropy.lambda_c == 2.0
    assert ("entropy_rl", "ld2") not in by and ("distance_rl", "lc2") not in by
    assert all("__v-" in c.exp_id and c.holdout_val for c in cfgs)


def test_a_variant_with_an_unknown_key_or_bad_value_is_rejected():
    from run_sweep import spec_cfg

    spec = {"model": "gpt2", "dataset": "clinc150", "method": "distance_rl",
            "ft_regime": "full", "seed": 0, "variant": "bad"}
    for overrides, err in [({"distance.lamda_d": 1.0}, KeyError),
                           ({"distance.embed_space": "encoder"}, ValueError),
                           ({"distance.embed_space": "middle"}, ValueError),
                           ({"distance.score_gmm": "target"}, ValueError)]:
        tier = {"axes": {**TIER["axes"], "variants": [{"name": "bad", "overrides": overrides}]},
                "base": {}}
        with pytest.raises(err):
            spec_cfg(tier, spec)


def test_single_run_entry_point_resolves_the_same_config_as_the_sweep(tmp_path, monkeypatch):
    import subprocess

    import run_sweep
    from train_eval import build_cfg

    spec = [s for s in run_sweep.expand_specs(TIER) if s.get("variant") == "ld2"][0]
    args = argparse.Namespace(model=spec["model"], dataset=spec["dataset"], method=spec["method"],
                              ft_regime=spec["ft_regime"], seed=spec["seed"], rl_algo=None,
                              smoke=False, variant="ld2")
    assert build_cfg(TIER, args) == run_sweep.spec_cfg(TIER, spec)

    seen = {}
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: seen.setdefault("cmd", cmd))
    run_sweep.launch("tier.yaml", spec, 0, tmp_path / "run", False, {})
    cmd = seen["cmd"]
    assert cmd[cmd.index("--variant") + 1] == "ld2"


# --------------------------------------------------------------------------- #
# embedding space and DARL score
# --------------------------------------------------------------------------- #
def test_embedding_space_selects_the_input_half_the_label_half_or_both():
    ze, zd = np.ones((3, 4)), np.zeros((3, 2))
    assert select_space(ze, zd, "encoder") is ze and select_space(ze, zd, "decoder") is zd
    assert select_space(ze, zd, "concat").shape == (3, 6)
    assert tuple(select_space(torch.ones(3, 4), torch.zeros(3, 2), "concat").shape) == (3, 6)
    with pytest.raises(ValueError):
        select_space(ze, zd, "middle")


@pytest.mark.parametrize("space,score", [("concat", "dual"), ("decoder", "anchor")])
def test_distance_run_trains_and_evaluates_in_the_configured_space(space, score, tmp_path):
    """The mixture is fit and scored in the same space, so the run completes and the
    evaluation reports the DARL score."""
    from test_rl_algos import _bundle, _cfg, _save_tiny_checkpoint

    from calib.eval import run_eval
    from calib.rl import run_distance_rl
    from calib.train import run_sft

    base = _save_tiny_checkpoint("decoder_only", tmp_path / "base")
    cfg = _cfg(base, tmp_path, "self_critical")
    cfg.method, cfg.sft_cache_root = "distance_rl", str(tmp_path / "sft_cache")
    cfg.distance.n_components, cfg.distance.embed_space, cfg.distance.score_gmm = 2, space, score
    cfg.exp_id = cfg.compute_exp_id()
    bundle = _bundle()
    ckpt = run_distance_rl(cfg, run_sft(cfg, bundle=bundle), bundle=bundle, combined=False)
    from calib.rl.gmm import DualGMM
    hidden = 32                                  # d_model of the tiny checkpoint, per half
    dim = DualGMM.load(os.path.join(ckpt, "dual_gmm.pkl")).anchor.means_.shape[1]
    assert dim == (2 * hidden if space == "concat" else hidden)
    res = run_eval(cfg, checkpoint=ckpt, bundle=bundle, md_fit_size=12, mc_passes=0, write=False)
    assert res["ood_primary_score"] == "darl_dmin"
    assert 0.0 <= res["ood"]["auroc"] <= 1.0


# --------------------------------------------------------------------------- #
# aggregation and selection
# --------------------------------------------------------------------------- #
def _write(root, name, method, near, variant="", holdout=False, model="gpt2", dataset="clinc150", seed=0):
    d = root / name
    d.mkdir()
    (d / "results.json").write_text(json.dumps({
        "model": model, "dataset": dataset, "method": method, "seed": seed,
        "ft_regime": "full", "ood_primary_score": "darl_dmin", "ood": {"auroc": near},
        "config": {"variant": variant, "holdout_val": holdout}}))


def test_tuning_runs_are_kept_out_of_the_paper_rows(tmp_path, capsys):
    import aggregate

    _write(tmp_path, "test", "distance_rl", 0.80)
    _write(tmp_path, "valdef", "distance_rl", 0.70, variant="default", holdout=True)
    _write(tmp_path, "valx", "distance_rl", 0.75, variant="x", holdout=True)
    rows = aggregate.load_rows(str(tmp_path))
    assert sorted((r["variant"], r["holdout_val"]) for r in rows) == [
        ("", False), ("default", True), ("x", True)]

    sys.argv = ["aggregate.py", "--runs", str(tmp_path)]
    aggregate.main()
    out = capsys.readouterr().out
    assert "validation near-OOD AUROC by variant" in out
    paper = out.split("near-OOD AUROC | dataset=clinc150")[1]
    assert "0.800" in paper and "0.750" not in paper and "0.700" not in paper


def test_selection_ranks_variants_by_paired_gain_over_default_on_every_cell(tmp_path):
    import select_tuned

    cells = [("gpt2", "clinc150"), ("gpt2", "banking77"), ("Qwen/Qwen2.5-0.5B", "clinc150")]
    gains = {"default": [0, 0, 0], "good": [0.02, 0.03, 0.01], "spiky": [0.20, -0.05, -0.05],
             "partial": [0.10, 0.10]}           # missing a cell -> not eligible
    for v, gs in gains.items():
        for (m, d), g in zip(cells, gs):
            _write(tmp_path, f"{v}_{m.split('/')[-1]}_{d}", "distance_rl", 0.70 + g,
                   variant=v, holdout=True, model=m, dataset=d)
    ranked = select_tuned.rank(select_tuned.load(str(tmp_path)), method="distance_rl", family="decoder_only")
    names = [r["variant"] for r in ranked]
    assert names[0] == "good" and "partial" not in names
    good = ranked[0]
    assert good["n_cells"] == 3 and good["wins"] == 3
    assert abs(good["mean_gain"] - 0.02) < 1e-9


# --------------------------------------------------------------------------- #
# splitting one tier over several jobs
# --------------------------------------------------------------------------- #
def test_shards_partition_the_runs_and_keep_each_fine_tuning_group_together():
    import yaml

    from run_sweep import expand_specs, shard_specs

    with open(os.path.join(ROOT, "configs", "tune_stage1.yaml")) as f:
        specs = expand_specs(yaml.safe_load(f))
    shards = [shard_specs(specs, i, 3) for i in range(3)]
    key = lambda s: tuple(sorted(s.items()))
    assert sorted(key(s) for sh in shards for s in sh) == sorted(key(s) for s in specs)
    groups = [{(s["model"], s["dataset"], s["seed"]) for s in sh} for sh in shards]
    assert not (groups[0] & groups[1]) and not (groups[0] & groups[2]) and not (groups[1] & groups[2])
    assert max(map(len, shards)) - min(map(len, shards)) <= 53       # at most one group apart
    with pytest.raises(SystemExit):
        shard_specs(specs, 3, 3)


def test_dedupe_keeps_one_run_per_configuration_at_its_lowest_seed():
    from run_sweep import dedupe_seeds, expand_specs

    specs = expand_specs(TIER)
    kept = dedupe_seeds(specs)
    assert len(kept) == len(specs) // 2 and {s["seed"] for s in kept} == {0}


def test_selection_ignores_nan_scores_and_never_picks_a_variant_that_does_not_beat_default(tmp_path):
    import select_tuned

    cells = [("gpt2", "clinc150"), ("gpt2", "banking77")]
    for v, gs in {"default": [0, 0], "worse": [-0.01, -0.02], "same": [0, 0],
                  "better": [0.01, 0.02]}.items():
        for (m, d), g in zip(cells, gs):
            _write(tmp_path, f"{v}_{d}", "distance_rl", 0.70 + g, variant=v, holdout=True,
                   model=m, dataset=d)
    _write(tmp_path, "nan_c", "distance_rl", float("nan"), variant="nan", holdout=True,
           dataset="clinc150")
    _write(tmp_path, "nan_b", "distance_rl", float("nan"), variant="nan", holdout=True,
           dataset="banking77")
    ranked = select_tuned.rank(select_tuned.load(str(tmp_path)), "distance_rl", "decoder_only")
    assert "nan" not in [r["variant"] for r in ranked]
    assert select_tuned.pick(ranked, top=3) == ["better"]


def test_the_input_half_of_the_embedding_is_refused_only_where_it_carries_no_signal():
    kw = dict(model="gpt2", dataset="clinc150", seed=0)
    for method in ("distance_rl", "combined"):
        with pytest.raises(ValueError, match="no distance"):
            config_for_run({"distance": {"embed_space": "encoder"}}, method=method, **kw)
    cfg = config_for_run({"distance": {"embed_space": "encoder"}}, method="baselines", **kw)
    assert cfg.distance.embed_space == "encoder"


# --------------------------------------------------------------------------- #
# guided stage 2 and the final tuned tiers
# --------------------------------------------------------------------------- #
def test_variants_can_be_restricted_to_models_and_a_null_name_is_the_untuned_run():
    from run_sweep import expand_specs, spec_cfg

    tier = {"axes": {"models": ["facebook/bart-base", "gpt2"], "datasets": ["clinc150"],
                     "methods": ["baselines", "distance_rl"], "ft_regimes": ["full"], "seeds": [0],
                     "variants": [{"name": None, "methods": ["baselines"]},
                                  {"name": "tuned-d-ed", "methods": ["distance_rl"],
                                   "models": ["facebook/bart-base"], "overrides": {"distance.lambda_d": 2.0}},
                                  {"name": "tuned-d-do", "methods": ["distance_rl"],
                                   "models": ["gpt2"], "overrides": {"distance.lambda_d": 0.25}}]},
            "base": {}}
    cfgs = {(c.model, c.method): c for c in (spec_cfg(tier, s) for s in expand_specs(tier))}
    assert len(cfgs) == 4
    assert cfgs[("facebook/bart-base", "distance_rl")].distance.lambda_d == 2.0
    assert cfgs[("gpt2", "distance_rl")].distance.lambda_d == 0.25
    plain = config_for_run({}, model="gpt2", dataset="clinc150", method="baselines", seed=0)
    assert cfgs[("gpt2", "baselines")].exp_id == plain.exp_id


def test_tuned_tables_report_the_tuned_rl_runs_next_to_the_untuned_baselines(tmp_path):
    import aggregate

    _write(tmp_path, "bl", "baselines", 0.70)
    _write(tmp_path, "darl", "distance_rl", 0.75)
    _write(tmp_path, "darl_tuned", "distance_rl", 0.80, variant="tuned-distance_rl-do")
    rows = aggregate.load_rows(str(tmp_path))
    tuned = [r for r in rows if aggregate._reported(r, "tuned")]
    untuned = [r for r in rows if aggregate._reported(r, "")]
    assert sorted((r["method"], r["near"]) for r in tuned) == [("baselines", 0.70), ("distance_rl", 0.80)]
    assert sorted((r["method"], r["near"]) for r in untuned) == [("baselines", 0.70), ("distance_rl", 0.75)]


def test_final_tiers_tune_each_family_on_five_seeds_and_reuse_the_baseline_runs():
    import yaml

    import make_final_tiers
    from run_sweep import expand_specs, spec_cfg

    with open(os.path.join(ROOT, "configs", "tier1.yaml")) as f:
        paper = yaml.safe_load(f)
    choice = {(m, fam): {"overrides": {"train.lr": 2.0e-5} if fam == "decoder_only" else {}}
              for m in make_final_tiers.RL_METHODS for fam in make_final_tiers.FAMILY_TAG}
    final = make_final_tiers.final_tier(paper, choice)
    specs = expand_specs(final)
    assert len(specs) == 96 // 3 * 5
    paper_ids = {spec_cfg(paper, s).exp_id for s in expand_specs(paper)}
    for s in specs:
        c = spec_cfg(final, s)
        if c.method == "baselines":
            assert not c.variant and (c.seed > 2 or c.exp_id in paper_ids)
        else:
            fam = "ed" if c.model in ("facebook/bart-base", "google-t5/t5-base") else "do"
            assert c.variant == f"tuned-{c.method}-{fam}"
            assert c.train.lr == (2.0e-5 if fam == "do" else paper["base"]["train"]["lr"])
        assert not c.holdout_val


def test_final_choice_ignores_methods_the_given_tiers_did_not_search(tmp_path):
    """Runs of other methods can share the runs dir; choosing finals for the given tiers must
    not pick (or need the variants of) a method those tiers never searched."""
    import make_final_tiers
    import select_tuned

    _write(tmp_path, "rl_def", "distance_rl", 0.70, variant="default", holdout=True)
    _write(tmp_path, "rl_x", "distance_rl", 0.75, variant="x", holdout=True)
    _write(tmp_path, "other_def", "entropy_rl", 0.70, variant="default", holdout=True)
    _write(tmp_path, "other_y", "entropy_rl", 0.80, variant="e16", holdout=True)
    by_name = {"default": {"overrides": {}}, "x": {"overrides": {"distance.margin": 2.0}}}
    c = make_final_tiers.choose(select_tuned.load(str(tmp_path)), by_name, ["distance_rl"])
    assert set(c) == {("distance_rl", "encoder_decoder"), ("distance_rl", "decoder_only")}
    assert c[("distance_rl", "decoder_only")]["variant"] == "x"


def test_final_choice_falls_back_to_the_untuned_setting_when_nothing_beats_default(tmp_path):
    import make_final_tiers
    import select_tuned

    for v, g in {"default": 0.0, "worse": -0.02}.items():
        for d in ("clinc150", "banking77"):
            _write(tmp_path, f"{v}_{d}", "distance_rl", 0.7 + g, variant=v, holdout=True, dataset=d)
    by_name = {"default": {"name": "default", "overrides": {}},
               "worse": {"name": "worse", "overrides": {"distance.lambda_d": 2.0}}}
    c = make_final_tiers.choose(select_tuned.load(str(tmp_path)), by_name)
    assert c[("distance_rl", "decoder_only")]["variant"] == "default"
    assert c[("distance_rl", "decoder_only")]["overrides"] == {}


def test_picks_skip_variants_that_differ_from_a_better_one_only_in_h0():
    """entropy.h0 cancels out of the self-critical advantage: e15 and its h0-only copies
    score identically, so taking all three would confirm one setting three times."""
    import select_tuned

    base = {"entropy.lambda_e": 1.0, "train.lr": 2.0e-5}
    by_name = {"default": {"overrides": {}},
               "e15": {"overrides": {**base, "entropy.h0": 2.0}},
               "te02": {"overrides": {**base, "entropy.h0": 3.0}},
               "te04": {"overrides": {**base, "entropy.h0": 1.0}},
               "h0only": {"overrides": {"entropy.h0": 3.0}},
               "te06": {"overrides": {**base, "entropy.lambda_q": 0.5}},
               "te07": {"overrides": {**base, "train.lr": 1.0e-5}}}
    ranked = [{"variant": v, "inert": False, "lcb": l} for v, l in
              [("e15", .02), ("te02", .02), ("te04", .02), ("h0only", .015), ("te06", .019),
               ("default", 0.0), ("te07", .018)]]
    assert select_tuned.pick(ranked, top=3, variants_by_name=by_name) == ["e15", "te06", "te07"]
    assert select_tuned.pick(ranked, top=3) == ["e15", "te02", "te04"]


def test_confirm_tier_carries_only_the_methods_with_picks():
    import select_tuned

    src = {"axes": {"models": ["gpt2"], "datasets": ["clinc150"], "seeds": [0],
                    "methods": ["baselines", "distance_rl", "entropy_rl"],
                    "variants": [{"name": "default", "overrides": {}},
                                 {"name": "d1", "methods": ["distance_rl"], "overrides": {"distance.margin": 2.0}},
                                 {"name": "bl-decoder", "methods": ["baselines"],
                                  "overrides": {"distance.embed_space": "decoder"}}]}}
    t = select_tuned.emit_tier(src, {("distance_rl", "decoder_only"): ["d1"],
                                     ("entropy_rl", "decoder_only"): []}, seeds=[1, 2])
    assert t["axes"]["methods"] == ["distance_rl", "entropy_rl"]
    assert [v["name"] for v in t["axes"]["variants"]] == ["default", "d1"]
    assert select_tuned.is_baseline("bl:mc_dropout") and select_tuned.is_baseline("baselines")


def test_stage2_proposals_are_new_settings_from_the_search_space_for_one_family(tmp_path):
    pytest.importorskip("optuna")
    import yaml

    import make_tune_tiers
    import propose_stage2
    from run_sweep import expand_specs, spec_cfg

    with open(os.path.join(ROOT, "configs", "tune_stage1.yaml")) as f:
        stage1 = yaml.safe_load(f)
    rng = np.random.RandomState(0)
    for v in stage1["axes"]["variants"]:
        if v["name"] != "default" and v.get("methods") != ["distance_rl"]:
            continue
        for m in ("gpt2", "Qwen/Qwen2.5-0.5B"):
            for d in ("clinc150", "banking77"):
                _write(tmp_path, f"{v['name']}_{m.split('/')[-1]}_{d}", "distance_rl",
                       0.7 + (0 if v["name"] == "default" else rng.uniform(-0.02, 0.03)),
                       variant=v["name"], holdout=True, model=m, dataset=d)
    import select_tuned
    tier = propose_stage2.build_stage2(stage1, select_tuned.load(str(tmp_path)), n=4)
    new = [v for v in tier["axes"]["variants"] if v["name"] != "default"]
    assert len(new) == 4 and all(v["methods"] == ["distance_rl"] for v in new)
    assert all(set(v["models"]) == {"gpt2", "Qwen/Qwen2.5-0.5B", "facebook/opt-350m"} for v in new)
    tried = {tuple(sorted((v.get("overrides") or {}).items())) for v in stage1["axes"]["variants"]}
    space = make_tune_tiers.SPACES["distance_rl"]
    for v in new:
        assert tuple(sorted(v["overrides"].items())) not in tried
        assert all(v["overrides"][k] in space[k] for k in space)
    cfgs = [spec_cfg(tier, s) for s in expand_specs(tier)]
    assert all(c.holdout_val for c in cfgs)


# --------------------------------------------------------------------------- #
# offline runs: every hub-id lookup must use the run's cache_dir
# --------------------------------------------------------------------------- #
def test_fine_tuning_resolves_the_model_family_from_the_runs_cache_dir(tmp_path, monkeypatch):
    """With HF_HUB_OFFLINE=1 a hub id resolves only under the cache_dir the sweep
    pre-downloaded into; without it, AutoConfig looks under $HF_HOME/hub and fails."""
    import calib.train.sft as sft

    seen = {}

    class Stop(Exception):
        pass

    def fake(name, cache_dir=None):
        seen.update(name=name, cache_dir=cache_dir)
        raise Stop

    monkeypatch.setattr(sft, "detect_family", fake)
    cfg = config_for_run({"cache_dir": str(tmp_path / "cache"), "sft_cache_root": str(tmp_path / "sft")},
                         model="gpt2", dataset="clinc150", method="baselines", seed=0)
    bundle = TaskBundle(name="toy", id_train=Dataset.from_list(_rows("t", 2, 5, False)), id_test=None,
                        ood_train=None, near_ood_test=None, far_ood_test=None)
    with pytest.raises(Stop):
        sft.run_sft(cfg, bundle=bundle)
    assert seen == {"name": "gpt2", "cache_dir": str(tmp_path / "cache")}
