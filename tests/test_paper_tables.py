"""Paper tables (scripts/paper_tables.py): each RL row must come from exactly the tuned runs of the chosen estimator
(self-critical `tuned-*` or GRPO `grpo-tuned-*`), never a mix within one method, and the detectors from the untuned
baselines runs.

  pytest tests/test_paper_tables.py
"""

import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import paper_tables as pt  # noqa: E402

SC_AUROC = {"entropy_rl": 0.80, "distance_rl": 0.81, "combined": 0.82}
GRPO_AUROC = {"entropy_rl": 0.90, "distance_rl": 0.91, "combined": 0.70}


def _write(root, name, model, dataset, method, seed, variant, rl_algo, auroc, regime="full", extra=None):
    d = root / name
    d.mkdir(parents=True)
    r = {"model": model, "dataset": dataset, "method": method, "seed": seed, "ft_regime": regime,
         "rl_algo": rl_algo, "config": {"variant": variant, "train": {"rl_algo": rl_algo or "self_critical"}},
         "ood": {"auroc": auroc}, "ood_far": {"auroc": 0.99}, "calibration": {"ece": 0.05},
         "quality": {"accuracy": 0.9}, "selective": {"aurc": 0.02}, "trainable_pct": 100.0,
         "diagnostics": {"id_entropy_mean": 0.1, "ood_entropy_mean": 0.5},
         "baselines": {k: {"near": {"auroc": 0.75}} for k, _ in pt.DETECTORS}}
    r.update(extra or {})
    (d / "results.json").write_text(json.dumps(r))


@pytest.fixture
def runs(tmp_path):
    for model, tag in (("facebook/bart-base", "ed"), ("gpt2", "do")):
        for seed in (0, 1, 2):
            _write(tmp_path, f"{model}-bl-{seed}".replace("/", "_"), model, "banking77", "baselines", seed, "", None, 0.75)
            for meth in dict(pt.RL):
                _write(tmp_path, f"{model}-{meth}-sc-{seed}".replace("/", "_"), model, "banking77", meth, seed,
                       f"tuned-{meth}-{tag}", "self_critical", SC_AUROC[meth] + 0.001 * seed)
                _write(tmp_path, f"{model}-{meth}-grpo-{seed}".replace("/", "_"), model, "banking77", meth, seed,
                       f"grpo-tuned-{meth}-{tag}", "grpo", GRPO_AUROC[meth] + 0.001 * seed)
                _write(tmp_path, f"{model}-{meth}-wrongtag-{seed}".replace("/", "_"), model, "banking77", meth, seed,
                       f"grpo-tuned-{meth}-{'do' if tag == 'ed' else 'ed'}", "grpo", 0.10)
    return tmp_path


def _mean(cell, key):
    vals = [v for _, v in cell[("auroc", key)]]
    return sum(vals) / len(vals), len(vals)


@pytest.mark.parametrize("estimator,expect", [
    ("sc", SC_AUROC),
    ("grpo", GRPO_AUROC),
    ("mixed", {"entropy_rl": GRPO_AUROC["entropy_rl"], "distance_rl": GRPO_AUROC["distance_rl"],
               "combined": SC_AUROC["combined"]}),
])
def test_each_rl_row_uses_only_the_chosen_estimators_tuned_runs(runs, estimator, expect):
    data = pt.load([str(runs)], estimator)
    for model in ("facebook/bart-base", "gpt2"):
        cell = data[(model, "banking77")]
        for meth, want in expect.items():
            m, n = _mean(cell, meth)
            assert n == 3 and m == pytest.approx(want + 0.001)
        assert _mean(cell, "msp_ood") == (pytest.approx(0.75), 3)


def test_default_estimator_is_self_critical(runs):
    assert pt.load([str(runs)]) == pt.load([str(runs)], "sc")


def test_tuned_algo_table_pairs_self_critical_and_grpo_per_method(runs):
    tuned = pt.load_tuned_algos([str(runs)])
    for meth in dict(pt.RL):
        sc, gr = tuned[("gpt2", "banking77", meth, "sc")], tuned[("gpt2", "banking77", meth, "grpo")]
        assert [s for s, _ in sorted(sc["auroc"])] == [s for s, _ in sorted(gr["auroc"])] == [0, 1, 2]
    out = pt.table5_tuned(tuned, models=(("gpt2", "GPT-2"),), datasets=(("banking77", "Banking77"),))
    assert out.count("| GPT-2 × Banking77 |") == 6
    assert "| GPT-2 × Banking77 | Entropy-RL | GRPO | 0.901 ± 0.001 |" in out


def test_regime_table_follows_the_estimator(tmp_path):
    for seed in (0, 1):
        _write(tmp_path, f"lora-sc-{seed}", "gpt2", "clinc150", "entropy_rl", seed, "tuned-entropy_rl-do",
               "self_critical", 0.80, regime="lora", extra={"trainable_pct": 1.5})
        _write(tmp_path, f"lora-grpo-{seed}", "gpt2", "clinc150", "entropy_rl", seed, "grpo-tuned-entropy_rl-do",
               "grpo", 0.90, regime="lora", extra={"trainable_pct": 1.5})
    sc = pt.load_regimes([str(tmp_path)], "sc")[("gpt2", "clinc150", "entropy_rl", "lora")]
    gr = pt.load_regimes([str(tmp_path)], "mixed")[("gpt2", "clinc150", "entropy_rl", "lora")]
    assert {v for _, v in sc["auroc"]} == {0.80} and {v for _, v in gr["auroc"]} == {0.90}


def test_settings_table_resolves_the_configs_each_row_ran_with():
    import yaml
    from select_tuned import family_of  # noqa: F401
    choice = yaml.safe_load(open(os.path.join(ROOT, "configs", "tuned_choice.yaml")))
    e_ed = pt.resolved_cfg("entropy_rl", "encoder_decoder", "grpo")
    tuned = choice["entropy_rl/encoder_decoder"]["overrides"]
    assert e_ed.train.rl_algo == "grpo" and e_ed.train.group_size == 8 and e_ed.train.ppo_epochs == 2
    assert e_ed.train.lr == pytest.approx(2 * tuned["train.lr"])
    assert e_ed.entropy.h0 == tuned["entropy.h0"] and e_ed.train.init_kl_coef == tuned["train.init_kl_coef"]
    c_do = pt.resolved_cfg("combined", "decoder_only", "sc")
    assert c_do.train.rl_algo == "self_critical"
    assert c_do.train.lr == choice["combined/decoder_only"]["overrides"]["train.lr"]
    out = pt.settings("mixed")
    def cells(key):
        row = next(ln for ln in out.split("\n") if ln.startswith(f"| `{key}` |"))
        return [c.strip() for c in row.split("|")[2:-1]]
    assert cells("train.group_size") == ["8", "8", "8", "8", "—", "—"]
    assert cells("train.rl_algo") == ["grpo"] * 4 + ["self_critical"] * 2
    assert cells("entropy.h0")[2:4] == ["—", "—"] and cells("distance.margin")[:2] == ["—", "—"]
    assert cells("distance.embed_space") == ["—", "—", "concat", "concat", "concat", "decoder"]
