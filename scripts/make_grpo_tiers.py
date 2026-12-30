#!/usr/bin/env python
"""Is GRPO worth adopting for Entropy-RL? A validation-only check against the tuned self-critical setting.

Stage a: GRPO on the tuning cells (5 models x 3 datasets, validation split, seed 0). Each variant is the
  tuned Entropy-RL setting of its family (configs/tuned_choice.yaml) with only GRPO keys changed:
  group size G in GROUP_SIZES x learning rate (tuned lr x LR_SCALES), ppo_epochs / clip_range as in
  configs/tier3_rlalgo.yaml.
Stage b: the best stage-a variant per family (mean paired gain over tuned self-critical, seed 0) on
  seeds 1-2.
Decide: per cell, mean over seeds 0-2 of GRPO - tuned self-critical (same cell, same seed, same SFT).
  The rule, fixed before any GRPO result was seen:
    mean gain over the 15 cells >= MIN_GAIN, lower bound (mean - 1 SE over cells, as in select_tuned)
    > 0, and mean accuracy change >= -MAX_ACC_DROP.
  Pass -> GRPO test runs; fail -> stop.

  python scripts/make_grpo_tiers.py a [--method entropy_rl|distance_rl|combined]
  python scripts/make_grpo_tiers.py b --runs <tuning runs dir> [--method ...]
  python scripts/make_grpo_tiers.py decide --runs <tuning runs dir> [--method ...]

The same rule and procedure apply to each method on its own; DARL and Combined compare
against their own tuned self-critical setting.
"""

import argparse
import copy
import itertools
import json
import os
import statistics as st
import sys
from collections import defaultdict

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import select_tuned  # noqa: E402

MODELS = ["facebook/bart-base", "google-t5/t5-base", "gpt2", "Qwen/Qwen2.5-0.5B", "facebook/opt-350m"]
DATASETS = ["clinc150", "banking77", "massive_en"]
FAMILY_TAG = {"encoder_decoder": "ed", "decoder_only": "do"}
GROUP_SIZES = [4, 8]
LR_SCALES = [1.0, 2.0]
GRPO_FIXED = {"train.rl_algo": "grpo", "train.ppo_epochs": 2, "train.clip_range": 0.2}
STAGE_B_SEEDS = [1, 2]
MIN_GAIN, MAX_ACC_DROP = 0.01, 0.01
METHODS = ("entropy_rl", "distance_rl", "combined")
NAME_PREFIX = {"entropy_rl": "grpo", "distance_rl": "grpod", "combined": "grpoc"}
TIER_NAME = {"entropy_rl": "tune_grpo_a", "distance_rl": "tune_grpo_a_distance_rl",
             "combined": "tune_grpo_a_combined"}


def _choice():
    with open(os.path.join(ROOT, "configs", "tuned_choice.yaml")) as f:
        return yaml.safe_load(f)


def _base():
    with open(os.path.join(ROOT, "configs", "tune_confirm.yaml")) as f:
        t = yaml.safe_load(f)
    ev = dict(t["eval"])
    ev["mc_passes"] = 0
    return copy.deepcopy(t["base"]), ev


def variants_a(choice, method="entropy_rl"):
    out = []
    for fam, tag in FAMILY_TAG.items():
        tuned = choice[f"{method}/{fam}"]["overrides"]
        models = [m for m in MODELS if select_tuned.family_of(m) == fam]
        for i, (g, k) in enumerate(itertools.product(GROUP_SIZES, LR_SCALES)):
            o = {**tuned, **GRPO_FIXED, "train.group_size": g, "train.lr": tuned["train.lr"] * k}
            out.append({"name": f"{NAME_PREFIX[method]}-{tag}-{i}", "methods": [method], "models": models,
                        "overrides": o})
    return out


def _tier(variants, seeds, method="entropy_rl"):
    base, ev = _base()
    return {"axes": {"models": list(MODELS), "datasets": list(DATASETS), "methods": [method],
                     "ft_regimes": ["full"], "seeds": list(seeds), "variants": variants},
            "base": base, "eval": ev}


def load_rows(runs_dirs, method="entropy_rl"):
    """[{model, dataset, seed, variant, rl_algo, near, acc}] for validation runs of `method`."""
    rows = []
    for d in runs_dirs:
        for name in os.listdir(d):
            p = os.path.join(d, name, "results.json")
            if not os.path.exists(p):
                continue
            r = json.load(open(p))
            c = r.get("config") or {}
            if r.get("method") != method or not c.get("holdout_val") or c.get("smoke"):
                continue
            rows.append({"model": r["model"], "dataset": r["dataset"], "seed": r["seed"],
                         "variant": c.get("variant") or "", "rl_algo": c["train"]["rl_algo"],
                         "near": r["ood"]["auroc"], "acc": r["quality"]["accuracy"]})
    return rows


def _sc_name(choice, model, method="entropy_rl"):
    return choice[f"{method}/{select_tuned.family_of(model)}"]["variant"]


def paired(rows, choice, variant_of_family, seeds, method="entropy_rl"):
    """{(model, dataset): [(d_auroc, d_acc) per seed]} for GRPO variant vs tuned self-critical."""
    idx = {(r["model"], r["dataset"], r["seed"], r["variant"], r["rl_algo"]): r for r in rows}
    out = defaultdict(list)
    for m in MODELS:
        g_var = variant_of_family[select_tuned.family_of(m)]
        for ds in DATASETS:
            for s in seeds:
                g = idx.get((m, ds, s, g_var, "grpo"))
                sc = idx.get((m, ds, s, _sc_name(choice, m, method), "self_critical"))
                if g and sc:
                    out[(m, ds)].append((g["near"] - sc["near"], g["acc"] - sc["acc"]))
    return out


def pick_b(rows, choice, method="entropy_rl"):
    """Per family, the stage-a variant with the highest mean seed-0 gain over tuned self-critical."""
    best = {}
    for fam, tag in FAMILY_TAG.items():
        scores = {}
        for v in (x for x in variants_a(choice, method) if x["name"].startswith(f"{NAME_PREFIX[method]}-{tag}-")):
            pr = paired(rows, choice, {f: v["name"] for f in FAMILY_TAG}, [0], method)
            cells = [st.mean(d for d, _ in v_) for (m, _), v_ in pr.items() if select_tuned.family_of(m) == fam]
            if cells:
                scores[v["name"]] = st.mean(cells)
        if scores:
            best[fam] = max(scores, key=scores.get)
    return best


def decide(rows, choice, picks, method="entropy_rl"):
    pr = paired(rows, choice, picks, [0] + STAGE_B_SEEDS, method)
    cells = {k: (st.mean(d for d, _ in v), st.mean(a for _, a in v), len(v)) for k, v in pr.items()}
    gains = [g for g, _, _ in cells.values()]
    accs = [a for _, a, _ in cells.values()]
    mean = st.mean(gains)
    se = st.stdev(gains) / len(gains) ** 0.5 if len(gains) > 1 else float("inf")
    acc = st.mean(accs)
    passed = mean >= MIN_GAIN and mean - se > 0 and acc >= -MAX_ACC_DROP
    return {"cells": cells, "mean_gain": mean, "lcb": mean - se, "mean_acc_change": acc,
            "n_cells": len(gains), "pass": passed}


def _write(name, tier, header):
    out = os.path.join(ROOT, "configs", f"{name}.yaml")
    with open(out, "w") as f:
        f.write(header)
        yaml.safe_dump(tier, f, sort_keys=False)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["a", "b", "decide"])
    ap.add_argument("--runs", nargs="+")
    ap.add_argument("--method", choices=METHODS, default="entropy_rl")
    a = ap.parse_args()
    choice, m = _choice(), a.method
    if a.stage == "a":
        hdr = "" if m == "entropy_rl" else f" ({m})"
        _write(TIER_NAME[m], _tier(variants_a(choice, m), [0], m),
               f"# GENERATED by scripts/make_grpo_tiers.py a: GRPO screen on validation, seed 0{hdr}.\n")
        return
    rows = load_rows(a.runs, m)
    picks = pick_b(rows, choice, m)
    if a.stage == "b":
        names = set(picks.values())
        print("stage b picks:", picks)
        _write(TIER_NAME[m].replace("_a", "_b", 1), _tier([v for v in variants_a(choice, m) if v["name"] in names],
                                                           STAGE_B_SEEDS, m),
               "# GENERATED by scripts/make_grpo_tiers.py b: best GRPO variant per family, seeds 1-2.\n")
        return
    res = decide(rows, choice, picks, m)
    for (m, ds), (g, acc, n) in sorted(res["cells"].items()):
        print(f"{m:22} {ds:11} n={n} dAUROC {g:+.4f} dAcc {100 * acc:+.2f}")
    print(f"picks {picks}")
    print(f"cells {res['n_cells']}  mean gain {res['mean_gain']:+.4f}  lcb {res['lcb']:+.4f}  "
          f"mean acc change {100 * res['mean_acc_change']:+.2f} pts  ->  {'PASS' if res['pass'] else 'FAIL'}")


if __name__ == "__main__":
    main()
