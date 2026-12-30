#!/usr/bin/env python
"""aggregate.py — turn <runs>/*/results.json into a tidy table + per-cell mean±std.

Never re-runs models; reads only completed results.json. Emits agg.csv and prints a
near-OOD AUROC / ECE comparison of the calibrators against the baselines, per
(model, dataset), averaged over seeds. If the runs cover more than one Entropy-RL
estimator (configs/tier3_rlalgo.yaml), a per-estimator table is printed as well.

  python aggregate.py --runs runs
  python aggregate.py --runs runs_tier3
"""

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np


def load_rows(runs_dir):
    rows = []
    for rp in glob.glob(os.path.join(runs_dir, "*", "results.json")):
        try:
            r = json.loads(open(rp).read())
        except Exception:
            continue
        if (r.get("config") or {}).get("smoke"):
            continue                    # 50-example smoke runs are not results
        model, dataset, method = r.get("model"), r.get("dataset"), r.get("method")
        seed = r.get("seed")
        bl = r.get("baselines", {}) or {}

        def near(d):
            return ((d or {}).get("near") or {}).get("auroc")

        def far(d):
            return ((d or {}).get("far") or {}).get("auroc")

        def fpr(d):
            return ((d or {}).get("near") or {}).get("fpr95")

        cal = r.get("calibration", {}) or {}
        rcfg = r.get("config") or {}
        common = dict(model=model, dataset=dataset, seed=seed,
                      variant=rcfg.get("variant") or "", holdout_val=bool(rcfg.get("holdout_val")),
                      ft_regime=r.get("ft_regime"), rl_algo=r.get("rl_algo"),
                      ece=cal.get("ece"), inf_ece=cal.get("inf_ece"),
                      aurc=(r.get("selective") or {}).get("aurc"),
                      accuracy=(r.get("quality") or {}).get("accuracy"),
                      trainable_pct=r.get("trainable_pct"))
        # a distance run whose d_min scoring failed falls back to another score at
        # evaluation; do not report that under the method's name
        if method in ("distance_rl", "combined") and r.get("ood_primary_score") not in (None, "darl_dmin"):
            print(f"skipping {rp}: primary score is {r.get('ood_primary_score')}, not darl_dmin",
                  file=sys.stderr)
            continue
        # the run's own primary method
        rows.append({**common, "method": method,
                     "near": r.get("ood", {}).get("auroc"),
                     "far": (r.get("ood_far") or {}).get("auroc"),
                     "fpr95": r.get("ood", {}).get("fpr95")})
        # for baselines runs, also emit each detector as its own comparable row
        if method == "baselines":
            for det in ("mahalanobis", "msp_ood", "energy", "mc_dropout", "entropy", "entropy_ts"):
                if det in bl:
                    rows.append({**common, "method": f"bl:{det}",
                                 "near": near(bl[det]), "far": far(bl[det]),
                                 "fpr95": fpr(bl[det])})
    return rows


DEFAULT_ALGOS = (None, "self_critical", "reinforce")
RL_METHODS = ("entropy_rl", "distance_rl", "combined")


def default_estimator_rows(rows):
    """Rows of the non-RL methods, and of the RL methods trained with the default estimator."""
    return [r for r in rows if r["method"] not in RL_METHODS or r.get("rl_algo") in DEFAULT_ALGOS]
FULL_FT = (None, "full")


def agg(rows, key, by=("model", "dataset", "method")):
    """mean±std of `key` grouped by the `by` fields."""
    g = defaultdict(list)
    for r in rows:
        v = r.get(key)
        if v is not None and isinstance(v, (int, float)) and np.isfinite(v):
            g[tuple(r[b] for b in by)].append(v)
    # sample standard deviation over seeds (0 for a single run)
    return {k: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v))
            for k, v in g.items()}


def print_rl_algo_table(rows):
    """Entropy-RL by policy-gradient estimator: mean±std over seeds."""
    ent = [dict(r, rl_algo="self_critical" if r["rl_algo"] in DEFAULT_ALGOS else r["rl_algo"])
           for r in rows if r["method"] == "entropy_rl" and r["ft_regime"] in FULL_FT]
    if len({r["rl_algo"] for r in ent}) < 2:
        return
    by = ("model", "dataset", "rl_algo")
    cols = [("near", "near AUROC"), ("far", "far AUROC"), ("fpr95", "FPR95"),
            ("ece", "ECE"), ("accuracy", "ID acc")]
    stats = {k: agg(ent, k, by) for k, _ in cols}
    print("\n================ Entropy-RL by estimator (mean±std over seeds) ================")
    print(f"{'model':28s} {'dataset':10s} {'estimator':14s} {'n':>2s} "
          + " ".join(f"{name:>12s}" for _, name in cols))
    for key in sorted(stats["near"]):
        cells = []
        for k, _ in cols:
            v = stats[k].get(key)
            cells.append(f"{v[0]:.3f}±{v[1]:.3f}" if v else "--")
        print(f"{key[0].split('/')[-1][:28]:28s} {key[1]:10s} {key[2]:14s} {stats['near'][key][2]:>2d} "
              + " ".join(f"{c:>12s}" for c in cells))


def _reported(r, variant_prefix: str) -> bool:
    """Rows of the method tables: untuned runs, or, with a prefix, the RL runs of the
    matching variants plus every untuned baselines row. An RL method that has a matching
    variant in the runs is reported through it, never through its untuned run as well."""
    if not variant_prefix:
        return not r["variant"]
    if str(r["method"]).startswith("bl:") or r["method"] == "baselines":
        return not r["variant"]
    return r["variant"].startswith(variant_prefix)


def print_tuning_table(rows):
    """Validation near-OOD AUROC per (method, variant), averaged over every model,
    dataset and seed it ran on: the number a tuning sweep selects on."""
    tune = [r for r in rows if r["holdout_val"]]
    if not tune:
        return
    by = ("method", "variant")
    near = agg(tune, "near", by)
    cells = {k: len({(r["model"], r["dataset"]) for r in tune
                     if (r["method"], r["variant"]) == k and r.get("near") is not None})
             for k in near}
    print("\n================ validation near-OOD AUROC by variant (tuning) ================")
    print(f"{'method':16s} {'variant':24s} {'cells':>5s} {'runs':>4s} {'mean':>7s} {'std':>6s}")
    for k in sorted(near, key=lambda k: (k[0], -near[k][0])):
        m, sd, n = near[k]
        print(f"{k[0]:16s} {k[1] or 'default':24s} {cells[k]:>5d} {n:>4d} {m:7.4f} {sd:6.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default=None, help="default: <runs>/agg.csv")
    ap.add_argument("--variant", default="",
                    help="report runs of the variants whose name starts with this (e.g. "
                         "'tuned') in the method tables, next to the untuned baselines; "
                         "default: untuned runs only")
    args = ap.parse_args()
    args.out = args.out or os.path.join(args.runs, "agg.csv")
    if not os.path.isdir(args.runs):
        raise SystemExit(f"no such runs directory: {args.runs}")
    rows = load_rows(args.runs)
    n_runs = sum(1 for r in rows if not str(r["method"]).startswith("bl:"))
    print(f"loaded {len(rows)} method-rows from {n_runs} completed runs")

    # write tidy csv
    import csv
    cols = ["model", "dataset", "method", "ft_regime", "rl_algo", "variant", "holdout_val", "seed",
            "near", "far", "fpr95", "ece", "inf_ece", "aurc", "accuracy", "trainable_pct"]
    tmp = f"{args.out}.{os.getpid()}.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in cols})
    os.replace(tmp, args.out)    # atomic: shards sharing a runs dir may aggregate at once
    print(f"wrote {args.out}")

    print_tuning_table(rows)
    # tuning variants and validation-split runs never enter the paper tables: a final
    # tuned setting is reported by putting its overrides into a tier's `base`
    rows = [r for r in rows if not r["holdout_val"] and _reported(r, args.variant)]

    print_rl_algo_table(rows)

    # the method comparison uses full fine-tuning and the default estimator only
    rows = default_estimator_rows([r for r in rows if r["ft_regime"] in FULL_FT])
    near = agg(rows, "near")
    ece = agg(rows, "ece")
    models = sorted({m for (m, _, _) in near})
    datasets = sorted({d for (_, d, _) in near})
    method_order = ["bl:msp_ood", "bl:energy", "bl:mc_dropout", "bl:mahalanobis", "bl:entropy",
                    "entropy_rl", "distance_rl", "combined"]
    label = {"bl:msp_ood": "MSP", "bl:energy": "Energy", "bl:mc_dropout": "MC-Dropout",
             "bl:mahalanobis": "Mahal.(static)", "entropy_rl": "Entropy-RL",
             "distance_rl": "DARL", "combined": "Combined", "bl:entropy": "Entropy (no RL)"}

    for d in datasets:
        print(f"\n================ near-OOD AUROC | dataset={d} ================")
        print(f"{'method':16s} " + " ".join(f"{m.split('/')[-1][:14]:>16s}" for m in models))
        for meth in method_order:
            cells = []
            for m in models:
                v = near.get((m, d, meth))
                cells.append(f"{v[0]:.3f}±{v[1]:.3f}" if v else f"{'--':>11s}")
            print(f"{label[meth]:16s} " + " ".join(f"{c:>16s}" for c in cells))
        print(f"{'-- ECE (cal) --':16s}")
        for meth in ["bl:mahalanobis", "entropy_rl", "distance_rl", "combined"]:
            cells = []
            for m in models:
                v = ece.get((m, d, meth))
                cells.append(f"{v[0]:.3f}" if v else "--")
            tag = "SFT/baseline" if meth == "bl:mahalanobis" else label[meth]
            print(f"  {tag:14s} " + " ".join(f"{c:>16s}" for c in cells))


if __name__ == "__main__":
    main()
