#!/usr/bin/env python
"""aggregate.py — turn runs/*/results.json into a tidy table + per-cell mean±std.

Never re-runs models; reads only completed results.json. Emits agg.csv and prints a
near-OOD AUROC / ECE comparison of our methods vs the strong baselines, per
(model, dataset), averaged over seeds.
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def load_rows(runs_dir):
    rows = []
    for rp in glob.glob(os.path.join(runs_dir, "*", "results.json")):
        try:
            r = json.loads(open(rp).read())
        except Exception:
            continue
        model, dataset, method = r.get("model"), r.get("dataset"), r.get("method")
        seed = r.get("seed")
        bl = r.get("baselines", {}) or {}

        def near(d):
            return (d or {}).get("near", {}).get("auroc") if d else None

        def far(d):
            return (d or {}).get("far", {}).get("auroc") if d else None

        def fpr(d):
            return (d or {}).get("near", {}).get("fpr95") if d else None

        cal = r.get("calibration", {}) or {}
        common = dict(model=model, dataset=dataset, seed=seed,
                      ft_regime=r.get("ft_regime"),
                      ece=cal.get("ece"), inf_ece=cal.get("inf_ece"),
                      aurc=(r.get("selective") or {}).get("aurc"),
                      accuracy=(r.get("quality") or {}).get("accuracy"),
                      trainable_pct=r.get("trainable_pct"))
        # the run's own primary method
        rows.append({**common, "method": method,
                     "near": r.get("ood", {}).get("auroc"),
                     "far": (r.get("ood_far") or {}).get("auroc"),
                     "fpr95": r.get("ood", {}).get("fpr95")})
        # for baselines runs, also emit each detector as its own comparable row
        if method == "baselines":
            for det in ("mahalanobis", "msp_ood", "energy", "mc_dropout"):
                if det in bl:
                    rows.append({**common, "method": f"bl:{det}",
                                 "near": near(bl[det]), "far": far(bl[det]),
                                 "fpr95": fpr(bl[det])})
    return rows


def agg(rows, key):
    """mean±std of `key` grouped by (model, dataset, method)."""
    g = defaultdict(list)
    for r in rows:
        v = r.get(key)
        if v is not None and isinstance(v, (int, float)) and np.isfinite(v):
            g[(r["model"], r["dataset"], r["method"])].append(v)
    return {k: (float(np.mean(v)), float(np.std(v)), len(v)) for k, v in g.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/agg.csv")
    args = ap.parse_args()
    rows = load_rows(args.runs)
    print(f"loaded {len(rows)} method-rows from {len(set((r['model'],r['dataset'],r['seed']) for r in rows))} run-configs")

    # write tidy csv
    import csv
    cols = ["model", "dataset", "method", "ft_regime", "seed", "near", "far", "fpr95",
            "ece", "inf_ece", "aurc", "accuracy", "trainable_pct"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in cols})
    print(f"wrote {args.out}")

    near = agg(rows, "near")
    ece = agg(rows, "ece")
    far = agg(rows, "far")
    models = sorted({m for (m, _, _) in near})
    datasets = sorted({d for (_, d, _) in near})
    method_order = ["bl:msp_ood", "bl:energy", "bl:mc_dropout", "bl:mahalanobis",
                    "entropy_rl", "distance_rl", "combined"]
    label = {"bl:msp_ood": "MSP", "bl:energy": "Energy", "bl:mc_dropout": "MC-Dropout",
             "bl:mahalanobis": "Mahal.(static)", "entropy_rl": "Entropy-RL",
             "distance_rl": "DARL", "combined": "Combined"}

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
