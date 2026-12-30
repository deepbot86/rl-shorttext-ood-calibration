#!/usr/bin/env python
"""Rank tuning variants on validation near-OOD AUROC and emit the next stage's tier.

Each variant is compared with the `default` variant on the same cell (model, dataset,
seed), so differences between cells cancel. A variant must cover every cell `default`
covers to be ranked. Variants are ordered by the lower bound mean - 1 standard error of
the paired gain, which prefers a consistent gain over one large spike.
Selection is per method and per architecture family (encoder-decoder vs decoder-only),
never per (model, dataset) cell.

  python scripts/select_tuned.py --runs $DATA_ROOT/runs
  python scripts/select_tuned.py --runs $DATA_ROOT/runs --tier configs/tune_stage1.yaml \\
      --emit configs/tune_stage2.yaml --top 4 --seeds 1 2
"""

import argparse
import copy
import os
import sys
from collections import defaultdict

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import aggregate  # noqa: E402

ENC_DEC = ("bart", "t5")


def family_of(model: str) -> str:
    name = model.lower().split("/")[-1]
    return "encoder_decoder" if any(name.startswith(p) or f"-{p}" in name for p in ENC_DEC) else "decoder_only"


def load(*runs_dirs):
    rows = []
    for d in runs_dirs:
        rows += [r for r in aggregate.load_rows(d) if r["holdout_val"]
                 and isinstance(r.get("near"), (int, float)) and np.isfinite(r["near"])]
    return rows


def rank(rows, method: str, family: str):
    """[{variant, n_cells, mean_gain, se, lcb, wins, mean_auroc}] best first."""
    rows = [r for r in rows if r["method"] == method and family_of(r["model"]) == family]
    by_variant = defaultdict(dict)
    for r in rows:
        by_variant[r["variant"] or "default"][(r["model"], r["dataset"], r["seed"])] = r["near"]
    base = by_variant.get("default")
    if not base:
        return []
    out = []
    for v, cells in by_variant.items():
        missing = set(base) - set(cells)
        if missing:
            print(f"note: {method}/{family}: variant {v} lacks {len(missing)} of {len(base)} "
                  f"default cells (failed or unfinished runs); not ranked", file=sys.stderr)
            continue
        g = np.array([cells[c] - base[c] for c in sorted(base)])
        se = float(g.std(ddof=1) / np.sqrt(len(g))) if len(g) > 1 else 0.0
        out.append({"variant": v, "n_cells": len(g), "mean_gain": float(g.mean()), "se": se,
                    "inert": bool(np.all(g == 0)),
                    "lcb": float(g.mean()) - se, "wins": int((g > 0).sum()),
                    "mean_auroc": float(np.mean([cells[c] for c in base]))})
    return sorted(out, key=lambda r: (-r["lcb"], -r["mean_gain"], r["variant"]))


# keys that cannot change a run's result: entropy.h0 only shifts the OOD reward (and the
# supervised OOD loss) by a constant, which cancels in the self-critical advantage
NO_EFFECT_KEYS = ("entropy.h0",)


def effective_setting(overrides) -> tuple:
    return tuple(sorted((k, v) for k, v in (overrides or {}).items() if k not in NO_EFFECT_KEYS))


def pick(ranked, top: int, variants_by_name=None):
    """Up to `top` variants that beat default on the lower bound. Variants that change
    nothing for a method (e.g. the embedding space for MSP) are never picked. With
    `variants_by_name`, variants that differ from a better-ranked one (or from default)
    only in NO_EFFECT_KEYS are skipped, so every pick is a distinct setting."""
    seen = {effective_setting({})}
    out = []
    for r in ranked:
        if r["variant"] == "default" or r["inert"] or r["lcb"] <= 0:
            continue
        if variants_by_name is not None:
            key = effective_setting(variants_by_name[r["variant"]].get("overrides"))
            if key in seen:
                continue
            seen.add(key)
        out.append(r["variant"])
    return out[:top]


def merge_tiers(paths):
    """The first tier, with the variants of every tier merged by name (first wins)."""
    with open(paths[0]) as f:
        src = yaml.safe_load(f)
    seen = {v["name"] for v in src["axes"]["variants"]}
    for p in paths[1:]:
        with open(p) as f:
            for v in yaml.safe_load(f)["axes"]["variants"]:
                if v["name"] not in seen:
                    src["axes"]["variants"].append(v)
                    seen.add(v["name"])
    return src


def is_baseline(method: str) -> bool:
    return method == "baselines" or method.startswith("bl:")


def emit_tier(src_tier: dict, picks: dict, seeds, models=None):
    """Next-stage tier: the picked variants (always with `default`) on new seeds, for the
    methods that have picks only."""
    t = copy.deepcopy(src_tier)
    t["axes"]["methods"] = [m for m in t["axes"]["methods"] if any(pm == m for pm, _ in picks)]
    by_name = {v["name"]: v for v in t["axes"]["variants"]}
    keep = {"default"} | {v for vs in picks.values() for v in vs}
    t["axes"]["variants"] = [by_name[n] for n in by_name if n in keep]
    t["axes"]["seeds"] = list(seeds)
    if models:
        t["axes"]["models"] = list(models)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tier", nargs="+", help="the tier(s) the runs came from (needed for --emit); "
                    "the first one's axes are kept, variants are merged by name")
    ap.add_argument("--emit", help="write the next stage's tier here")
    ap.add_argument("--top", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    args = ap.parse_args()

    rows = load(*args.runs)
    src = merge_tiers(args.tier) if args.tier else None
    by_name = {v["name"]: v for v in src["axes"]["variants"]} if src else None
    methods = sorted({r["method"] for r in rows})
    picks = {}
    for m in methods:
        for fam in ("encoder_decoder", "decoder_only"):
            ranked = rank(rows, m, fam)
            if not ranked:
                continue
            print(f"\n== {m} | {fam} ==")
            print(f"{'variant':26s} {'cells':>5s} {'gain':>8s} {'se':>7s} {'lcb':>8s} {'wins':>5s} {'AUROC':>7s}")
            for r in ranked[:15]:
                print(f"{r['variant']:26s} {r['n_cells']:>5d} {r['mean_gain']:+8.4f} {r['se']:7.4f} "
                      f"{r['lcb']:+8.4f} {r['wins']:>5d} {r['mean_auroc']:7.4f}")
            if is_baseline(m):
                continue        # the final stage runs the baselines untuned
            picks[(m, fam)] = pick(ranked, args.top, by_name)
    if args.emit:
        if not args.tier:
            raise SystemExit("--emit needs --tier")
        with open(args.emit, "w") as f:
            yaml.safe_dump(emit_tier(src, picks, args.seeds), f, sort_keys=False)
        print(f"\nwrote {args.emit}: {sorted({v for vs in picks.values() for v in vs})}")


if __name__ == "__main__":
    main()
