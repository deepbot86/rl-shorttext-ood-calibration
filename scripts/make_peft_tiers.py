#!/usr/bin/env python
"""Fine-tuning-regime tiers at the tuned settings, with the adapter actually trained.

The adapter gets its own learning rate (the backbone rate, lr * backbone_lr_scale ~1e-6, leaves LoRA
unchanged), and prompt / prefix adapters are first fitted to the SFT targets (warm start) instead of starting
random. Each run takes the tuned setting of its method x family (configs/tuned_choice.yaml) and only adds
adapter keys:

  lora           peft.adapter_lr in LORA_LRS
  prompt/prefix  peft.adapter_lr in SOFT_LRS x peft.warm_start_lr in WARM_LRS, warm start
                 for WARM_EPOCHS epochs

Stage `tune` writes validation tiers (holdout split, seed 0; run on the tuning DATA_ROOT).
Stage `final` picks, per regime x method x family, the adapter setting with the highest
mean validation near-OOD AUROC and writes test tiers (seeds 0-4; run on tier1's DATA_ROOT,
where they share SFT checkpoints and pair seed for seed with the tuned full runs).

  python scripts/make_peft_tiers.py tune
  python scripts/make_peft_tiers.py final --runs <tuning runs dir>
"""

import argparse
import copy
import itertools
import os
import sys
from collections import defaultdict

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import aggregate  # noqa: E402
import select_tuned  # noqa: E402

MODELS = ["google-t5/t5-base", "gpt2"]
FAMILY_TAG = {"encoder_decoder": "ed", "decoder_only": "do"}
LORA = {"datasets": ["clinc150", "banking77"], "methods": ["entropy_rl", "distance_rl", "combined"]}
SOFT = {"datasets": ["clinc150"], "methods": ["entropy_rl"], "regimes": ["prompt", "prefix"]}
LORA_LRS = [5e-5, 1e-4, 3e-4, 1e-3]
SOFT_LRS = [1e-4, 1e-3]
WARM_LRS = [3e-3, 1e-2, 3e-2]
WARM_EPOCHS = 3
FINAL_SEEDS = [0, 1, 2, 3, 4]
OUT = {"tune": {"lora": "tune_peft_lora", "soft": "tune_peft_soft"},
       "final": {"lora": "tier_peft_lora", "prompt": "tier_peft_prompt", "prefix": "tier_peft_prefix"}}


def adapter_grid(kind):
    if kind == "lora":
        return [{"peft.adapter_lr": a} for a in LORA_LRS]
    return [{"peft.adapter_lr": a, "peft.warm_start_lr": w, "peft.warm_start_epochs": WARM_EPOCHS}
            for a, w in itertools.product(SOFT_LRS, WARM_LRS)]


def _tier(src, kind, seeds, variants, regimes, holdout):
    spec = LORA if kind == "lora" else SOFT
    t = {"axes": {"models": list(MODELS), "datasets": list(spec["datasets"]),
                  "methods": list(spec["methods"]), "ft_regimes": list(regimes),
                  "seeds": list(seeds), "variants": variants},
         "base": copy.deepcopy(src["base"]), "eval": dict(src["eval"])}
    t["eval"]["mc_passes"] = 0
    if holdout:
        t["base"].update(holdout_val=True, val_size=600)
    else:
        t["base"].pop("holdout_val", None)
        t["base"].pop("val_size", None)
    return t


def tune_variants(kind, choice):
    spec = LORA if kind == "lora" else SOFT
    out = []
    for m in spec["methods"]:
        for model in MODELS:
            fam = select_tuned.family_of(model)
            for i, extra in enumerate(adapter_grid(kind)):
                out.append({"name": f"pf{kind[0]}-{m}-{FAMILY_TAG[fam]}-{i}", "methods": [m],
                            "models": [model],
                            "overrides": {**choice[f"{m}/{fam}"]["overrides"], **extra}})
    return out


def tune_tier(src, kind, choice):
    regimes = ["lora"] if kind == "lora" else SOFT["regimes"]
    return _tier(src, kind, [0], tune_variants(kind, choice), regimes, holdout=True)


def pick(rows, kind, choice):
    """{(regime, method, family): (adapter overrides, mean val AUROC)} over tune variants."""
    names = {v["name"]: v for v in tune_variants(kind, choice)}
    by = defaultdict(list)
    for r in rows:
        if r["variant"] in names and r["holdout_val"] and np.isfinite(r.get("near") or np.nan):
            by[(r["ft_regime"], r["method"], select_tuned.family_of(r["model"]), r["variant"])].append(r["near"])
    best = {}
    for (reg, m, fam, var), v in by.items():
        score = float(np.mean(v))
        if (reg, m, fam) not in best or score > best[(reg, m, fam)][1]:
            o = names[var]["overrides"]
            best[(reg, m, fam)] = ({k: o[k] for k in o if k.startswith("peft.")}, score)
    return best


def final_tier(src, regime, choice, picks):
    """One regime per tier: the sweep cannot restrict a variant to a regime."""
    variants = []
    for (r, m, fam), (adapter, _) in sorted(picks.items()):
        if r != regime:
            continue
        models = [x for x in MODELS if select_tuned.family_of(x) == fam]
        variants.append({"name": f"tuned-{m}-{FAMILY_TAG[fam]}", "methods": [m], "models": models,
                         "overrides": {**choice[f"{m}/{fam}"]["overrides"], **adapter}})
    return _tier(src, "lora" if regime == "lora" else "soft", FINAL_SEEDS, variants, [regime],
                 holdout=False)


def _write(name, tier, header):
    out = os.path.join(ROOT, "configs", f"{name}.yaml")
    with open(out, "w") as f:
        f.write(header)
        yaml.safe_dump(tier, f, sort_keys=False)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tune", "final"])
    ap.add_argument("--runs", nargs="+", help="tuning runs dir(s) (stage final)")
    a = ap.parse_args()
    with open(os.path.join(ROOT, "configs", "tuned_choice.yaml")) as f:
        choice = yaml.safe_load(f)
    with open(os.path.join(ROOT, "configs", "tier1.yaml")) as f:
        src = yaml.safe_load(f)
    rows = []
    if a.stage == "final":
        for d in a.runs:
            rows += aggregate.load_rows(d)
    head = f"# GENERATED by scripts/make_peft_tiers.py {a.stage} from tier1.yaml + tuned_choice.yaml.\n"
    if a.stage == "tune":
        for kind in ("lora", "soft"):
            _write(OUT["tune"][kind], tune_tier(src, kind, choice), head)
        return
    picks = {**pick(rows, "lora", choice), **pick(rows, "soft", choice)}
    for k, (adapter, score) in sorted(picks.items()):
        print(k, adapter, f"val near AUROC {score:.4f}")
    for regime in ("lora", "prompt", "prefix"):
        _write(OUT["final"][regime], final_tier(src, regime, choice, picks), head)


if __name__ == "__main__":
    main()
