#!/usr/bin/env python
"""Paper tables from the runs' results.json files, as mean ± sample std (ddof=1) over seeds.

Detectors (MSP, Energy, MC-Dropout, static Mahalanobis, no-RL entropy) and the SFT ECE
come from the untuned `baselines` runs, which score the fine-tuned model without RL.
Entropy-RL, DARL and Combined come from the runs with the tuned setting of their method x
family. `--estimator` picks the RL estimator per method: `sc` (self-critical, variant
`tuned-<method>-<ed|do>`), `grpo` (variant `grpo-tuned-<method>-<ed|do>`, configs/grpo_*.yaml) or `mixed`
(GRPO for Entropy-RL and DARL, self-critical for Combined). Near-OOD AUROC is each run's primary score
(`ood.auroc`: entropy for Entropy-RL, d_min for DARL / Combined).

  python scripts/paper_tables.py table1 --runs <DATA_ROOT>/runs [--estimator mixed]
"""

import argparse
import glob
import json
import os
import statistics as st
from collections import defaultdict

TAG = {"facebook/bart-base": "ed", "google-t5/t5-base": "ed"}
TABLE1_MODELS = [("facebook/bart-base", "BART-base", "enc-dec"), ("google-t5/t5-base", "T5-base", "enc-dec"),
                 ("gpt2", "GPT-2", "decoder-only"), ("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B", "decoder-only")]
TABLE1_DATASETS = [("clinc150", "CLINC150"), ("banking77", "Banking77")]
DETECTORS = [("msp_ood", "MSP"), ("energy", "Energy"), ("mc_dropout", "MC-Dropout"),
             ("mahalanobis", "Mahalanobis (static)"), ("entropy", "Entropy, no RL (not in original Table 1)")]
RL = [("entropy_rl", "Entropy-RL (ours)"), ("distance_rl", "DARL (ours)"), ("combined", "Combined (ours)")]
ECE_ROWS = [("sft", "SFT (uncal.)"), ("entropy_rl", "Entropy-RL"), ("combined", "Combined")]
ESTIMATORS = {
    "sc": {"entropy_rl": "sc", "distance_rl": "sc", "combined": "sc"},
    "grpo": {"entropy_rl": "grpo", "distance_rl": "grpo", "combined": "grpo"},
    "mixed": {"entropy_rl": "grpo", "distance_rl": "grpo", "combined": "sc"},
}


def is_tuned_run(r, meth, algo):
    """True if result `r` is the tuned run of RL method `meth` with estimator `algo` ('sc' | 'grpo')."""
    c = r.get("config") or {}
    var, tag = c.get("variant") or "", TAG.get(r["model"], "do")
    if algo == "grpo":
        return var == f"grpo-tuned-{meth}-{tag}" and r.get("rl_algo") == "grpo"
    return var == f"tuned-{meth}-{tag}" and r.get("rl_algo") in (None, "self_critical")


def load(runs_dirs, estimator="sc"):
    """{(model, dataset): {key: [per-seed values]}} for the metrics the tables use."""
    est = ESTIMATORS[estimator]
    out = defaultdict(lambda: defaultdict(list))
    for d in runs_dirs:
        for p in glob.glob(os.path.join(d, "*", "results.json")):
            r = json.load(open(p))
            c = r.get("config") or {}
            if c.get("smoke") or c.get("holdout_val") or r.get("ft_regime") != "full":
                continue
            m, ds, meth, var = r["model"], r["dataset"], r["method"], c.get("variant") or ""
            cell = out[(m, ds)]
            if meth == "baselines" and var == "":
                for k, _ in DETECTORS:
                    if k in r["baselines"]:
                        cell[("auroc", k)].append((r["seed"], r["baselines"][k]["near"]["auroc"]))
                cell[("ece", "sft")].append((r["seed"], r["calibration"]["ece"]))
                cell[("hid", "sft")].append((r["seed"], r["diagnostics"]["id_entropy_mean"]))
                cell[("hood", "sft")].append((r["seed"], r["diagnostics"]["ood_entropy_mean"]))
                cell[("acc", "sft")].append((r["seed"], r["quality"]["accuracy"]))
            elif meth in dict(RL) and is_tuned_run(r, meth, est[meth]):
                cell[("auroc", meth)].append((r["seed"], r["ood"]["auroc"]))
                cell[("ece", meth)].append((r["seed"], r["calibration"]["ece"]))
                cell[("hid", meth)].append((r["seed"], r["diagnostics"]["id_entropy_mean"]))
                cell[("hood", meth)].append((r["seed"], r["diagnostics"]["ood_entropy_mean"]))
                cell[("acc", meth)].append((r["seed"], r["quality"]["accuracy"]))
    return out


def fmt(vals, digits=3):
    if not vals:
        return "—"
    xs = [v for _, v in sorted(vals)]
    sd = st.stdev(xs) if len(xs) > 1 else 0.0
    return f"{st.mean(xs):.{digits}f} ± {sd:.{digits}f}"


def seeds(vals):
    return sorted(s for s, _ in vals)


def table1(data, paper_only=False):
    head = "| Metric | Method | " + " | ".join(f"{n} ({a})" for _, n, a in TABLE1_MODELS) + " |"
    sep = "|" + "---|" * (2 + len(TABLE1_MODELS))
    lines, seen = [], set()
    for ds, dname in TABLE1_DATASETS:
        lines += [f"**{dname}**", "", head, sep]
        for key, label in [r for r in DETECTORS + RL if not (paper_only and "not in original" in r[1])]:
            cells = [data[(m, ds)][("auroc", key)] for m, _, _ in TABLE1_MODELS]
            seen |= {tuple(seeds(c)) for c in cells}
            lines.append(f"| AUROC ↑ | {label} | " + " | ".join(fmt(c) for c in cells) + " |")
        for key, label in ECE_ROWS:
            cells = [data[(m, ds)][("ece", key)] for m, _, _ in TABLE1_MODELS]
            seen |= {tuple(seeds(c)) for c in cells}
            lines.append(f"| ECE ↓ | {label} | " + " | ".join(fmt(c) for c in cells) + " |")
        lines.append("")
    lines.append(f"Seeds per cell: {sorted(seen)}")
    return "\n".join(lines)


TABLE2_MODELS = [("gpt2", "GPT-2"), ("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B"), ("facebook/opt-350m", "OPT-350M"),
                 ("EleutherAI/pythia-410m", "Pythia-410M"), ("HuggingFaceTB/SmolLM2-360M", "SmolLM2-360M"),
                 ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "TinyLlama-1.1B"),
                 ("allenai/OLMo-2-0425-1B-Instruct", "OLMo-2-1B (Tulu)")]
TABLE2_COLS = [("msp_ood", "MSP"), ("mahalanobis", "Mahal."), ("entropy_rl", "Entropy-RL"), ("distance_rl", "DARL"),
               ("combined", "Combined"),
               ("entropy", "Entropy, no RL (not in original Table 2)")]


def table2(data, paper_only=False):
    cols = [c for c in TABLE2_COLS if not (paper_only and "not in original" in c[1])]
    lines = ["| Model | Dataset | " + " | ".join(n for _, n in cols) + " |",
             "|" + "---|" * (2 + len(cols))]
    seen = set()
    for m, name in TABLE2_MODELS:
        for ds, dname in TABLE1_DATASETS:
            cells = [data[(m, ds)][("auroc", k)] for k, _ in cols]
            seen |= {tuple(seeds(c)) for c in cells}
            lines.append(f"| {name} | {dname} | " + " | ".join(fmt(c) for c in cells) + " |")
    lines += ["", f"Seeds per cell: {sorted(seen)}"]
    return "\n".join(lines)


TABLE3_MODELS = [("facebook/bart-base", "BART-base"), ("google-t5/t5-base", "T5-base"), ("gpt2", "GPT-2"),
                 ("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B"), ("facebook/opt-350m", "OPT-350M"),
                 ("EleutherAI/pythia-410m", "Pythia-410M"), ("HuggingFaceTB/SmolLM2-360M", "SmolLM2-360M"),
                 ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "TinyLlama-1.1B"),
                 ("allenai/OLMo-2-0425-1B-Instruct", "OLMo-2-1B (Tülu)")]
TABLE3_COLS = [("msp_ood", "MSP"), ("energy", "Energy"), ("mc_dropout", "MC-Dropout"),
               ("mahalanobis", "Mahalanobis"), ("entropy_rl", "Entropy-RL (ours)"), ("distance_rl", "DARL (ours)"),
               ("combined", "Combined (ours)")]


def table3(data):
    lines = ["| Model | " + " | ".join(n for _, n in TABLE3_COLS) + " |", "|" + "---|" * (1 + len(TABLE3_COLS))]
    seen = set()
    for m, name in TABLE3_MODELS:
        cells = [data[(m, "massive_en")][("auroc", k)] for k, _ in TABLE3_COLS]
        seen |= {tuple(seeds(c)) for c in cells}
        lines.append(f"| {name} | " + " | ".join(fmt(c) for c in cells) + " |")
    lines += ["", f"Seeds per cell: {sorted(seen)}"]
    return "\n".join(lines)


TABLE4_BASE = [("msp_ood", "MSP"), ("energy", "Energy"), ("mc_dropout", "MC-Dropout"), ("mahalanobis", "Mahalanobis")]


def paired_t_ci(diffs, level=0.95):
    from scipy.stats import t as t_dist
    n = len(diffs)
    m = st.mean(diffs)
    h = t_dist.ppf(0.5 + level / 2, n - 1) * st.stdev(diffs) / n ** 0.5
    return m, m - h, m + h


def table4(data):
    lines = ["| Model | Data | Ours (best) | Base (best) | ΔAUROC [95% CI] | |", "|---|---|---|---|---|---|"]
    n_seeds = set()
    for m, name in TABLE3_MODELS:
        for ds, dname in TABLE1_DATASETS + [("massive_en", "MASSIVE")]:
            cell = data[(m, ds)]
            mean = lambda k: st.mean(v for _, v in cell[("auroc", k)])
            ours = max((k for k, _ in RL if cell[("auroc", k)]), key=mean)
            base = max((k for k, _ in TABLE4_BASE if cell[("auroc", k)]), key=mean)
            o, b = dict(cell[("auroc", ours)]), dict(cell[("auroc", base)])
            common = sorted(set(o) & set(b))
            n_seeds.add(len(common))
            d, lo, hi = paired_t_ci([o[s] - b[s] for s in common])
            mark = "↑" if lo > 0 else ("↓" if hi < 0 else "≈")
            lines.append(f"| {name} | {dname} | {dict(RL)[ours].replace(' (ours)', '')} {mean(ours):.3f} | "
                         f"{dict(TABLE4_BASE)[base]} {mean(base):.3f} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {mark} |")
    lines += ["", f"Paired seeds per cell: {sorted(n_seeds)}"]
    return "\n".join(lines)


TABLE5_CELLS = [("google-t5/t5-base", "T5-base"), ("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B"), ("gpt2", "GPT-2")]
TABLE5_ALGOS = [("self_critical", "Self-critical"), ("grpo", "GRPO"), ("reinforce_pp", "REINFORCE++")]


def load_algo(runs_dirs):
    """{(model, dataset, rl_algo): {metric: [(seed, value)]}} for the untuned Entropy-RL runs."""
    out = defaultdict(lambda: defaultdict(list))
    for d in runs_dirs:
        for p in glob.glob(os.path.join(d, "*", "results.json")):
            r = json.load(open(p))
            c = r.get("config") or {}
            if (c.get("smoke") or c.get("holdout_val") or r.get("ft_regime") != "full"
                    or r["method"] != "entropy_rl" or (c.get("variant") or "")):
                continue
            cell = out[(r["model"], r["dataset"], c["train"]["rl_algo"])]
            for k, v in (("auroc", r["ood"]["auroc"]), ("ece", r["calibration"]["ece"]),
                         ("acc", r["quality"]["accuracy"]), ("far", r["ood_far"]["auroc"])):
                cell[k].append((r["seed"], v))
    return out


def table5(algo):
    lines = ["| Model × Dataset | Optimizer | AUROC ↑ | ECE ↓ | Acc. ↑ | far-AUROC ↑ |", "|---|---|---|---|---|---|"]
    seen = set()
    for m, name in TABLE5_CELLS:
        for ds, dname in TABLE1_DATASETS:
            for a, aname in TABLE5_ALGOS:
                cell = algo[(m, ds, a)]
                seen |= {tuple(seeds(cell[k])) for k in ("auroc", "ece", "acc", "far")}
                lines.append(f"| {name} × {dname} | {aname} | " +
                             " | ".join(fmt(cell[k]) for k in ("auroc", "ece", "acc", "far")) + " |")
    lines += ["", f"Seeds per cell: {sorted(seen)}"]
    return "\n".join(lines)


REGIMES = [("full", "Full FT"), ("lora", "LoRA"), ("prompt", "Prompt"), ("prefix", "Prefix")]


def load_regimes(runs_dirs, estimator="sc"):
    """{(model, dataset, method, regime): {metric: [(seed, value)]}} for the tuned runs of every regime."""
    est = ESTIMATORS[estimator]
    out = defaultdict(lambda: defaultdict(list))
    for d in runs_dirs:
        for p in glob.glob(os.path.join(d, "*", "results.json")):
            r = json.load(open(p))
            c = r.get("config") or {}
            m, meth = r["model"], r["method"]
            if c.get("smoke") or c.get("holdout_val") or meth not in dict(RL) or not is_tuned_run(r, meth, est[meth]):
                continue
            cell = out[(m, r["dataset"], meth, r["ft_regime"])]
            for k, v in (("auroc", r["ood"]["auroc"]), ("ece", r["calibration"]["ece"]),
                         ("acc", r["quality"]["accuracy"]), ("far", r["ood_far"]["auroc"]),
                         ("pct", r["trainable_pct"])):
                cell[k].append((r["seed"], v))
    return out


def _pct(vals):
    xs = sorted({round(v, 2) for _, v in vals})
    return "—" if not xs else (f"{xs[0]:.2f}%" if len(xs) == 1 else f"{xs[0]:.2f}–{xs[-1]:.2f}%")


def table6(reg, models=(("google-t5/t5-base", "T5-base"), ("gpt2", "GPT-2")), datasets=(("clinc150", "CLINC150"),),
           methods=(("entropy_rl", "Entropy-RL"),), extra=False):
    cols = ["AUROC ↑", "ECE ↓"] + (["Acc. ↑", "far-AUROC ↑"] if extra else []) + ["Train.%"]
    keys = ["auroc", "ece"] + (["acc", "far"] if extra else [])
    lines = ["| Model | Dataset | Method | Regime | " + " | ".join(cols) + " |", "|" + "---|" * (4 + len(cols))]
    seen = set()
    for m, name in models:
        for ds, dname in datasets:
            for meth, mname in methods:
                for g, gname in REGIMES:
                    cell = reg[(m, ds, meth, g)]
                    if not cell:
                        continue
                    seen |= {tuple(seeds(cell[k])) for k in keys}
                    lines.append(f"| {name} | {dname} | {mname} | {gname} | " +
                                 " | ".join(fmt(cell[k]) for k in keys) + f" | {_pct(cell['pct'])} |")
    lines += ["", f"Seeds per cell: {sorted(seen)}"]
    return "\n".join(lines)


ALL_DATASETS = TABLE1_DATASETS + [("massive_en", "MASSIVE")]


def load_tuned_algos(runs_dirs):
    """{(model, dataset, method, 'sc' | 'grpo'): {metric: [(seed, value)]}} for the tuned full-FT runs."""
    out = defaultdict(lambda: defaultdict(list))
    for d in runs_dirs:
        for p in glob.glob(os.path.join(d, "*", "results.json")):
            r = json.load(open(p))
            c = r.get("config") or {}
            if c.get("smoke") or c.get("holdout_val") or r.get("ft_regime") != "full" or r["method"] not in dict(RL):
                continue
            for algo in ("sc", "grpo"):
                if is_tuned_run(r, r["method"], algo):
                    cell = out[(r["model"], r["dataset"], r["method"], algo)]
                    for k, v in (("auroc", r["ood"]["auroc"]), ("ece", r["calibration"]["ece"]),
                                 ("acc", r["quality"]["accuracy"]), ("far", r["ood_far"]["auroc"])):
                        cell[k].append((r["seed"], v))
    return out


def table5_tuned(tuned, models=TABLE5_CELLS, datasets=TABLE1_DATASETS):
    """Tuned self-critical vs tuned GRPO, same SFT and seeds, every RL method."""
    keys = ("auroc", "ece", "acc", "far")
    lines = ["| Model × Dataset | Method | Optimizer | AUROC ↑ | ECE ↓ | Acc. ↑ | far-AUROC ↑ |",
             "|---|---|---|---|---|---|---|"]
    seen = set()
    for m, name in models:
        for ds, dname in datasets:
            for meth, mname in RL:
                for algo, aname in (("sc", "Self-critical"), ("grpo", "GRPO")):
                    cell = tuned[(m, ds, meth, algo)]
                    if not cell:
                        continue
                    seen |= {tuple(seeds(cell[k])) for k in keys}
                    lines.append(f"| {name} × {dname} | {mname.replace(' (ours)', '')} | {aname} | " +
                                 " | ".join(fmt(cell[k]) for k in keys) + " |")
    lines += ["", f"Seeds per cell: {sorted(seen)}"]
    return "\n".join(lines)


def table7(data):
    """Entropy as an OOD score before RL (fine-tuned model) and after Entropy-RL, paired by seed."""
    lines = ["| Model | Dataset | Before RL | After Entropy-RL | Δ [95% CI] | | ID entropy before → after | "
             "Near-OOD entropy before → after |", "|---|---|---|---|---|---|---|---|"]
    marks, n_seeds = [], set()
    for m, name in TABLE3_MODELS:
        for ds, dname in ALL_DATASETS:
            cell = data[(m, ds)]
            b, a = dict(cell[("auroc", "entropy")]), dict(cell[("auroc", "entropy_rl")])
            common = sorted(set(a) & set(b))
            if len(common) < 2:
                continue
            n_seeds.add(len(common))
            d, lo, hi = paired_t_ci([a[s] - b[s] for s in common])
            mark = "↑" if lo > 0 else ("↓" if hi < 0 else "≈")
            marks.append(mark)
            h = lambda k, meth: st.mean(v for s_, v in cell[(k, meth)] if s_ in common)
            lines.append(f"| {name} | {dname} | {st.mean(b[s] for s in common):.3f} | {st.mean(a[s] for s in common):.3f} | "
                         f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {mark} | {h('hid', 'sft'):.3f} → {h('hid', 'entropy_rl'):.3f} | "
                         f"{h('hood', 'sft'):.3f} → {h('hood', 'entropy_rl'):.3f} |")
    lines += ["", f"Counts: ↑ {marks.count('↑')}, ≈ {marks.count('≈')}, ↓ {marks.count('↓')} of {len(marks)} cells. "
              f"Paired seeds per cell: {sorted(n_seeds)}"]
    return "\n".join(lines)


SETTINGS_TIERS = {"sc": "configs/final_tier1.yaml", "grpo": "configs/grpo_final_tier1.yaml"}
SETTINGS_MODELS = {"encoder_decoder": "facebook/bart-base", "decoder_only": "gpt2"}
SHARED_KEYS = ["max_input_len", "max_target_len", "id_sample_size", "train.sft_epochs", "train.sft_batch_size",
               "train.sft_lr", "train.batch_size", "train.mini_batch_size"]
TRAIN_KEYS = ["train.rl_algo", "train.lr", "train.backbone_lr_scale", "train.rl_epochs", "train.warmup_head_steps",
              "train.init_kl_coef"]
GRPO_KEYS = ["train.group_size", "train.ppo_epochs", "train.clip_range"]
ENTROPY_KEYS = ["entropy.lambda_q", "entropy.lambda_c", "entropy.lambda_e", "entropy.h0", "entropy.tau_max"]
DISTANCE_KEYS = ["distance.n_components", "distance.lambda_d", "distance.lambda_e", "distance.lambda_repel",
                 "distance.margin", "distance.k_sync", "distance.tau_quantile", "distance.embed_space",
                 "distance.score_gmm"]
METHOD_KEYS = {"entropy_rl": ENTROPY_KEYS, "distance_rl": DISTANCE_KEYS, "combined": ENTROPY_KEYS + DISTANCE_KEYS}


def resolved_cfg(method, family, algo, root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))):
    """The fully resolved ExperimentConfig of the tuned test run of `method` x `family` with estimator `algo`."""
    import sys
    import yaml
    sys.path.insert(0, root)
    from run_sweep import expand_specs, spec_cfg
    with open(os.path.join(root, SETTINGS_TIERS[algo])) as f:
        tier = yaml.safe_load(f)
    want = ("grpo-" if algo == "grpo" else "") + f"tuned-{method}-{'ed' if family == 'encoder_decoder' else 'do'}"
    spec = next(s for s in expand_specs(tier) if s.get("variant") == want and s["method"] == method
                and s["model"] == SETTINGS_MODELS[family])
    return spec_cfg(tier, spec)


def _get(cfg, key):
    obj = cfg
    for part in key.split("."):
        obj = getattr(obj, part)
    return obj


def settings(estimator="mixed"):
    """Markdown tables of the resolved hyperparameters behind the tuned RL rows (and the shared SFT settings)."""
    est = ESTIMATORS[estimator]
    cols = [(m, fam) for m, _ in RL for fam in ("encoder_decoder", "decoder_only")]
    cfgs = {c: resolved_cfg(c[0], c[1], est[c[0]]) for c in cols}
    names = {m: n.replace(" (ours)", "") for m, n in RL}
    fam_short = {"encoder_decoder": "enc-dec", "decoder_only": "dec-only"}
    head = "| Key | " + " | ".join(f"{names[m]} {fam_short[f]}" for m, f in cols) + " |"
    lines = ["Shared by every run (fine-tuning and data):", "", "| Key | Value |", "|---|---|"]
    first = cfgs[cols[0]]
    lines += [f"| `{k}` | {_get(first, k)} |" for k in SHARED_KEYS]
    lines += ["", "RL calibration (resolved test-run configs; — = not used by that method or estimator):", "",
              head, "|" + "---|" * (1 + len(cols))]
    for k in TRAIN_KEYS + GRPO_KEYS + ENTROPY_KEYS + DISTANCE_KEYS:
        row = []
        for m, f in cols:
            used = (k in TRAIN_KEYS or (k in GRPO_KEYS and est[m] == "grpo") or k in METHOD_KEYS[m])
            row.append(f"{_get(cfgs[(m, f)], k)}" if used else "—")
        lines.append(f"| `{k}` | " + " | ".join(row) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("table", choices=["table1", "table2", "table3", "table4", "table5", "table5_tuned", "table6",
                                      "table6_all", "table7", "settings"])
    ap.add_argument("--runs", nargs="+")
    ap.add_argument("--paper-only", action="store_true",
                    help="only the original paper's rows / columns (table2)")
    ap.add_argument("--estimator", choices=sorted(ESTIMATORS), default="sc",
                    help="RL estimator per method for the tuned rows (default: self-critical)")
    a = ap.parse_args()
    if a.table == "settings":
        print(settings(a.estimator))
        return
    if not a.runs:
        ap.error("--runs is required for the result tables")
    if a.table == "table5_tuned":
        print(table5_tuned(load_tuned_algos(a.runs)))
        return
    if a.table in ("table6", "table6_all"):
        reg = load_regimes(a.runs, a.estimator)
        print(table6(reg) if a.table == "table6" else
              table6(reg, datasets=TABLE1_DATASETS, methods=tuple((k, v.replace(" (ours)", "")) for k, v in RL),
                     extra=True))
        return
    if a.table == "table5":
        print(table5(load_algo(a.runs)))
        return
    data = load(a.runs, a.estimator)
    print({"table1": lambda: table1(data, a.paper_only), "table2": lambda: table2(data, a.paper_only),
           "table3": lambda: table3(data), "table4": lambda: table4(data),
           "table7": lambda: table7(data)}[a.table]())


if __name__ == "__main__":
    main()
