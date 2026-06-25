#!/usr/bin/env python
"""make_figures.py — paper figures into paper/ from real checkpoints + agg.csv.

fig_entropy_shift.pdf : ID vs near-OOD entropy BEFORE (SFT) and AFTER (Entropy-RL),
                        for BART and Qwen (2x2) -- shows the calibration shift.
fig_roc.pdf           : near-OOD ROC; BART (entropy/MSP/Mahal/DARL) + Qwen (entropy/MSP).
fig_dmin_ppl.pdf      : DARL d_min vs perplexity (BART) + Spearman.
fig_risk_coverage.pdf : selective-generation risk-coverage (Entropy-RL, Qwen).
fig_peft.pdf          : full vs LoRA AUROC + trainable% (from agg.csv, no GPU).
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.metrics import roc_curve, roc_auc_score

from calib.config import load_config
from calib.data import load_bundle
from calib.eval import _generate_split, _load_model
from calib.metrics import risk_coverage, spearman
from calib.models import extract_embeddings
from calib.rl.gmm import DualGMM
from calib.baselines.detectors import MahalanobisDetector
from calib.train.sft import sft_checkpoint_path

CACHE = "/home/ec2-user/SageMaker/maestro_eval/cache_dir"
RUNS = "runs"
plt.rcParams.update({"font.size": 11, "figure.dpi": 120})
C = {"entropy": "#0072B2", "msp": "#E69F00", "mahal": "#009E73", "darl": "#D55E00",
     "id": "#0072B2", "ood": "#D55E00", "full": "#0072B2", "lora": "#E69F00"}


def _cfg(model, method):
    return load_config(overrides={"model": model, "dataset": "clinc150", "method": method,
                                  "seed": 0, "cache_dir": CACHE, "output_root": RUNS,
                                  "max_input_len": 64, "max_target_len": 12})


def score(model, method, bundle, want_embed=False, checkpoint=None):
    cfg = _cfg(model, method)
    ckpt = checkpoint or os.path.join(RUNS, cfg.exp_id, "model")
    m, base, gen, tok, family, device = _load_model(cfg, ckpt)
    out = {}
    for name, ds in [("id", bundle.id_test), ("near", bundle.near_ood_test)]:
        g = _generate_split(gen, base, tok, ds["text"], cfg.task_token, family, device, cfg)
        g["correct"] = np.array([float(p.lower() == t.strip().lower())
                                 for p, t in zip(g["pred"], ds["target"])])
        if want_embed:
            ze, zd = extract_embeddings(m, tok, ds["text"], targets=None, prefix=cfg.task_token,
                                        max_input_len=cfg.max_input_len, gen_max_new_tokens=12)
            g["Z"] = np.concatenate([ze, zd], axis=1)
        out[name] = g
    return out, cfg, ckpt


def sft_ckpt(model):
    return sft_checkpoint_path(_cfg(model, "baselines"))


def roc_xy(s_id, s_ood):
    s = np.concatenate([s_id, s_ood]); y = np.concatenate([np.zeros(len(s_id)), np.ones(len(s_ood))])
    fin = np.isfinite(s); s, y = s[fin], y[fin]
    if s.std() == 0:
        return [0, 1], [0, 1], 0.5
    fpr, tpr, _ = roc_curve(y, s); return fpr, tpr, roc_auc_score(y, s)


def main():
    b = load_bundle("clinc150", CACHE, seed=0, max_test=400)

    # ----- entropy BEFORE (SFT) vs AFTER (Entropy-RL), BART + T5 + Qwen + OLMo-2 -----
    models = [("facebook/bart-base", "BART-base"), ("google-t5/t5-base", "T5-base"),
              ("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B"),
              ("allenai/OLMo-2-0425-1B-Instruct", "OLMo-2-1B")]
    before, after = {}, {}
    for mid, _ in models:
        before[mid], _, _ = score(mid, "baselines", b, checkpoint=sft_ckpt(mid))  # SFT model
        after[mid], _, _ = score(mid, "entropy_rl", b)                            # RL model
    fig, ax = plt.subplots(4, 2, figsize=(8, 9.8), sharex="row")
    for r, (mid, name) in enumerate(models):
        for c, (phase, data) in enumerate([("Before (SFT)", before[mid]), ("After (Entropy-RL)", after[mid])]):
            a = ax[r, c]
            a.hist(data["id"]["entropy"], bins=30, density=True, alpha=0.55, color=C["id"], label="ID")
            a.hist(data["near"]["entropy"], bins=30, density=True, alpha=0.55, color=C["ood"], label="near-OOD")
            a.set_yticks([])
            if r == 0:
                a.set_title(phase)
            if c == 0:
                a.set_ylabel(f"{name}\ndensity", fontsize=10)
            if r == 1:
                a.set_xlabel("mean sequence entropy")
    ax[0, 0].legend(fontsize=8)
    fig.suptitle("Entropy ID vs near-OOD: before (SFT) and after Entropy-RL calibration")
    fig.tight_layout(); fig.savefig("paper/fig_entropy_shift.pdf"); plt.close(fig)
    print("wrote paper/fig_entropy_shift.pdf (before/after)")

    # risk-coverage (Qwen entropy-RL)
    conf, corr = after["Qwen/Qwen2.5-0.5B"]["id"]["msp_conf"], after["Qwen/Qwen2.5-0.5B"]["id"]["correct"]
    cov, risk, aurc, _ = risk_coverage(conf, corr)
    fig, a = plt.subplots(figsize=(4.2, 3.4))
    a.plot(cov, risk, color=C["entropy"], lw=2, label=f"Entropy-RL (AURC={aurc:.3f})")
    a.set_xlabel("coverage"); a.set_ylabel("risk (error among answered)")
    a.set_title("Selective generation (Qwen2.5-0.5B)"); a.legend(fontsize=9); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("paper/fig_risk_coverage.pdf"); plt.close(fig)
    print("wrote paper/fig_risk_coverage.pdf")

    # distance scores on BART
    e_bart, e_qwen = after["facebook/bart-base"], after["Qwen/Qwen2.5-0.5B"]
    d_bart, dcfg, dckpt = score("facebook/bart-base", "distance_rl", b, want_embed=True)
    gmm = DualGMM.load(os.path.join(dckpt, "dual_gmm.pkl"))
    m, tok = _load_model(dcfg, dckpt)[:2][0], _load_model(dcfg, dckpt)[3]
    idtr = b.id_train.shuffle(seed=0).select(range(min(1500, len(b.id_train))))
    md = MahalanobisDetector().fit(np.concatenate(
        extract_embeddings(m, tok, idtr["text"], idtr["target"]), axis=1))
    dmin = {k: gmm.d_min(d_bart[k]["Z"], which="anchor") for k in ("id", "near")}
    mdsc = {k: md.score(d_bart[k]["Z"]) for k in ("id", "near")}

    # ROC
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
    for s, col, lab in [(e_bart, C["entropy"], "Entropy-RL"), ("msp", C["msp"], "MSP")]:
        pass
    f1, t1, a1 = roc_xy(e_bart["id"]["entropy"], e_bart["near"]["entropy"]); ax[0].plot(f1, t1, C["entropy"], label=f"Entropy-RL ({a1:.3f})")
    f2, t2, a2 = roc_xy(e_bart["id"]["msp_ood"], e_bart["near"]["msp_ood"]); ax[0].plot(f2, t2, C["msp"], label=f"MSP ({a2:.3f})")
    f3, t3, a3 = roc_xy(mdsc["id"], mdsc["near"]); ax[0].plot(f3, t3, C["mahal"], label=f"Mahal. ({a3:.3f})")
    f4, t4, a4 = roc_xy(dmin["id"], dmin["near"]); ax[0].plot(f4, t4, C["darl"], label=f"DARL ({a4:.3f})")
    ax[0].set_title("BART-base (enc-dec)")
    g1, h1, b1 = roc_xy(e_qwen["id"]["entropy"], e_qwen["near"]["entropy"]); ax[1].plot(g1, h1, C["entropy"], label=f"Entropy-RL ({b1:.3f})")
    g2, h2, b2 = roc_xy(e_qwen["id"]["msp_ood"], e_qwen["near"]["msp_ood"]); ax[1].plot(g2, h2, C["msp"], label=f"MSP ({b2:.3f})")
    ax[1].set_title("Qwen2.5-0.5B (decoder-only)")
    for a in ax:
        a.plot([0, 1], [0, 1], "k--", lw=0.7); a.set_xlabel("FPR"); a.legend(fontsize=8); a.grid(alpha=0.3)
    ax[0].set_ylabel("TPR")
    fig.suptitle("Near-OOD ROC: distance wins on enc-dec, entropy on decoder-only")
    fig.tight_layout(); fig.savefig("paper/fig_roc.pdf"); plt.close(fig)
    print("wrote paper/fig_roc.pdf")

    # d_min vs perplexity
    dm = np.concatenate([dmin["id"], dmin["near"]]); ppl = np.concatenate([d_bart["id"]["ppl"], d_bart["near"]["ppl"]])
    isood = np.concatenate([np.zeros(len(dmin["id"])), np.ones(len(dmin["near"]))]).astype(bool)
    rho = spearman(dm, ppl)
    fig, a = plt.subplots(figsize=(4.4, 3.6))
    a.scatter(dm[~isood], ppl[~isood], s=8, alpha=0.5, color=C["id"], label="ID")
    a.scatter(dm[isood], ppl[isood], s=8, alpha=0.5, color=C["ood"], label="near-OOD")
    a.set_xlabel("DARL $d_{\\min}$"); a.set_ylabel("perplexity")
    a.set_title(f"$d_{{\\min}}$ vs perplexity (BART), $\\rho$={rho:.2f}"); a.legend(fontsize=9); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("paper/fig_dmin_ppl.pdf"); plt.close(fig)
    print(f"wrote paper/fig_dmin_ppl.pdf (rho={rho:.3f})")

    peft_figure()


def peft_figure():
    """Entropy-RL across full/LoRA/prompt/prefix (CLINC150), from agg.csv -- no GPU."""
    df = pd.read_csv("paper/agg.csv")
    models = [("google-t5/t5-base", "T5-base"), ("gpt2", "GPT-2")]
    regs = [("full", "Full"), ("lora", "LoRA"), ("prompt", "Prompt"), ("prefix", "Prefix")]
    cols = {"full": "#0072B2", "lora": "#E69F00", "prompt": "#009E73", "prefix": "#CC79A7"}
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
    for j, (mid, mname) in enumerate(models):
        a = ax[j]; x = np.arange(len(regs))
        vals, errs, tps = [], [], []
        for reg, _ in regs:
            s = df[(df.model == mid) & (df.dataset == "clinc150") & (df.method == "entropy_rl")
                   & (df.ft_regime == reg)]
            v = s["near"].dropna(); tp = s["trainable_pct"].dropna()
            vals.append(v.mean() if len(v) else np.nan); errs.append(v.std() if len(v) else 0)
            tps.append(tp.mean() if len(tp) else (100.0 if reg == "full" else np.nan))
        bars = a.bar(x, vals, 0.6, yerr=errs, capsize=3, color=[cols[r] for r, _ in regs])
        for xi, (v, tp) in enumerate(zip(vals, tps)):
            if np.isfinite(v):
                a.text(xi, v + 0.012, f"{tp:.1f}\\%" if np.isfinite(tp) else "", ha="center", fontsize=7.5)
        a.set_xticks(x); a.set_xticklabels([l for _, l in regs], fontsize=9)
        a.set_title(mname); a.set_ylim(0.5, 1.0); a.grid(alpha=0.3, axis="y")
        if j == 0:
            a.set_ylabel("near-OOD AUROC")
    fig.suptitle("Entropy-RL PEFT: LoRA matches full FT; prompt/prefix underperform (labels = trainable \\%)")
    fig.tight_layout(); fig.savefig("paper/fig_peft.pdf"); plt.close(fig)
    print("wrote paper/fig_peft.pdf")


if __name__ == "__main__":
    main()
