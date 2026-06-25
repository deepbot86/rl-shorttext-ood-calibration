#!/usr/bin/env python
"""Generate entropy distribution figure for decoder-only models (GPT-2, Qwen, OLMo).

Shows ID vs near-OOD entropy distributions before (SFT) and after (Entropy-RL),
using log1p transform on entropy values for clearer visual separation.

Output: paper/fig_entropy_decoder_only.pdf
"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from calib.config import load_config
from calib.data import load_bundle
from calib.eval import _generate_split, _load_model
from calib.train.sft import sft_checkpoint_path

CACHE = "/home/ec2-user/SageMaker/maestro_eval/cache_dir"
RUNS = "runs"

MODELS = [
    ("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B"),
    ("allenai/OLMo-2-0425-1B-Instruct", "OLMo-2-1B-Instruct"),
    ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "TinyLlama-1.1B"),
]

# Colors: blue for ID, orange-red for OOD
C_ID = "#2166AC"
C_OOD = "#B2182B"


def _cfg(model, method):
    return load_config(overrides={"model": model, "dataset": "clinc150", "method": method,
                                  "seed": 0, "cache_dir": CACHE, "output_root": RUNS,
                                  "max_input_len": 64, "max_target_len": 12})


def score(model, method, bundle, checkpoint=None):
    cfg = _cfg(model, method)
    ckpt = checkpoint or os.path.join(RUNS, cfg.exp_id, "model")
    m, base, gen, tok, family, device = _load_model(cfg, ckpt)
    out = {}
    for name, ds in [("id", bundle.id_test), ("ood", bundle.near_ood_test)]:
        g = _generate_split(gen, base, tok, ds["text"], cfg.task_token, family, device, cfg)
        out[name] = g["entropy"]
    return out


def sft_ckpt(model):
    return sft_checkpoint_path(_cfg(model, "baselines"))


def make_figure():
    bundle = load_bundle("clinc150", CACHE, seed=0, max_test=400)

    # Collect entropy arrays
    data = {}
    for mid, label in MODELS:
        print(f"Scoring {label}...")
        sft_path = sft_ckpt(mid)
        data[mid] = {
            "sft": score(mid, "baselines", bundle, checkpoint=sft_path),
            "rl": score(mid, "entropy_rl", bundle),
        }
        print(f"  SFT  ID median={np.median(data[mid]['sft']['id']):.4f}, OOD median={np.median(data[mid]['sft']['ood']):.4f}")
        print(f"  RL   ID median={np.median(data[mid]['rl']['id']):.4f}, OOD median={np.median(data[mid]['rl']['ood']):.4f}")

    # --- Plot: 3 rows (models) x 2 cols (before/after) ---
    # --- Plot: 3 rows (models) x 2 cols (before/after) ---
    # Sized for a SINGLE column (~3.3in wide); fonts tuned to stay legible.
    fig, axes = plt.subplots(3, 2, figsize=(3.4, 4.4), sharex="row")
    legend_handles = None

    for row, (mid, label) in enumerate(MODELS):
        for col, (phase, phase_label) in enumerate([("sft", "Before (SFT)"), ("rl", "After Entropy-RL")]):
            ax = axes[row, col]
            id_ent = data[mid][phase]["id"]
            ood_ent = data[mid][phase]["ood"]

            # log1p transform for better spread visualization
            id_log = np.log1p(id_ent)
            ood_log = np.log1p(ood_ent)

            # KDE for smooth curves
            xmin = min(id_log.min(), ood_log.min()) - 0.05
            xmax = max(id_log.max(), ood_log.max()) + 0.05
            xs = np.linspace(xmin, xmax, 300)

            if id_log.std() > 1e-8:
                kde_id = gaussian_kde(id_log, bw_method=0.3)
                ax.fill_between(xs, kde_id(xs), alpha=0.35, color=C_ID, label="ID (in-distribution)")
                ax.plot(xs, kde_id(xs), color=C_ID, lw=1.2)
            else:
                ax.axvline(id_log.mean(), color=C_ID, lw=1.5, label="ID (in-distribution)")

            if ood_log.std() > 1e-8:
                kde_ood = gaussian_kde(ood_log, bw_method=0.3)
                ax.fill_between(xs, kde_ood(xs), alpha=0.35, color=C_OOD, label="OOD (near-OOD)")
                ax.plot(xs, kde_ood(xs), color=C_OOD, lw=1.2)
            else:
                ax.axvline(ood_log.mean(), color=C_OOD, lw=2, label="OOD (near-OOD)")

            # Capture handles once for a single shared legend
            if legend_handles is None:
                legend_handles, legend_labels = ax.get_legend_handles_labels()

            ax.set_yticks([])
            ax.tick_params(axis="x", labelsize=6)
            if row == 0:
                ax.set_title(phase_label, fontsize=8, fontweight="bold", pad=3)
            if col == 0:
                ax.set_ylabel(label, fontsize=7.5, fontweight="bold")
            if row == len(MODELS) - 1:
                ax.set_xlabel("log(1 + mean seq. entropy)", fontsize=6.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_visible(False)

            # Add Cohen's d annotation (top-right corner, away from the ID peak)
            if id_log.std() > 1e-8 and ood_log.std() > 1e-8:
                pooled_std = np.sqrt((id_log.std()**2 + ood_log.std()**2) / 2)
                if pooled_std > 1e-8:
                    d = (ood_log.mean() - id_log.mean()) / pooled_std
                    ax.text(0.95, 0.90, f"$d$={d:.2f}", transform=ax.transAxes,
                            fontsize=6.5, ha="right", va="top",
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="gray",
                                      alpha=0.8, lw=0.4))

    # Shared legend as a horizontal strip at the very bottom (no overlap, no wasted
    # top band). Plots are packed right under the title.
    fig.legend(legend_handles, legend_labels, loc="lower center",
               bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=6.5, frameon=False,
               columnspacing=1.2, handlelength=1.2, handletextpad=0.4)

    fig.suptitle("Entropy-RL Calibration on Decoder-Only Models\n(CLINC150, near-OOD; $d$ = Cohen's $d$)",
                 fontsize=8, fontweight="bold", y=0.99)
    # Title -> plot grid (minimal gap) -> x-labels -> bottom legend strip.
    fig.subplots_adjust(top=0.875, bottom=0.11, left=0.115, right=0.975, hspace=0.45, wspace=0.12)

    out_path = "paper/fig_entropy_decoder_only.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    make_figure()
