#!/usr/bin/env python
"""make_banner.py — render the README hero/banner image (assets/banner.png).

A self-contained matplotlib figure summarising the paper's core idea:
one short-text generative model, two in-model RL calibrators (entropy-aware
and distance-aware / DARL), and the architecture-complementary finding.

    python make_banner.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "banner.png")

# palette
INK = "#1b2430"
MUTED = "#5b6b7b"
TEAL = "#0e7c86"
TEAL_BG = "#e3f2f3"
AMBER = "#c2710c"
AMBER_BG = "#fbeede"
LINE = "#c8d2dc"


def rbox(ax, x, y, w, h, fc, ec, lw=1.5):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=lw, edgecolor=ec, facecolor=fc, mutation_aspect=1))


def arrow(ax, x1, y1, x2, y2, color=MUTED, lw=2.2):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16,
        lw=lw, color=color, shrinkA=0, shrinkB=0))


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 5.8), dpi=200)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.8)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # ── title block ────────────────────────────────────────────────────────
    ax.text(0.30, 5.48, "Calibrating Short-Text Generative Models for OOD Detection",
            fontsize=18.5, fontweight="bold", color=INK, va="center")
    ax.text(0.30, 5.04, "with Reinforcement Learning",
            fontsize=18.5, fontweight="bold", color=INK, va="center")
    ax.text(0.32, 4.60,
            "One model, two reflexes — in-model calibration that answers when confident "
            "and abstains when out-of-distribution, with no bolt-on OOD detector.",
            fontsize=10.5, color=MUTED, va="center", style="italic")
    ax.add_line(plt.Line2D([0.30, 11.6], [4.28, 4.28], color=LINE, lw=1.2))

    # ── center: the shared model ───────────────────────────────────────────
    rbox(ax, 0.55, 1.78, 2.5, 1.0, "#eef3f8", INK, lw=1.8)
    ax.text(1.80, 2.46, "Short-text input", fontsize=10, color=MUTED, ha="center")
    ax.text(1.80, 2.10, "SFT generative LM", fontsize=12.5, color=INK,
            ha="center", fontweight="bold")
    ax.text(1.80, 1.45, '"wireless earbuds"  →  label', fontsize=9, color=MUTED,
            ha="center", style="italic")

    # ── two calibrators ────────────────────────────────────────────────────
    # entropy-aware (decoder-only)
    rbox(ax, 3.85, 2.55, 3.55, 1.45, AMBER_BG, AMBER, lw=1.8)
    ax.text(5.62, 3.74, "Entropy-Aware RL", fontsize=13, color=AMBER,
            ha="center", fontweight="bold")
    ax.text(5.62, 3.34, "learns a temperature head: low entropy on ID,",
            fontsize=8.8, color=INK, ha="center")
    ax.text(5.62, 3.08, "high entropy / abstain on OOD",
            fontsize=8.8, color=INK, ha="center")
    ax.text(5.62, 2.74, "best for  decoder-only  models",
            fontsize=9, color=AMBER, ha="center", fontweight="bold")

    # distance-aware (encoder-decoder)
    rbox(ax, 3.85, 0.70, 3.55, 1.45, TEAL_BG, TEAL, lw=1.8)
    ax.text(5.62, 1.89, "Distance-Aware RL  (DARL)", fontsize=13, color=TEAL,
            ha="center", fontweight="bold")
    ax.text(5.62, 1.49, "Mahalanobis reward over a Gaussian-mixture",
            fontsize=8.8, color=INK, ha="center")
    ax.text(5.62, 1.23, "manifold; dual anchor/target (Double-DQN style)",
            fontsize=8.8, color=INK, ha="center")
    ax.text(5.62, 0.89, "best for  encoder-decoder  models",
            fontsize=9, color=TEAL, ha="center", fontweight="bold")

    arrow(ax, 3.07, 2.45, 3.83, 3.05, color=AMBER)
    arrow(ax, 3.07, 2.10, 3.83, 1.55, color=TEAL)

    # ── right: selective generation outcome ─────────────────────────────────
    rbox(ax, 8.05, 1.55, 3.55, 1.55, "#f4f7fa", INK, lw=1.6)
    ax.text(9.82, 2.84, "Selective generation", fontsize=12, color=INK,
            ha="center", fontweight="bold")
    ax.text(8.30, 2.40, "● ID query", fontsize=9.5, color=TEAL, ha="left")
    ax.text(11.35, 2.40, "answer", fontsize=9.5, color=INK, ha="right",
            fontweight="bold")
    ax.text(8.30, 2.04, "● OOD query", fontsize=9.5, color=AMBER, ha="left")
    ax.text(11.35, 2.04, "abstain", fontsize=9.5, color=INK, ha="right",
            fontweight="bold")
    ax.text(9.82, 1.72, "no separate OOD module at inference", fontsize=8,
            color=MUTED, ha="center", style="italic")

    arrow(ax, 7.42, 3.05, 8.03, 2.55, color=MUTED)
    arrow(ax, 7.42, 1.55, 8.03, 2.10, color=MUTED)

    # ── bottom strip: scope / eval ──────────────────────────────────────────
    ax.add_line(plt.Line2D([0.30, 11.6], [0.46, 0.46], color=LINE, lw=1.2))
    ax.text(0.30, 0.22,
            "9 backbones (124M–1.5B) · BART · T5 · GPT-2 · Qwen2.5 · OPT · Pythia · "
            "SmolLM2 · TinyLlama · OLMo-2",
            fontsize=8.3, color=MUTED, va="center")
    ax.text(11.6, 0.22,
            "CLINC150 · Banking77 · near+far OOD · 3 seeds",
            fontsize=8.3, color=MUTED, va="center", ha="right")

    fig.savefig(OUT, bbox_inches="tight", facecolor="white", pad_inches=0.12)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
