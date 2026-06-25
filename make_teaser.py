#!/usr/bin/env python
"""make_teaser.py -> paper/fig_teaser.pdf  (wide double-column banner)

Horizontal page-2 teaser: a short-text input flows left-to-right through a small
generative LM with RL calibration; two complementary in-model signals (token entropy,
Mahalanobis d_min) drive selective generation -- answer when confident (ID), abstain
when OOD -- with no separate detector. Sized for a full-textwidth figure*.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BLUE, ORANGE, GREEN, RED, GREY = "#0072B2", "#E69F00", "#1b9e77", "#D55E00", "#555555"
fig, ax = plt.subplots(figsize=(10.0, 2.5)); ax.set_xlim(0, 30); ax.set_ylim(0, 6); ax.axis("off")


def box(x, y, w, h, txt, fc, ec="#333", fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.2",
                 fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal")


def arrow(x0, y0, x1, y1, color="#333"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13,
                 color=color, lw=1.7))


# 1) input
box(0.2, 2.3, 4.0, 1.4, "short-text input\n(intent query,\n5--11 tokens)", "#eef3f8", fs=8.5)
arrow(4.2, 3.0, 5.3, 3.0)
# 2) model
box(5.3, 2.2, 4.4, 1.6, "generative LM\n($\\leq$1.1B)\n+ RL calibration", "#dce8f5", fs=8.7, bold=True)
# 3) two signals (stacked)
arrow(9.7, 3.4, 10.9, 4.3); arrow(9.7, 2.6, 10.9, 1.7)
box(10.9, 3.7, 6.6, 1.5, "Entropy-aware: token entropy $\\mathcal{H}(y)$", "#fdf0dd", ec=ORANGE, fs=8.5)
box(10.9, 0.8, 6.6, 1.5, "Distance-aware (DARL): $d_{\\min}$ (Mahalanobis)", "#e3f0e8", ec=GREEN, fs=8.5)
ax.text(14.2, 5.35, "best on decoder-only models", color=ORANGE, ha="center", fontsize=7)
ax.text(14.2, 0.45, "best on encoder--decoder models", color=GREEN, ha="center", fontsize=7)
# 4) selective generation
arrow(17.5, 4.4, 18.7, 3.4); arrow(17.5, 1.6, 18.7, 2.6)
box(18.7, 2.1, 5.6, 1.8, "selective\ngeneration\n(no separate\nOOD detector)", "#f2f2f2", fs=8.5, bold=True)
# 5) outcomes
arrow(24.3, 3.4, 25.5, 4.2); arrow(24.3, 2.6, 25.5, 1.8)
box(25.5, 3.7, 4.3, 1.4, "ID:\nanswer \u2713", "#e6f4ec", ec=GREEN, fs=9, bold=True)
box(25.5, 0.9, 4.3, 1.4, "OOD:\nabstain \u2717", "#fbe8e0", ec=RED, fs=9, bold=True)

fig.savefig("paper/fig_teaser.pdf", bbox_inches="tight"); plt.close(fig)
print("wrote paper/fig_teaser.pdf")
