#!/usr/bin/env python
"""make_darl_concept.py -> paper/fig_darl_concept.pdf

High-level schematic of Distance-Aware RL (DARL): a Gaussian-mixture manifold over
ID embeddings (dual anchor/target), with the RL reward pulling ID embeddings toward the
manifold and pushing OOD embeddings away, closed by the policy-gradient loop.
Pure matplotlib (no model), colorblind-safe.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
import numpy as np

C_ID, C_OOD, C_ANCHOR, C_TARGET = "#0072B2", "#D55E00", "#009E73", "#56B4E9"
fig, ax = plt.subplots(figsize=(13, 3.2))
ax.set_xlim(0, 13); ax.set_ylim(0, 4.0); ax.axis("off")

# ---------- Panel A: embedding space with GMM manifold ----------
axL = fig.add_axes([0.02, 0.08, 0.40, 0.86]); axL.set_xlim(-3, 3); axL.set_ylim(-2.6, 2.6); axL.axis("off")
axL.set_title("(a) Embedding space + dual GMM manifold", fontsize=11)
rng = np.random.default_rng(0)
comps = [(-0.9, 0.5, 1.0, 0.6, 20), (0.9, -0.4, 0.9, 0.7, -15), (0.1, 1.1, 0.7, 0.5, 60)]
for (mx, my, w, h, an) in comps:
    axL.add_patch(Ellipse((mx, my), w*2.4, h*2.4, angle=an, fc=C_ID, ec=C_ANCHOR, alpha=0.16, lw=2))
    axL.add_patch(Ellipse((mx, my), w*2.4, h*2.4, angle=an, fc="none", ec=C_TARGET, ls="--", lw=1.6))
    pts = rng.multivariate_normal([mx, my], [[ (w*0.5)**2,0],[0,(h*0.5)**2]], 14)
    axL.scatter(pts[:,0], pts[:,1], s=10, color=C_ID, alpha=0.8, zorder=3)
# ID pull arrows
for (mx,my,w,h,an) in comps[:2]:
    axL.add_patch(FancyArrowPatch((mx+1.4, my+0.9),(mx+0.5,my+0.3), arrowstyle="-|>",
                  mutation_scale=12, color=C_ANCHOR, lw=1.6))
# OOD points + push arrows
ood = np.array([[2.4,1.9],[-2.5,-1.8],[2.6,-1.9]])
axL.scatter(ood[:,0], ood[:,1], s=42, marker="X", color=C_OOD, zorder=4, label="OOD")
for p in ood:
    axL.add_patch(FancyArrowPatch((p[0]*0.55,p[1]*0.55),(p[0],p[1]), arrowstyle="-|>",
                  mutation_scale=13, color=C_OOD, lw=1.8))
axL.scatter([],[],s=10,color=C_ID,label="ID embeddings")
axL.plot([],[],color=C_ANCHOR,lw=2,label="anchor GMM $G_A$ (frozen)")
axL.plot([],[],color=C_TARGET,ls="--",lw=1.6,label="target GMM $G_T$ (EMA/$K_{sync}$)")
axL.legend(loc="lower center", bbox_to_anchor=(0.5,-0.16), ncol=2, fontsize=7.5, frameon=False)
axL.text(-2.0,1.9,"push OOD out\n($d_{\\min}$ large)",color=C_OOD,fontsize=8.5,ha="center")
axL.text(0.0,-2.35,"pull ID in ($d_{\\min}\\leq\\tau_d$)",color=C_ANCHOR,fontsize=8.5,ha="center")

# ---------- Panel B: RL reward loop ----------
axR = fig.add_axes([0.46, 0.08, 0.52, 0.86]); axR.set_xlim(0, 10); axR.set_ylim(0.3, 4.1); axR.axis("off")
axR.set_title("(b) Distance-aware RL loop", fontsize=11)

def box(x, y, w, h, txt, fc="#f2f2f2", ec="#333"):
    axR.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12",
                  fc=fc, ec=ec, lw=1.4)); axR.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=9)

box(0.2, 2.2, 2.3, 1.0, "Policy $\\pi_{\\theta,\\phi}$\n(LM + temp head)", fc="#dce8f5")
box(3.1, 2.2, 2.0, 1.0, "sample $(y,\\tau)$\nembed $z$", fc="#f2f2f2")
box(5.7, 3.1, 4.1, 0.9, "$d_{\\min}=\\min(d_{G_A},d_{G_T})$", fc="#e3f0e8")
box(5.7, 1.7, 4.1, 1.0, "$R=q(y)-\\lambda_d[d_{\\min}-\\tau_d]_+$\n$-\\,\\lambda_e[\\mathcal{H}(y)-\\tau_e]_+$", fc="#fdeee2")
for (x0, y0, x1, y1) in [(2.5, 2.7, 3.1, 2.7), (5.1, 2.9, 5.7, 3.4), (7.75, 3.1, 7.75, 2.7)]:
    axR.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, color="#333", lw=1.5))
# reward -> policy feedback: rectangular (orthogonal) routing below the boxes
fb = "#888"
axR.plot([6.5, 6.5], [1.7, 1.05], color=fb, lw=1.5)        # down from reward box
axR.plot([6.5, 1.35], [1.05, 1.05], color=fb, lw=1.5)      # left along bottom lane
axR.add_patch(FancyArrowPatch((1.35, 1.05), (1.35, 2.2), arrowstyle="-|>",
              mutation_scale=14, color=fb, lw=1.5))          # up into policy box
axR.text(3.9, 0.7, "policy-gradient update (self-critical)", color="#666", fontsize=8, ha="center")

fig.savefig("paper/fig_darl_concept.pdf", bbox_inches="tight"); plt.close(fig)
print("wrote paper/fig_darl_concept.pdf")
