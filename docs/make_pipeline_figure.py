"""Pipeline diagram for the report (figures/pipeline.png)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
fig, ax = plt.subplots(figsize=(11, 3.3))
ax.set_xlim(0, 11); ax.set_ylim(0, 3.3); ax.axis("off")
boxes = [
    (0.1, "Target", "Load Z_L(f0), RL goal,\nbandwidth  -or-\nfilter spec / reference .s2p", "#e8eef7"),
    (2.3, "Generative model", "Mixture density network\n(8 Gaussian components)\n~0.1 ms, numpy only", "#d6e4f5"),
    (4.5, "64 candidates", "8 most likely designs\n+ 56 random draws\n(one parallel batch)", "#d6e4f5"),
    (6.7, "Exact simulation", "ABCD circuit model:\nQ-limited parts, dispersive\nlossy microstrip", "#e2f0e2"),
    (8.9, "Verified designs", "Pass/fail mask, distinct\nfamilies, MC yield,\nBOM + .s2p export", "#e2f0e2"),
]
for x, title, body, c in boxes:
    ax.add_patch(FancyBboxPatch((x, 0.55), 1.95, 2.2, boxstyle="round,pad=0.04,rounding_size=0.12", fc=c, ec="#33507a", lw=1.2))
    ax.text(x + 0.975, 2.45, title, ha="center", va="center", fontsize=10.5, weight="bold", color="#1f3550")
    ax.text(x + 0.975, 1.45, body, ha="center", va="center", fontsize=8.6, color="#222")
for x in (2.08, 4.28, 6.48, 8.68):
    ax.annotate("", xy=(x + 0.2, 1.65), xytext=(x, 1.65), arrowprops=dict(arrowstyle="-|>", color="#33507a", lw=1.6))
ax.annotate("", xy=(5.5, 0.5), xytext=(7.65, 0.5),
            arrowprops=dict(arrowstyle="-|>", color="#b05a00", lw=1.3, connectionstyle="arc3,rad=-0.25", ls="--"))
ax.text(6.6, 0.08, "only if nothing passes: short Nelder-Mead polish from the 3 best candidates", ha="center",
        fontsize=8.3, color="#b05a00")
fig.tight_layout(); fig.savefig(ROOT / "figures/pipeline.png", dpi=170); plt.close(fig)
print("figures/pipeline.png")
