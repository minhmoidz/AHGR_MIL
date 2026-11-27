"""Generate publication-quality fig_final_acquisition.pdf for SOICT/Springer manuscript."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGS = ROOT / "manuscript" / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 11.5,
    "axes.titlesize": 12,
    "legend.fontsize": 10.0,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

curves = pd.read_csv(RESULTS / "decision_extension/curves.csv")
curves = curves[curves.mask_size == 5]

fig, ax = plt.subplots(figsize=(7.0, 2.6))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

POLICIES = [
    ("mass_greedy", "Mass-greedy", "-", "o", "#793F8D", 2.5, 6.0),
    ("missing_cell_prioritized", "Missing-first", "--", "s", "#0E7490", 2.3, 5.5),
    ("uniform_cells", "Uniform-cell", "-.", "^", "#2563EB", 2.1, 5.8),
    ("target_weighted", "Target-weighted", ":", "D", "#D97706", 2.1, 5.2),
    ("uniform_groups", "Uniform-slide", (0, (3, 1, 1, 1)), "v", "#4B5563", 2.1, 5.8),
]

for key, label, style, marker, color, lw, ms in POLICIES:
    p = curves[curves.policy == key].sort_values("budget")
    ax.plot(
        p.budget, 100 * p.resolution,
        linestyle=style, marker=marker, markersize=ms, markevery=1,
        color=color, label=label, lw=lw, alpha=0.95
    )

ax.set_xlabel(r"Slides revealed (budget $\mathit{b}$)", labelpad=4)
ax.set_ylabel("Support-certified\ncomparisons (%)", labelpad=6)
ax.set_xlim(-0.2, 10.3)
ax.set_ylim(-0.5, 21.5)
ax.set_xticks(range(0, 11, 2))
ax.set_yticks(range(0, 25, 5))

# Subtle academic grid
ax.grid(True, linestyle="--", alpha=0.4, color="#CBD5E1", zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.spines["left"].set_color("#475569")
ax.spines["bottom"].set_color("#475569")
ax.tick_params(colors="#1E293B")

leg = ax.legend(
    frameon=True,
    facecolor="white",
    edgecolor="#CBD5E1",
    framealpha=0.95,
    loc="upper left",
    borderpad=0.4,
    labelspacing=0.28,
)
leg.get_frame().set_linewidth(0.8)

plt.subplots_adjust(left=0.10, right=0.98, top=0.90, bottom=0.18)

fig.savefig(FIGS / "fig_final_acquisition.pdf", bbox_inches="tight", pad_inches=0.03)
fig.savefig(FIGS / "fig_final_acquisition.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
plt.close(fig)
print("Saved substantially enlarged fig_final_acquisition.pdf and png successfully.")
