"""Generate publication-ready 2-panel figure for Budgeted Audit and Comparative Contradiction."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results/revision_v5/e8_final_verified"
FIG_DIR = ROOT / "manuscript/figures"

FIG_DIR.mkdir(parents=True, exist_ok=True)

# Publication styling for Springer CCIS / LNCS.
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 7.5,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.2,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "lines.linewidth": 1.4,
    "figure.dpi": 300,
})

LNCS_LINEWIDTH_IN = 4.804

def plot_budget_and_contradiction():
    df_fig = pd.read_csv(RESULTS / "figure_data.csv")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(LNCS_LINEWIDTH_IN, 1.70),
        gridspec_kw={"wspace": 0.36}, layout="constrained",
    )

    # --- PANEL A: Acquisition Trajectories (k=5) ---
    df_p = df_fig[df_fig["target"] == "primary_uniform_center_label"]

    policies = [
        ("missing_cell_prioritized", "Missing-first", "#0E8388", "-"),
        ("target_weighted", "Target-weighted", "#E67E22", "--"),
        ("uniform_cells", "Uniform-cell", "#2980B9", "-."),
        ("uniform_groups", "Uniform-group", "#7F8C8D", ":"),
    ]

    for pol_key, pol_name, col, ls in policies:
        part5 = df_p[(df_p["mask_size"] == 5) & (df_p["policy"] == pol_key)].sort_values("step")
        ax1.plot(part5["step"], part5["mean_primary_width"], label=f"{pol_name}",
                 color=col, linestyle=ls, marker="o" if pol_key == "missing_cell_prioritized" else None,
                 markersize=3.0, alpha=0.9)

    ax1.set_xlabel("Acquisition budget (slides $b$)")
    ax1.set_ylabel("Uncertainty width $W$")
    ax1.set_title("(a) Uncertainty Descent ($k=5$)", fontweight="bold", loc="center")
    ax1.set_xlim(-0.3, 10.3)
    ax1.set_ylim(-0.02, 0.55)
    ax1.set_xticks(np.arange(0, 11, 2))
    ax1.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9,
               loc="upper right", borderpad=0.3, labelspacing=0.25, handlelength=1.4, handletextpad=0.4)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(True, linestyle=":", alpha=0.4)

    # --- PANEL B: Ranking Contradiction vs Mask Size k ---
    k_vals = np.array([1, 2, 3, 5])
    contradiction_standardized = np.array([0.0, 4.44, 15.00, 21.03])
    contradiction_pooled = np.array([0.0, 2.22, 5.00, 11.90])
    contradiction_cabv = np.array([0.0, 0.0, 0.0, 0.0])

    x = np.arange(len(k_vals))
    width = 0.25

    ax2.bar(x - width, contradiction_standardized, width, label="Standardized",
            color="#C0392B", alpha=0.85)
    ax2.bar(x, contradiction_pooled, width, label="Pooled",
            color="#7F8C8D", alpha=0.85)
    ax2.bar(x + width, contradiction_cabv, width, label="CABV",
            color="#27AE60", alpha=0.9)

    ax2.set_xlabel("Absent cells ($k$)")
    ax2.set_ylabel("Contradiction rate (%)")
    ax2.set_title("(b) Contradiction vs. $k$", fontweight="bold", loc="center")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"$k={k}$" for k in k_vals])
    ax2.set_ylim(0, 26.0)
    ax2.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9,
               loc="upper left", borderpad=0.3, labelspacing=0.25, handlelength=1.4, handletextpad=0.4)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(True, linestyle=":", alpha=0.4, axis="y")

    # Clean, uncrowded annotation for CABV 0% decisions across all masks
    ax2.text(0.97, 0.50, "CABV: 0% decided\n(abstains in all 427 masks)",
             transform=ax2.transAxes, ha="right", va="center",
             fontsize=6.8, color="#145A32", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.28", fc="#EAFAF1", ec="#27AE60", lw=0.7))

    pdf_out = FIG_DIR / "fig_budget_curves.pdf"
    png_out = FIG_DIR / "fig_budget_curves.png"
    fig.savefig(pdf_out)
    fig.savefig(png_out, dpi=300)
    plt.close(fig)
    print(f"Successfully saved {pdf_out} and {png_out}")

if __name__ == "__main__":
    plot_budget_and_contradiction()
