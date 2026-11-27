"""Build the compact CABV workflow and certification-geometry figure."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "soict_siteconfound" / "manuscript" / "figures"


def workflow(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    labels = [
        "Declare target $Q$\nand site resolution",
        "Audit empirical\nsite--label support",
        r"Compute $\widehat{\Delta}_{O}$" + "\n" + r"and missing mass $\omega$",
        "Support-certify\nor report unresolved",
    ]
    ys = [0.82, 0.60, 0.38, 0.16]
    for idx, (label, y) in enumerate(zip(labels, ys)):
        box = FancyBboxPatch(
            (0.10, y - 0.075),
            0.80,
            0.15,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            linewidth=0.9,
            edgecolor="#2b5d7d",
            facecolor="#eef6fa",
        )
        ax.add_patch(box)
        ax.text(0.50, y, label, ha="center", va="center", fontsize=8.2)
        if idx < len(ys) - 1:
            ax.annotate(
                "",
                xy=(0.50, ys[idx + 1] + 0.083),
                xytext=(0.50, y - 0.083),
                arrowprops=dict(arrowstyle="->", color="#4c4c4c", lw=0.9),
            )
    ax.text(0.03, 0.98, "(a) Operational protocol", va="top", fontsize=9, weight="bold")


def geometry(ax):
    delta = 0.08
    x = np.linspace(-0.65, 0.65, 800)
    ymax = 0.55
    ax.set_xlim(-0.65, 0.65)
    ax.set_ylim(0, ymax)
    ax.axhspan(0, ymax, color="#eeeeee", zorder=0)

    upper_a = np.clip(x - delta, 0, ymax)
    upper_b = np.clip(-x - delta, 0, ymax)
    ax.fill_between(x, 0, upper_a, where=x > delta, color="#b8dfc4", alpha=0.95)
    ax.fill_between(x, 0, upper_b, where=x < -delta, color="#f3c0bd", alpha=0.95)

    pos = x >= delta
    neg = x <= -delta
    ax.plot(x[pos], x[pos] - delta, color="#267a3e", lw=1.4)
    ax.plot(x[neg], -x[neg] - delta, color="#a13b36", lw=1.4)
    ax.axvline(0, color="#777777", lw=0.6, ls=":")

    ax.text(0.40, 0.08, "certify A", color="#195d2e", fontsize=8.5, ha="center")
    ax.text(-0.40, 0.08, "certify B", color="#7e2925", fontsize=8.5, ha="center")
    ax.text(0, 0.34, "unresolved", color="#444444", fontsize=9, ha="center")
    ax.text(
        0.01,
        0.51,
        r"boundary: $|\widehat{\Delta}_{O}|=\omega+\delta$",
        fontsize=7.8,
        ha="center",
    )
    ax.set_xlabel(r"observed target contribution $\widehat{\Delta}_{O}$", fontsize=8.5)
    ax.set_ylabel(r"unsupported mass $\omega$", fontsize=8.5)
    ax.tick_params(labelsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(-0.64, 0.59, "(b) Support-decision geometry", va="top", fontsize=9, weight="bold")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7.2, 2.45))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.85, 1.55], wspace=0.33)
    workflow(fig.add_subplot(gs[0, 0]))
    geometry(fig.add_subplot(gs[0, 1]))
    fig.subplots_adjust(left=0.035, right=0.985, top=0.88, bottom=0.22)
    fig.savefig(OUT / "fig_cabv_protocol_geometry.pdf")
    fig.savefig(OUT / "fig_cabv_protocol_geometry.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
