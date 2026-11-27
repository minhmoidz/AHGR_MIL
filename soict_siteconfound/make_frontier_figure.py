#!/usr/bin/env python3
"""Build the CABV certification-frontier figure from frozen artifacts."""

from __future__ import annotations

import csv
from decimal import Decimal
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
TARGET_ARTIFACT = ROOT / "results/revision_target_q/pairwise_target_sensitivity.csv"
MASK_ARTIFACT = ROOT / "results/pilot_camelyon_mask_audit.csv"
OUT_DIR = ROOT / "manuscript/figures"
DELTA = Decimal("0.01")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


target_rows = read_rows(TARGET_ARTIFACT)
mask_rows = read_rows(MASK_ARTIFACT)


def tcga_point(target_name: str, label: str) -> dict[str, object]:
    matches = [
        row
        for row in target_rows
        if row["target_name"] == target_name
        and row["model_a"] == "MIL-A"
        and row["model_b"] == "MIL-B"
    ]
    assert len(matches) == 1
    row = matches[0]
    omega = Decimal(row["fold_mixture_missing_mass"])
    contribution = abs(Decimal(row["observed_contribution"]))
    return {
        "label": label,
        "omega": omega,
        "contribution": contribution,
        "source": TARGET_ARTIFACT,
        "calculation": "artifact fold_mixture_missing_mass; abs(observed_contribution)",
        "group": "TCGA fold mixture",
    }


points: list[dict[str, object]] = [
    tcga_point("Q_uniform_raw", "TCGA raw TSS"),
    tcga_point("Q_uniform_institution", "TCGA institution"),
]

# The frozen PathoROB audit stores the complete-reference contrast as
# oracle_truth in every row. It equals 0.053 at manuscript precision.
complete = Decimal(mask_rows[0]["oracle_truth"])
assert complete.quantize(Decimal("0.001")) == Decimal("0.053")
points.append(
    {
        "label": "PathoROB complete",
        "omega": Decimal("0"),
        "contribution": abs(complete),
        "source": MASK_ARTIFACT,
        "calculation": "abs(oracle_truth); rounds to 0.053",
        "group": "PathoROB complete",
    }
)

# Deterministic representatives: the first frozen row for each reported mask size.
for mask_size in ("1", "2", "3", "5"):
    row = next(row for row in mask_rows if row["mask_size"] == mask_size)
    omega = Decimal(row["missing_mass"])
    lower = Decimal(row["sa_lower"])
    upper = Decimal(row["sa_upper"])
    contribution = abs((lower + upper) / Decimal("2"))
    assert abs((upper - lower) / Decimal("2") - omega) < Decimal("1e-14")
    assert row["decision_sa"] == "UNRESOLVED"
    points.append(
        {
            "label": f"PathoROB mask k={mask_size}",
            "short_label": f"k={mask_size}",
            "omega": omega,
            "contribution": contribution,
            "source": MASK_ARTIFACT,
            "calculation": f"first mask_size={mask_size} row; abs((sa_lower+sa_upper)/2)",
            "group": "PathoROB masks",
        }
    )

for point in points:
    point["gamma"] = point["contribution"] - point["omega"] - DELTA

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 13,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
    }
)

fig, ax = plt.subplots(figsize=(6.4, 2.15), constrained_layout=True)
x = np.linspace(0.0, 0.68, 400)
boundary = x + float(DELTA)
ax.fill_between(x, 0.0, boundary, color="0.92", zorder=0)
ax.plot(x, boundary, color="black", linewidth=1.1, zorder=2)

styles = {
    "TCGA fold mixture": dict(marker="o", facecolors="white", edgecolors="black", s=34),
    "PathoROB complete": dict(marker="s", facecolors="black", edgecolors="black", s=34),
    "PathoROB masks": dict(marker="^", facecolors="0.65", edgecolors="black", s=31),
}
for group, style in styles.items():
    group_points = [point for point in points if point["group"] == group]
    ax.scatter(
        [float(point["omega"]) for point in group_points],
        [float(point["contribution"]) for point in group_points],
        label=group,
        linewidths=0.8,
        zorder=4,
        **style,
    )

offsets = {
    "TCGA raw TSS": (-58, 18),
    "TCGA institution": (-35, 25),
    "PathoROB complete": (8, 13),
}
mask_offsets = {"1": (5, 8), "2": (6, 12), "3": (6, 8), "5": (6, 12)}
for point in points:
    if point["group"] == "PathoROB masks":
        mask_size = point["short_label"].split("=")[1]
        ax.annotate(
            point["short_label"],
            (float(point["omega"]), float(point["contribution"])),
            xytext=mask_offsets[mask_size],
            textcoords="offset points",
            fontsize=0,
            alpha=0,
        )
    else:
        ax.annotate(
            point["label"],
            (float(point["omega"]), float(point["contribution"])),
            xytext=offsets[point["label"]],
            textcoords="offset points",
            fontsize=0,
            alpha=0,
        )

# Show gamma only as a vertical coordinate difference, not Euclidean distance.
complete_y = float(complete)
boundary_y = float(DELTA)
arrow_x = 0.025
ax.annotate(
    "",
    xy=(arrow_x, complete_y),
    xytext=(arrow_x, boundary_y),
    arrowprops=dict(arrowstyle="<->", color="0.25", linewidth=0.8),
    zorder=3,
)
ax.text(arrow_x + 0.008, (complete_y + boundary_y) / 2, r"$\gamma$", va="center", fontsize=12)

ax.text(0.27, 0.57, "Certified", fontsize=12, fontweight="semibold")
ax.text(0.45, 0.16, "Unresolved", fontsize=12, fontweight="semibold", color="0.25")
ax.text(
    0.42,
    0.455,
    r"$|\widehat{\Delta}_{\mathcal{O}}|=\omega+0.01$",
    rotation=28,
    transform_rotates_text=True,
    fontsize=11.5,
)

ax.set_xlim(-0.012, 0.68)
ax.set_ylim(0.0, 0.70)
ax.set_xticks(np.arange(0.0, 0.7, 0.1))
ax.set_yticks(np.arange(0.0, 0.8, 0.1))
ax.set_xlabel(r"Unsupported target mass $\omega$")
ax.set_ylabel(r"$|\widehat{\Delta}_{\mathcal{O}}|$")
ax.legend(loc="upper left", frameon=False, handletextpad=0.5, borderaxespad=0.4)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.tick_params(direction="out", length=3, width=0.7)

OUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_DIR / "fig_certification_frontier.pdf", bbox_inches="tight")
fig.savefig(OUT_DIR / "fig_certification_frontier.png", dpi=300, bbox_inches="tight")

print("label,omega,abs_delta_hat_O,delta,gamma")
for point in points:
    print(
        f'{point["label"]},{point["omega"]},{point["contribution"]},'
        f'{DELTA},{point["gamma"]}'
    )
