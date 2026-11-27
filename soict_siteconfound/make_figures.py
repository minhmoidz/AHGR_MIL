"""Create paper-ready plots from generated audit artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {"real": "#176B87", "null": "#B4B4B3", "hier": "#176B87", "ier": "#DA7C30"}


def save(fig, root: Path, name: str):
    fig.tight_layout()
    fig.savefig(root / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(root / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def site_probe(results: Path, figures: Path):
    folds = pd.read_csv(results / "site_probe_folds.csv")
    real = folds[~folds.shuffled].groupby("cohort").balanced_accuracy.agg(["mean", "std"])
    null_by_perm = (folds[folds.shuffled]
                    .groupby(["cohort", "permutation"]).balanced_accuracy.mean())
    null = null_by_perm.groupby("cohort").agg(["mean", "std"])
    cohorts = list(real.index)
    x = np.arange(len(cohorts)); width = 0.34
    fig, ax = plt.subplots(figsize=(6.3, 3.8))
    ax.bar(x - width / 2, real["mean"], width, yerr=real["std"], capsize=4,
           color=COLORS["real"], label="UNI2-h mean embedding")
    ax.bar(x + width / 2, null["mean"], width, yerr=null["std"], capsize=4,
           color=COLORS["null"], label="Patient-level permutation")
    ax.set_xticks(x, [name.replace("TCGA-", "") for name in cohorts])
    ax.set_ylabel("Balanced accuracy")
    ax.set_ylim(0, 1.22)
    ax.legend(frameon=False, loc="upper center")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, figures, "fig_site_probe")


def generalization_gap(results: Path, figures: Path):
    with open(results / "oof_clustered_inference.json") as stream:
        report = json.load(stream)
    fig, ax = plt.subplots(figsize=(6.3, 3.5))
    for y, method in enumerate(("hier", "ier")):
        item = report[method]["inference"]["correct"]
        lo, hi = item["patient_bootstrap"]["ci95"]
        estimate = item["patient_bootstrap"]["estimate"]
        ax.errorbar(estimate, y, xerr=[[estimate - lo], [hi - estimate]], fmt="o",
                    capsize=5, color=COLORS[method], markersize=7)
    ax.axvline(0, color="black", linewidth=1, linestyle="--")
    ax.set_yticks([0, 1], ["HIER", "IER"])
    ax.set_xlabel("Class/fold-standardized accuracy gap (seen − unseen TSS)")
    ax.set_xlim(-0.02, 0.20)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, figures, "fig_unseen_site_gap")


def support_heatmap(results: Path, figures: Path, task: str):
    support = pd.read_csv(results / f"{task}_tss_support.csv", index_col=0)
    label_cols = [c for c in support.columns if c not in ("n", "purity")]
    matrix = support[label_cols].to_numpy().T
    fig, ax = plt.subplots(figsize=(10, 2.6 if task == "lung" else 3.0))
    image = ax.imshow(matrix, aspect="auto", cmap="Blues")
    ax.set_xlabel("Tissue Source Site (sorted registry order)")
    ax.set_ylabel("Class index")
    ax.set_yticks(range(len(label_cols)), label_cols)
    ax.set_xticks([])
    fig.colorbar(image, ax=ax, label="Number of slides", fraction=0.025, pad=0.02)
    save(fig, figures, f"fig_{task}_support")


def identifiability_comparison(results: Path, figures: Path):
    external_path = results / "pathorob_cabv_validation.json"
    local_path = results / "identifiability_certificates.json"
    if not external_path.exists() or not local_path.exists():
        return
    with open(local_path) as stream:
        local = json.load(stream)
    with open(external_path) as stream:
        external = json.load(stream)["datasets"]
    records = []
    for name in ("lung", "kidney"):
        support = local[name]["support"]
        records.append((name.title(), support["positivity_coverage"],
                        support["normalized_site_label_information"]))
    for name, key in (("Camelyon", "camelyon_balanced"),
                      ("TCGA 4x4", "tcga_4x4"),
                      ("Tolkach", "tolkach_esca_balanced")):
        support = external[key]["certificate"]
        records.append((name, support["positivity_coverage"],
                        support["normalized_site_label_information"]))
    quartets = list(external["tcga_2x2_quartets"]["subsets"].values())
    records.append(("TCGA 2x2", np.mean([x["positivity_coverage"] for x in quartets]),
                    np.mean([x["normalized_site_label_information"] for x in quartets])))
    labels, coverage, information = zip(*records)
    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.5), sharex=True)
    axes[0].bar(x, coverage, color=["#C4473A"] * 2 + ["#3A7D44"] * 4)
    axes[0].set_ylabel("Positivity coverage")
    axes[1].bar(x, information, color=["#C4473A"] * 2 + ["#3A7D44"] * 4)
    axes[1].set_ylabel("Normalized I(label; site)")
    axes[1].set_xticks(x, labels, rotation=20, ha="right")
    for ax in axes:
        ax.set_ylim(0, 1.05)
        ax.spines[["top", "right"]].set_visible(False)
    save(fig, figures, "fig_identifiability_contrast")


def simulation_bias(results: Path, figures: Path):
    path = results / "simulation" / "headline.json"
    if not path.exists():
        return
    with open(path) as stream:
        frame = pd.DataFrame(json.load(stream))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    axes[0].plot(frame.rho, frame.reported_accuracy, "o-", linewidth=2,
                 label="Patient-disjoint observed")
    axes[0].plot(frame.rho, frame.target_accuracy, "s-", linewidth=2,
                 label="Site-label standardized target")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].plot(frame.rho, frame.bias, "o-", color="#C4473A", linewidth=2,
                 label="Reported − target")
    axes[1].plot(frame.rho, frame.target_ci_coverage, "s--", color="#6B6B6B",
                 linewidth=2, label="95% CI coverage")
    axes[1].set_ylabel("Bias / coverage")
    axes[1].legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.set_xlabel("Site–label correlation $\\rho$")
        ax.set_xticks(frame.rho)
        ax.set_ylim(-0.03, 1.03)
        ax.spines[["top", "right"]].set_visible(False)
    save(fig, figures, "fig_simulation_protocol_bias")


def metadata_stress(results: Path, figures: Path):
    path = results / "metadata_stress" / "stress_summary.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    modes = ["mcar_missing", "random_site_noise", "site_fragmentation"]
    labels = ["Missing site label", "Noisy site label", "Fragmented site label"]
    # One hue per corruption mode; solid = empirical occupancy, dashed = effective
    # (>=5 patients per cell).  Sharing the hue keeps the pair readable and
    # stops the dashed curves from colliding with an unrelated legend entry.
    hues = {"mcar_missing": "#176B87", "random_site_noise": "#C4473A",
            "site_fragmentation": "#7A5C99"}
    marks = {"mcar_missing": "o", "random_site_noise": "s",
             "site_fragmentation": "^"}
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), sharey=True)
    for ax, task in zip(axes, ("lung", "kidney")):
        part = frame[frame.task == task]
        for mode, label in zip(modes, labels):
            group = part[part["mode"] == mode].sort_values("rate")
            ax.plot(group.rate, group.mean_positivity_coverage,
                    marker=marks[mode], linestyle="-", color=hues[mode],
                    markersize=5, linewidth=1.8, label=label)
            ax.plot(group.rate, group.mean_effective_5_coverage,
                    marker=marks[mode], linestyle="--", color=hues[mode],
                    markersize=4, linewidth=1.4, alpha=0.75,
                    markerfacecolor="white")
        ax.set_title(task.title())
        ax.set_xlabel("Metadata corruption rate")
        ax.set_ylim(0, 1.02)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Support coverage")
    handles, names = axes[0].get_legend_handles_labels()
    style = [plt.Line2D([], [], color="#4D4D4D", linestyle=ls, linewidth=1.6)
             for ls in ("-", "--")]
    axes[1].legend(handles + style,
        names + ["empirical occupancy ($\\geq$1 patient)",
                            "effective ($\\geq$5 patients)"],
                   frameon=False, fontsize=7.5, loc="upper left", ncol=1)
    save(fig, figures, "fig_metadata_stress")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="soict_siteconfound/results")
    ap.add_argument("--figures", default="soict_siteconfound/figures")
    args = ap.parse_args()
    results, figures = Path(args.results), Path(args.figures)
    figures.mkdir(parents=True, exist_ok=True)
    site_probe(results, figures)
    generalization_gap(results, figures)
    for task in ("lung", "kidney"):
        support_heatmap(results, figures, task)
    identifiability_comparison(results, figures)
    simulation_bias(results, figures)
    metadata_stress(results, figures)
    print(f"wrote figures to {figures}")


if __name__ == "__main__":
    main()
