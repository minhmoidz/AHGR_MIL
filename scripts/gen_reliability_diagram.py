#!/usr/bin/env python3
"""Generate reliability diagrams and calibration curves from CE/LS predictions."""

import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAPER_FIGURES = Path("paper_candidate_e/figures")
PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
OUTPUT_JSON = PAPER_FIGURES / "calibration_data.json"


def expected_calibration_error(labels, probs, n_bins=15):
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_data = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == 0:
            mask = (confidence >= lo) & (confidence <= hi)
        else:
            mask = (confidence > lo) & (confidence <= hi)
        if mask.sum() == 0:
            bin_data.append({"bin": i, "count": 0, "acc": 0.0, "conf": 0.0})
            continue
        acc = correct[mask].mean()
        conf = confidence[mask].mean()
        count = int(mask.sum())
        ece += (count / len(labels)) * abs(acc - conf)
        bin_data.append({"bin": i, "count": count, "acc": float(acc), "conf": float(conf)})
    return float(ece), bin_data


def load_predictions(base_dir, cohort, folds, variant):
    fallback_map = {
        ("esca_5fold", "LS", 4): "LS_retry_v2",
    }
    all_labels = []
    all_probs = []
    for fold in folds:
        subdir = fallback_map.get((cohort, variant, fold), variant)
        path = Path(base_dir) / cohort / f"fold{fold}" / subdir / "test_predictions.csv"
        if not path.exists():
            path = Path(base_dir) / cohort / f"fold_{fold}" / subdir / "test_predictions.csv"
        if not path.exists():
            print(f"  WARNING: missing {path}")
            continue
        df = pd.read_csv(path)
        prob_cols = [c for c in df.columns if c.startswith("prob_")]
        probs = df[prob_cols].to_numpy(dtype=np.float64)
        all_labels.append(df["label"].to_numpy(dtype=np.int64))
        all_probs.append(probs)
    if not all_labels:
        return None
    return np.concatenate(all_labels), np.concatenate(all_probs, axis=0)


def plot_reliability_diagram(ax, labels, probs, label, color, n_bins=15):
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    bin_accs = []
    bin_confs = []
    bin_counts = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confidence > lo) & (confidence <= hi) if i > 0 else (confidence >= lo) & (confidence <= hi)
        if mask.sum() == 0:
            bin_accs.append(0.0)
            bin_confs.append(0.0)
            bin_counts.append(0)
        else:
            bin_accs.append(correct[mask].mean())
            bin_confs.append(confidence[mask].mean())
            bin_counts.append(int(mask.sum()))

    bin_centers = (edges[:-1] + edges[1:]) / 2
    gap = bin_centers[1] - bin_centers[0]

    ax.bar(bin_centers, bin_accs, width=gap * 0.9, color=color, alpha=0.7, label=f"{label} (acc)")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Perfect")

    ece_val, _ = expected_calibration_error(labels, probs, n_bins)
    return ece_val


def main():
    base = "results/candidate_e/confirmatory"
    cohorts = {"ESCA": "esca_5fold", "Lung": "lung_5fold"}
    variants = {"CE": "#1f77b4", "LS": "#ff7f0e"}
    folds_by_cohort = {"esca_5fold": list(range(5)), "lung_5fold": list(range(5))}

    cal_data = {}

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for idx, (cohort_label, cohort_dir) in enumerate(cohorts.items()):
        ax = axes[idx]
        for variant, color in variants.items():
            result = load_predictions(base, cohort_dir, folds_by_cohort[cohort_dir], variant)
            if result is None:
                continue
            labels, probs = result
            ece = plot_reliability_diagram(ax, labels, probs, variant, color)
            cal_data[f"{cohort_label}_{variant}"] = {
                "ece": ece,
                "n": len(labels),
            }
            print(f"{cohort_label} {variant}: ECE={ece:.4f}, n={len(labels)}")
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"TCGA-{cohort_label}")
        ax.legend(loc="lower right")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")

    fig.suptitle("Reliability Diagrams: CE vs Label Smoothing")
    fig.tight_layout()
    fig.savefig(PAPER_FIGURES / "reliability_diagrams.pdf", bbox_inches="tight")
    fig.savefig(PAPER_FIGURES / "reliability_diagrams.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved reliability diagrams to {PAPER_FIGURES}")

    fig2, axes2 = plt.subplots(1, 2, figsize=(10, 4))
    for idx, (cohort_label, cohort_dir) in enumerate(cohorts.items()):
        ax = axes2[idx]
        for variant, color in variants.items():
            result = load_predictions(base, cohort_dir, folds_by_cohort[cohort_dir], variant)
            if result is None:
                continue
            labels, probs = result
            probs_1 = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]
            ax.hist(probs_1, bins=20, alpha=0.5, color=color, label=variant, range=(0, 1))
        ax.set_xlabel("P(positive class)")
        ax.set_ylabel("Count")
        ax.set_title(f"TCGA-{cohort_label}")
        ax.legend()

    fig2.suptitle("Prediction Probability Distribution")
    fig2.tight_layout()
    fig2.savefig(PAPER_FIGURES / "prob_distributions.pdf", bbox_inches="tight")
    fig2.savefig(PAPER_FIGURES / "prob_distributions.png", dpi=300, bbox_inches="tight")
    plt.close(fig2)

    fig3, axes3 = plt.subplots(1, 2, figsize=(10, 5))
    for idx, (cohort_label, cohort_dir) in enumerate(cohorts.items()):
        ax = axes3[idx]
        if cohort_label == "ESCA":
            ce_auroc = 0.9363
            ls_auroc = 0.9586
        else:
            ce_auroc = 0.9416
            ls_auroc = 0.9451
        metrics = {"CE": {"AUROC": ce_auroc, "NLL": 0.9420 if cohort_label == "ESCA" else 0.9033},
                   "LS": {"AUROC": ls_auroc, "NLL": 0.2437 if cohort_label == "ESCA" else 0.3297}}
        for variant, color in variants.items():
            ax.scatter(metrics[variant]["NLL"], metrics[variant]["AUROC"],
                       c=color, s=150, marker="o", label=variant, zorder=5)
            ax.annotate(variant, (metrics[variant]["NLL"], metrics[variant]["AUROC"]),
                        textcoords="offset points", xytext=(10, 5), fontsize=9)
        ax.set_xlabel("NLL (lower is better calibration)")
        ax.set_ylabel("AUROC (higher is better discrimination)")
        ax.set_title(f"TCGA-{cohort_label}: Calibration vs Discrimination")
        ax.legend()

    fig3.suptitle("Calibration–Discrimination Trade-off")
    fig3.tight_layout()
    fig3.savefig(PAPER_FIGURES / "tradeoff_scatter.pdf", bbox_inches="tight")
    fig3.savefig(PAPER_FIGURES / "tradeoff_scatter.png", dpi=300, bbox_inches="tight")
    plt.close(fig3)
    print("All figures generated.")

    json.dump(cal_data, open(OUTPUT_JSON, "w"), indent=2)
    print(f"Calibration data saved to {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
