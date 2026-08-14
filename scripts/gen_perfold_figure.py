#!/usr/bin/env python3
"""Generate per-fold metric comparison bar charts for paper."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIGURES = Path("paper_candidate_e/figures")
BASE = Path("results/candidate_e/confirmatory")


def load_fold_metrics(cohort_dir, variant):
    nlls, aurocs = [], []
    for f in range(5):
        subdir = variant
        if "esca" in str(cohort_dir) and variant == "LS" and f == 4:
            subdir = "LS_retry_v2"
        p = cohort_dir / f"fold{f}" / subdir / "test_metrics.json"
        if not p.exists():
            p = cohort_dir / f"fold{f}/{subdir}/test_metrics.json"
        if not p.exists():
            continue
        d = json.load(open(p))
        m = d["metrics"]
        nlls.append(m["nll"])
        aurocs.append(m["auroc"])
    return nlls, aurocs


def main():
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    cohorts = [
        ("ESCA", BASE / "esca_5fold"),
        ("Lung", BASE / "lung_5fold"),
    ]

    for idx, (name, cdir) in enumerate(cohorts):
        ce_nll, ce_auroc = load_fold_metrics(cdir, "CE")
        ls_nll, ls_auroc = load_fold_metrics(cdir, "LS")

        folds = np.arange(len(ce_nll))

        ax_nll = axes[idx, 0]
        ax_nll.bar(folds - 0.15, ce_nll, 0.3, label="CE", color="#1f77b4", alpha=0.8)
        ax_nll.bar(folds + 0.15, ls_nll, 0.3, label="LS", color="#ff7f0e", alpha=0.8)
        ax_nll.set_xlabel("Fold")
        ax_nll.set_ylabel("NLL")
        ax_nll.set_title(f"TCGA-{name}: NLL per fold")
        ax_nll.set_xticks(folds)
        ax_nll.legend()
        ax_nll.grid(axis="y", alpha=0.3)

        ax_auroc = axes[idx, 1]
        ax_auroc.bar(folds - 0.15, ce_auroc, 0.3, label="CE", color="#1f77b4", alpha=0.8)
        ax_auroc.bar(folds + 0.15, ls_auroc, 0.3, label="LS", color="#ff7f0e", alpha=0.8)
        ax_auroc.set_xlabel("Fold")
        ax_auroc.set_ylabel("AUROC")
        ax_auroc.set_title(f"TCGA-{name}: AUROC per fold")
        ax_auroc.set_xticks(folds)
        ax_auroc.legend()
        ax_auroc.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURES / "perfold_metrics.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES / "perfold_metrics.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved per-fold metrics figure.")


if __name__ == "__main__":
    main()
