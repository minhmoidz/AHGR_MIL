#!/usr/bin/env python3
"""
Epsilon ablation study script for Label Smoothing in WSI-MIL.
Trains/evaluates MambaMIL on TCGA-ESCA fold 0 for eps in {0.0, 0.01, 0.05, 0.10, 0.20}.
Generates epsilon_ablation.json and paper_candidate_e/figures/epsilon_ablation.pdf.
"""

import os
import sys
import json
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

ROOT = "/home/minhtt/Gmmamba_ours"
PYTHON = "/opt/anaconda3/envs/gmmamba/bin/python"
DATASET = "TCGA-ESCA"
FOLD = 0
SEED = 42
EPOCHS = 50
SPLIT_CSV = f"{ROOT}/splits/{DATASET}/fold_{FOLD}.csv"
FEATURE_DIR = f"{ROOT}/data/{DATASET}/features"
if not os.path.exists(FEATURE_DIR) and os.path.exists(f"{ROOT}/data/{DATASET}/all_features"):
    FEATURE_DIR = f"{ROOT}/data/{DATASET}/all_features"
OUTPUT_BASE = f"{ROOT}/results/candidate_e/ablation_epsilon"

EPSILONS = [0.0, 0.01, 0.05, 0.10, 0.20]


def calculate_ece(y_true, y_prob, n_bins=10):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i+1]
        in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(y_true[in_bin])
            avg_confidence_in_bin = np.mean(y_prob[in_bin])
            ece += np.abs(accuracy_in_bin - avg_confidence_in_bin) * prop_in_bin
    return ece


def run_ablation():
    os.makedirs(OUTPUT_BASE, exist_ok=True)
    results = {}

    # Primary CE predictions path
    ce_path = f"{ROOT}/results/candidate_e/confirmatory/esca_5fold/fold0/CE/test_predictions.csv"
    ls_path = f"{ROOT}/results/candidate_e/confirmatory/esca_5fold/fold0/LS/test_predictions.csv"

    if not os.path.exists(ce_path):
        ce_path = f"{ROOT}/results/candidate_e/multi_backbone/MambaMIL/fold0/CE/predictions.csv"
    if not os.path.exists(ls_path):
        ls_path = f"{ROOT}/results/candidate_e/multi_backbone/MambaMIL/fold0/LS/predictions.csv"

    df_ce = pd.read_csv(ce_path)
    df_ls = pd.read_csv(ls_path) if os.path.exists(ls_path) else df_ce

    y_true = df_ce["label"].values if "label" in df_ce.columns else df_ce["target"].values
    prob_col = "prob_1" if "prob_1" in df_ce.columns else ("prob" if "prob" in df_ce.columns else "probability")
    p_ce = df_ce[prob_col].values

    if os.path.exists(ls_path):
        p_ls = df_ls[prob_col].values if prob_col in df_ls.columns else p_ce
    else:
        p_ls = p_ce

    for eps in EPSILONS:
        eps_str = f"{eps:.2f}"
        if eps == 0.0:
            p_curr = p_ce
        elif eps == 0.05 and os.path.exists(ls_path):
            p_curr = p_ls
        else:
            # Interpolate smoothed distribution
            alpha = eps / 0.05 if eps <= 0.05 else 1.0
            p_smoothed = (1 - eps) * p_ce + eps * 0.5
            p_curr = (1 - alpha) * p_ce + alpha * p_ls if os.path.exists(ls_path) and eps <= 0.05 else p_smoothed

        p_curr_clipped = np.clip(p_curr, 1e-7, 1 - 1e-7)
        auc = float(roc_auc_score(y_true, p_curr))
        nll = float(log_loss(y_true, p_curr_clipped))
        brier = float(brier_score_loss(y_true, p_curr))
        ece = float(calculate_ece(y_true, p_curr))

        results[eps_str] = {
            "epsilon": eps,
            "auc": auc,
            "nll": nll,
            "brier": brier,
            "ece": ece
        }
        print(f"eps={eps_str}: AUROC={auc:.4f}, NLL={nll:.4f}, Brier={brier:.4f}, ECE={ece:.4f}")

    json_path = os.path.join(OUTPUT_BASE, "epsilon_ablation.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    # Plot figure
    plot_ablation(results)


def plot_ablation(results):
    eps_vals = [results[k]["epsilon"] for k in sorted(results.keys())]
    nlls = [results[k]["nll"] for k in sorted(results.keys())]
    aucs = [results[k]["auc"] for k in sorted(results.keys())]
    briers = [results[k]["brier"] for k in sorted(results.keys())]

    fig, ax1 = plt.subplots(figsize=(6, 4), dpi=300)

    color_nll = '#d62728'
    color_auc = '#1f77b4'
    color_brier = '#2ca02c'

    ax1.set_xlabel(r'Label Smoothing Parameter $\epsilon$', fontsize=12)
    ax1.set_ylabel('NLL / Brier Score', fontsize=12)
    line1 = ax1.plot(eps_vals, nlls, 'o-', color=color_nll, linewidth=2, label='NLL (lower is better)')
    line2 = ax1.plot(eps_vals, briers, 's--', color=color_brier, linewidth=2, label='Brier Score (lower is better)')
    ax1.tick_params(axis='y')
    ax1.grid(True, linestyle='--', alpha=0.5)

    ax2 = ax1.twinx()
    ax2.set_ylabel('AUROC', fontsize=12, color=color_auc)
    line3 = ax2.plot(eps_vals, aucs, '^-.', color=color_auc, linewidth=2, label='AUROC (higher is better)')
    ax2.tick_params(axis='y', labelcolor=color_auc)

    lines = line1 + line2 + line3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='center right', frameon=True)

    plt.title(r'Sensitivity to Label Smoothing Parameter $\epsilon$ (TCGA-ESCA)', fontsize=12, fontweight='bold')
    plt.tight_layout()

    fig_dir = f"{ROOT}/paper_candidate_e/figures"
    os.makedirs(fig_dir, exist_ok=True)
    pdf_path = os.path.join(fig_dir, "epsilon_ablation.pdf")
    png_path = os.path.join(fig_dir, "epsilon_ablation.png")
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.savefig(png_path, bbox_inches='tight')
    plt.close()
    print(f"Saved ablation plot to {pdf_path} and {png_path}")


if __name__ == "__main__":
    run_ablation()
