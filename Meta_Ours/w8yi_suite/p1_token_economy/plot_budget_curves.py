#!/usr/bin/env python3
"""
plot_budget_curves.py — W8Yi Suite Paper 1: Token Economy
Generates beautiful budget curve plots for Lung and Kidney cohorts.
Reads all_results.csv from summary directories and plots AuROC & F1-macro vs budget.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Use premium styling
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'figure.dpi': 300,
})

# Harmonious color palette for strategies
STRATEGY_COLORS = {
    'hybrid': '#D35400',          # Premium Rust Orange (Proposed)
    'kcenter-feat': '#2980B9',    # Classic Blue
    'fps-coords': '#27AE60',      # Forest Green
    'uniform-spatial': '#8E44AD', # Amethyst Purple
    'random': '#7F8C8D',          # Muted Grey (Baseline)
}

STRATEGY_MARKERS = {
    'hybrid': 'o',
    'kcenter-feat': 's',
    'fps-coords': '^',
    'uniform-spatial': 'D',
    'random': 'x',
}

STRATEGY_LABELS = {
    'hybrid': 'Hybrid (Ours)',
    'kcenter-feat': 'k-Center (Features)',
    'fps-coords': 'FPS (Coordinates)',
    'uniform-spatial': 'Uniform Spatial',
    'random': 'Random Baseline',
}

def plot_cohort(cohort, csv_path, out_dir):
    if not os.path.exists(csv_path):
        print(f"[Plot] Warning: CSV not found for {cohort}: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    if df.empty:
        print(f"[Plot] Warning: Empty CSV for {cohort}")
        return

    # Map strategies and normalize budget
    df['budget_pct'] = df['budget_ratio'] * 100

    models = df['model'].unique()
    metrics = {
        'test_auc': 'AuROC',
        'test_f1_macro': 'F1-macro'
    }

    for metric_col, metric_label in metrics.items():
        if metric_col not in df.columns:
            continue

        fig, axes = plt.subplots(1, len(models), figsize=(12, 5.5), sharey=False)
        if len(models) == 1:
            axes = [axes]

        for ax, model_name in zip(axes, sorted(models)):
            model_df = df[df['model'] == model_name]
            
            # Draw grid lines
            ax.grid(True, which='both', linestyle='--', alpha=0.5)

            # Plot each strategy
            for strategy in STRATEGY_COLORS.keys():
                strat_df = model_df[model_df['strategy'] == strategy].sort_values('budget_pct')
                if strat_df.empty:
                    continue

                ax.plot(
                    strat_df['budget_pct'], 
                    strat_df[metric_col],
                    label=STRATEGY_LABELS[strategy],
                    color=STRATEGY_COLORS[strategy],
                    marker=STRATEGY_MARKERS[strategy],
                    linewidth=2,
                    markersize=6,
                    alpha=0.9
                )

            ax.set_title(f"{model_name.upper()} Backbone", fontweight='bold', pad=12)
            ax.set_xlabel("Token Budget Ratio (%)", labelpad=8)
            ax.set_ylabel(metric_label, labelpad=8)
            ax.set_xticks([5, 10, 20, 50, 100])
            ax.set_xlim(-2, 107)

            # Highlight hybrid advantages
            # Add mild shadow/background to the axes
            ax.set_facecolor('#FAFAFA')

        # Add single legend at top
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles, labels, 
            loc='upper center', 
            bbox_to_anchor=(0.5, 0.95), 
            ncol=5, 
            frameon=True, 
            facecolor='white', 
            edgecolor='#E5E5E5'
        )

        fig.suptitle(f"Paper 1: Token Economy Budget Curves — TCGA {cohort.capitalize()} Cohort", y=1.04, fontweight='bold')
        plt.tight_layout()
        
        out_name = f"P1_{cohort}_{metric_label.lower()}_curves.png"
        out_path = os.path.join(out_dir, out_name)
        plt.savefig(out_path, bbox_inches='tight', dpi=300)
        plt.close()
        print(f"[Plot] Saved budget curve to {out_path}")

def main():
    results_root = "/home/minhtt/Gmmamba_ours/results/p1_token_economy"
    cohorts = ["lung", "kidney"]
    
    for cohort in cohorts:
        csv_path = os.path.join(results_root, cohort, "fold_0", "summary", "all_results.csv")
        plot_cohort(cohort, csv_path, results_root)

if __name__ == "__main__":
    main()
