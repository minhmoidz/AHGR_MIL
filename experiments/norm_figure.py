"""
Norm visualization figure.

Creates a 2-panel figure from norm_stats.csv:

  Panel A: Boxplot of group ||h_g|| at three pipeline stages
           (After IMM, After CGA, After AHGR) split by hard/easy groups.
           Annotates the hard/easy norm ratios at each stage.

  Panel B: Strip-plot of AHGR weight w_g vs normalized entropy H̃_g,
           with the theoretical curve w_g = 0.7 + 0.8*H_tilde overlaid.

Saves to experiments/norm_figure.pdf and experiments/norm_figure.png.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV     = os.path.join(ROOT, 'experiments', 'norm_stats.csv')
OUT_PDF = os.path.join(ROOT, 'experiments', 'norm_figure.pdf')
OUT_PNG = os.path.join(ROOT, 'experiments', 'norm_figure.png')

HARD_COLOR = '#d62728'   # red
EASY_COLOR = '#1f77b4'   # blue
STAGE_NAMES = ['After IMM', 'After CGA', 'After AHGR']

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'figure.dpi': 150,
})


def load_data():
    df = pd.read_csv(CSV)
    df['group_type'] = df['H_tilde'].apply(lambda h: 'Hard' if h > 0.5 else 'Easy')
    return df


def panel_boxplot(ax, df):
    """Panel A: boxplot of norms at each stage, hard vs easy."""
    cols  = ['norm_imm', 'norm_cga', 'norm_ahgr']
    x_pos = np.array([0, 1.2, 2.4])
    width = 0.4
    offset = 0.21

    hard = df[df['group_type'] == 'Hard']
    easy = df[df['group_type'] == 'Easy']

    bp_props = dict(
        patch_artist=True,
        medianprops=dict(linewidth=1.5, color='black'),
        whiskerprops=dict(linewidth=0.8),
        capprops=dict(linewidth=0.8),
        flierprops=dict(marker='.', markersize=2, alpha=0.3),
        widths=width,
    )

    ratios = []
    for i, col in enumerate(cols):
        # Easy box (left)
        bp_e = ax.boxplot(easy[col], positions=[x_pos[i] - offset],
                          boxprops=dict(facecolor=EASY_COLOR + '99'),
                          **bp_props)
        # Hard box (right)
        bp_h = ax.boxplot(hard[col], positions=[x_pos[i] + offset],
                          boxprops=dict(facecolor=HARD_COLOR + '99'),
                          **bp_props)

        # Annotate ratio
        ratio = hard[col].mean() / easy[col].mean()
        ratios.append(ratio)
        ymax = max(easy[col].quantile(0.75), hard[col].quantile(0.75))
        whisker_h = hard[col].quantile(0.75) + 1.5 * (
            hard[col].quantile(0.75) - hard[col].quantile(0.25))
        whisker_e = easy[col].quantile(0.75) + 1.5 * (
            easy[col].quantile(0.75) - easy[col].quantile(0.25))
        y_ann = max(whisker_h, whisker_e) * 1.04
        color = HARD_COLOR if ratio > 1.0 else EASY_COLOR
        ax.annotate(f'ratio={ratio:.3f}×',
                    xy=(x_pos[i], y_ann), ha='center', va='bottom',
                    fontsize=7.5, color=color,
                    fontweight='bold' if i == 2 else 'normal')

    ax.set_xticks(x_pos)
    ax.set_xticklabels(STAGE_NAMES)
    ax.set_ylabel(r'Group $\ell_2$ norm $\|h_g\|$')
    ax.set_title('A.  Group norm by pipeline stage and group type')
    ax.grid(axis='y', linestyle='--', linewidth=0.5, alpha=0.5)

    # Arrow showing inversion
    ax.annotate('', xy=(x_pos[2] + offset + 0.08, ax.get_ylim()[0] * 1.01),
                xytext=(x_pos[0] - offset - 0.08, ax.get_ylim()[0] * 1.01),
                arrowprops=dict(arrowstyle='->', color='gray', lw=0.8))
    ax.text(x_pos[1], ax.get_ylim()[0] * 0.97, 'pipeline →',
            ha='center', va='top', fontsize=7, color='gray')

    legend_handles = [
        mpatches.Patch(facecolor=EASY_COLOR + '99', edgecolor='gray',
                       label=f'Easy ($\\tilde{{H}}_g \\leq 0.5$, n={len(easy)})'),
        mpatches.Patch(facecolor=HARD_COLOR + '99', edgecolor='gray',
                       label=f'Hard ($\\tilde{{H}}_g > 0.5$, n={len(hard)})'),
    ]
    ax.legend(handles=legend_handles, loc='upper right', fontsize=7.5)


def panel_weight_scatter(ax, df):
    """Panel B: w_g vs H̃_g with theoretical curve."""
    # Subsample for visual clarity if very many points
    plot_df = df.sample(min(len(df), 500), random_state=42) if len(df) > 500 else df

    colors = [HARD_COLOR if t == 'Hard' else EASY_COLOR
              for t in plot_df['group_type']]
    ax.scatter(plot_df['H_tilde'], plot_df['w_g'],
               c=colors, alpha=0.35, s=10, linewidths=0, zorder=2)

    # Theoretical curve: w_g = 0.7 + 0.8 * H_tilde
    h_range = np.linspace(0, 1, 200)
    w_theory = 0.7 + 0.8 * h_range
    ax.plot(h_range, w_theory, 'k-', linewidth=1.5, zorder=3,
            label=r'$w_g = 0.7 + 0.8\tilde{H}_g$')

    ax.set_xlabel(r'Normalized entropy $\tilde{H}_g$')
    ax.set_ylabel(r'AHGR weight $w_g$')
    ax.set_title(r'B.  Reweighting factor vs. group entropy')
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.55, 1.65)
    ax.axvline(0.5, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    ax.text(0.51, 0.58, 'hard/easy\nboundary', fontsize=6.5, color='gray', va='bottom')
    ax.grid(linestyle='--', linewidth=0.5, alpha=0.4)
    ax.legend(fontsize=7.5)


def main():
    if not os.path.exists(CSV):
        print(f"ERROR: {CSV} not found. Run p2_norm_analysis.py first.")
        return

    df = load_data()
    hard = df[df['group_type'] == 'Hard']
    easy = df[df['group_type'] == 'Easy']
    print(f"Loaded {len(df)} group records: "
          f"{len(hard)} hard ({len(hard)/len(df):.1%}), "
          f"{len(easy)} easy ({len(easy)/len(df):.1%})")

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
    plt.subplots_adjust(wspace=0.32, left=0.09, right=0.97, top=0.90, bottom=0.14)

    panel_boxplot(axes[0], df)
    panel_weight_scatter(axes[1], df)

    fig.suptitle(
        'AHGR inverts CSS selection bias: norm ratio 0.897× (after IMM) '
        '→ 0.771× (after CGA) → 1.278× (after AHGR)',
        fontsize=8.5, y=0.98
    )

    for ext, path in [('pdf', OUT_PDF), ('png', OUT_PNG)]:
        fig.savefig(path, format=ext, bbox_inches='tight')
        print(f"Saved: {path}")

    plt.close(fig)
    print("\nNorm figure complete.")


if __name__ == '__main__':
    main()
