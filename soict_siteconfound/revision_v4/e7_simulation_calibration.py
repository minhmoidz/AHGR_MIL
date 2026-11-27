"""
E7: Finite-Sample Calibration & Uncertainty Quantification (Revision v4 Round 2).

Addresses F6:
1. Clarifies estimand definitions:
   - Plug-in envelope is the sample analog of the identified region. Under full support,
     it collapses to an empirical point estimate (width 0), not an inferential confidence interval.
   - Population confidence set (Bonferroni Clopper-Pearson) accounts for simultaneous sampling
     variation across observed cells plus extreme missing-cell bounds.
2. Reports four distinct endpoints per setting:
   - True point-parameter coverage (pop_cs_cov_point, plugin_cov_point)
   - True region coverage (pop_cs_cov_region, plugin_cov_region)
   - Finite Monte Carlo uncertainty interval for coverage (Clopper-Pearson 95% CI on MC reps)
   - Average interval widths and endpoint estimation errors
3. Expanded settings:
   - S1: Full support, small n (n=15)
   - S2: Full support, moderate n (n=100)
   - S3: Partial support (1 missing cell, n=25)
   - S4: Partial support (2 missing cells, heterogeneous n)
   - S5: Extreme cell probabilities (mu in {0.02, 0.98})
   - S6: Clustered dependence stress (intra-cluster correlation = 0.3) to delineate assumption scope
"""

import os
import sys
import argparse
from pathlib import Path

repo_root = str(Path(__file__).resolve().parents[2])
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from soict_siteconfound.revision_v4.confidence_set_engine import (
    compute_cabv_confidence_set,
    clopper_pearson_interval
)

OUTPUT_DIR = "soict_siteconfound/results/revision_v4_round3"


def run_e7_round2_calibration(
    n_replicates: int = 2000,
    alpha: float = 0.05,
    seed: int = 20260906,
    output_dir: str = OUTPUT_DIR
) -> pd.DataFrame:
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    all_cells = ["(C0, L0)", "(C0, L1)", "(C1, L0)", "(C1, L1)"]
    target_q = {"(C0, L0)": 0.25, "(C0, L1)": 0.25, "(C1, L0)": 0.25, "(C1, L1)": 0.25}

    # Base true accuracies
    true_mu_standard = {"(C0, L0)": 0.85, "(C0, L1)": 0.60, "(C1, L0)": 0.75, "(C1, L1)": 0.90}
    # Extreme accuracies
    true_mu_extreme = {"(C0, L0)": 0.98, "(C0, L1)": 0.02, "(C1, L0)": 0.95, "(C1, L1)": 0.05}

    settings = [
        {
            "setting_id": "S1_full_support_small_n",
            "desc": "Full support, small sample size (n=15 per cell)",
            "cell_sizes": {"(C0, L0)": 15, "(C0, L1)": 15, "(C1, L0)": 15, "(C1, L1)": 15},
            "missing_cells": [],
            "true_mu": true_mu_standard,
            "clustered": False,
        },
        {
            "setting_id": "S2_full_support_large_n",
            "desc": "Full support, moderate sample size (n=100 per cell)",
            "cell_sizes": {"(C0, L0)": 100, "(C0, L1)": 100, "(C1, L0)": 100, "(C1, L1)": 100},
            "missing_cells": [],
            "true_mu": true_mu_standard,
            "clustered": False,
        },
        {
            "setting_id": "S3_partial_support_1missing",
            "desc": "Partial support: 1 missing cell (C1, L1), n=25 in observed",
            "cell_sizes": {"(C0, L0)": 25, "(C0, L1)": 25, "(C1, L0)": 25, "(C1, L1)": 0},
            "missing_cells": ["(C1, L1)"],
            "true_mu": true_mu_standard,
            "clustered": False,
        },
        {
            "setting_id": "S4_partial_support_2missing_heterogeneous",
            "desc": "Partial support: 2 missing cells (C1, L0) & (C1, L1), heterogeneous n",
            "cell_sizes": {"(C0, L0)": 50, "(C0, L1)": 20, "(C1, L0)": 0, "(C1, L1)": 0},
            "missing_cells": ["(C1, L0)", "(C1, L1)"],
            "true_mu": true_mu_standard,
            "clustered": False,
        },
        {
            "setting_id": "S5_extreme_cell_probabilities",
            "desc": "Extreme accuracies (0.02 and 0.98), full support, n=30",
            "cell_sizes": {"(C0, L0)": 30, "(C0, L1)": 30, "(C1, L0)": 30, "(C1, L1)": 30},
            "missing_cells": [],
            "true_mu": true_mu_extreme,
            "clustered": False,
        },
        {
            "setting_id": "S6_clustered_dependence_stress",
            "desc": "Dependent observations within clusters (intra-cluster rho=0.3, 5 clusters x 10 items/cell)",
            "cell_sizes": {"(C0, L0)": 50, "(C0, L1)": 50, "(C1, L0)": 50, "(C1, L1)": 50},
            "missing_cells": [],
            "true_mu": true_mu_standard,
            "clustered": True,
            "n_clusters": 5,
            "items_per_cluster": 10,
            "rho": 0.3
        },
    ]

    results = []

    print(f"Running E7 calibration across {len(settings)} settings with {n_replicates} replicates each...")

    for cfg in settings:
        setting_id = cfg["setting_id"]
        cell_sizes = cfg["cell_sizes"]
        missing_cells = cfg["missing_cells"]
        true_mu = cfg["true_mu"]
        observed_cells = [c for c in all_cells if c not in missing_cells]

        true_target_mu = sum(target_q[c] * true_mu[c] for c in all_cells)
        true_region_lower = sum(target_q[c] * true_mu[c] for c in observed_cells) + sum(target_q[c] * 0.0 for c in missing_cells)
        true_region_upper = sum(target_q[c] * true_mu[c] for c in observed_cells) + sum(target_q[c] * 1.0 for c in missing_cells)

        plugin_point_hits = 0
        plugin_region_hits = 0
        pop_cs_point_hits = 0
        pop_cs_region_hits = 0

        plugin_widths = []
        pop_cs_widths = []
        lower_errors = []
        upper_errors = []

        for rep in range(n_replicates):
            cell_counts = {}
            cell_successes = {}

            for c in all_cells:
                n_c = cell_sizes[c]
                cell_counts[c] = n_c
                if n_c == 0:
                    cell_successes[c] = 0
                elif not cfg.get("clustered", False):
                    # Independent Bernoulli
                    k_c = rng.binomial(n_c, true_mu[c])
                    cell_successes[c] = int(k_c)
                else:
                    # Beta-binomial clustered model (intra-cluster correlation rho)
                    n_cl = cfg["n_clusters"]
                    m_cl = cfg["items_per_cluster"]
                    mu_c = true_mu[c]
                    rho = cfg["rho"]
                    # Beta parameters: alpha_b = mu*(1-rho)/rho, beta_b = (1-mu)*(1-rho)/rho
                    a_b = max(1e-3, mu_c * (1.0 - rho) / rho)
                    b_b = max(1e-3, (1.0 - mu_c) * (1.0 - rho) / rho)
                    cluster_p = rng.beta(a_b, b_b, size=n_cl)
                    k_c = sum(rng.binomial(m_cl, p) for p in cluster_p)
                    cell_successes[c] = int(k_c)

            out = compute_cabv_confidence_set(
                cell_counts=cell_counts,
                cell_successes=cell_successes,
                target_weights=target_q,
                all_cells=all_cells,
                alpha=alpha,
                bootstrap_reps=0
            )

            p_low, p_high = out["plug_in_envelope"]
            c_low, c_high = out["population_confidence_set"]

            plugin_widths.append(p_high - p_low)
            pop_cs_widths.append(c_high - c_low)
            lower_errors.append(abs(c_low - true_region_lower))
            upper_errors.append(abs(c_high - true_region_upper))

            if p_low <= true_target_mu <= p_high:
                plugin_point_hits += 1
            if c_low <= true_target_mu <= c_high:
                pop_cs_point_hits += 1

            if p_low <= true_region_lower and p_high >= true_region_upper:
                plugin_region_hits += 1
            if c_low <= true_region_lower and c_high >= true_region_upper:
                pop_cs_region_hits += 1

        cov_plugin_point = plugin_point_hits / n_replicates
        cov_pop_cs_point = pop_cs_point_hits / n_replicates
        cov_plugin_reg = plugin_region_hits / n_replicates
        cov_pop_cs_reg = pop_cs_region_hits / n_replicates

        # Finite Monte Carlo Clopper-Pearson 95% CI for the coverage probability
        mc_ci_low, mc_ci_high = clopper_pearson_interval(pop_cs_point_hits, n_replicates, alpha=0.05)

        rec = {
            "setting_id": setting_id,
            "description": cfg["desc"],
            "n_replicates": n_replicates,
            "nominal_target": 1.0 - alpha,
            "missing_target_mass": sum(target_q[c] for c in missing_cells),
            "true_target_mu": round(true_target_mu, 4),
            "true_region_lower": round(true_region_lower, 4),
            "true_region_upper": round(true_region_upper, 4),
            "pop_cs_cov_point": round(cov_pop_cs_point, 4),
            "pop_cs_cov_region": round(cov_pop_cs_reg, 4),
            "mc_ci_pop_cs_cov": f"[{mc_ci_low:.4f}, {mc_ci_high:.4f}]",
            "plugin_cov_point": round(cov_plugin_point, 4),
            "plugin_cov_region": round(cov_plugin_reg, 4),
            "mean_pop_cs_width": round(float(np.mean(pop_cs_widths)), 4),
            "mean_plugin_width": round(float(np.mean(plugin_widths)), 4),
            "mean_lower_endpoint_error": round(float(np.mean(lower_errors)), 4),
            "mean_upper_endpoint_error": round(float(np.mean(upper_errors)), 4),
        }
        results.append(rec)
        print(f"[{setting_id}] Pop CS cov = {cov_pop_cs_point:.4f} (MC 95% CI: {rec['mc_ci_pop_cs_cov']}), "
              f"Plug-in cov = {cov_plugin_point:.4f}, Pop CS width = {rec['mean_pop_cs_width']:.4f}")

    df = pd.DataFrame(results)
    out_csv = os.path.join(output_dir, "e7_simulation_calibration.csv")
    df.to_csv(out_csv, index=False)
    print(f"Saved E7 calibration results to {out_csv}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260906)
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    args = parser.parse_args()
    run_e7_round2_calibration(
        n_replicates=args.replicates, alpha=args.alpha, seed=args.seed, output_dir=args.output_dir
    )
