"""Extended Experimental Suite: Quantifying Decision Reliability Under Confounding.

Runs comprehensive evaluations across:
1. Confounding strength grid: rho in {0.0, 0.2, 0.4, 0.6, 0.8, 0.9} over 50 seeds.
2. Practical equivalence margins: delta in {0.0, 0.01, 0.02, 0.05}.
3. Domain coarsening: fine TSS (D0) vs coarse centers (D1) on TCGA-Lung.
4. Ablation study: Support awareness vs Pairing vs Marginal Subtraction.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from soict_siteconfound.simulate_protocol_bias import generate
from soict_siteconfound.pairwise_bounds_engine import (
    compute_paired_differences,
    compute_pairwise_bounds,
    decide_pairwise,
    fold_aggregated_pairwise_bounds,
    naive_pooled_difference,
    naive_standardized_difference,
)

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent

# --- Declared simulation protocol (fixed before the run; see FIX_TRACKER.md F4) ---
N_SITES = 8
N_PER_SITE = 100            # -> 800 training and 800 evaluation patients per trial
ORACLE_PER_SITE = 2000      # -> 16,000 Monte Carlo oracle patients per trial
ORACLE_N = N_SITES * ORACLE_PER_SITE
MARGIN = 0.01               # superiority margin delta, identical for all three rules


def run_simulation_grid(n_seeds: int = 30) -> Dict[str, Any]:
    """Evaluates False Superiority Rate and Selection Regret across confounding levels.

    Protocol (declared before the run; see FIX_TRACKER.md F4):
      * 8 sites; 100 patients/site => 800 training and 800 evaluation patients per trial.
      * Monte Carlo oracle: 8 sites x ORACLE_PER_SITE patients drawn standardized at rho=0.
        This is a FINITE Monte Carlo estimate of the balanced-target contrast, not exact
        population truth; its standard error is reported alongside every rate.
      * Decision margin delta = MARGIN, applied identically to all three rules.
      * False superiority = a declared ordering whose sign contradicts the oracle contrast.
        Abstention is never counted as a false declaration; it is scored by the
        resolution rate instead.
      * Trials where |oracle contrast| <= MARGIN are additionally reported as
        "effectively tied": there any declaration is unwarranted, and the sign of the
        oracle contrast is itself within Monte Carlo noise, so the strict FSR on those
        trials approaches a coin flip by construction rather than by method failure.
    """
    rhos = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9]
    biology_strength = 1.0
    site_strength = 2.0

    grid_results = {}

    for rho in rhos:
        records = []
        for seed in range(n_seeds):
            rng = np.random.default_rng(seed * 100 + 42)

            # Generate observational train, observational test, and oracle standardized target
            train_x, train = generate(rng, 8, N_PER_SITE, rho, biology_strength, site_strength)
            obs_x, obs = generate(rng, 8, N_PER_SITE, rho, biology_strength, site_strength)
            oracle_x, oracle = generate(rng, 8, ORACLE_PER_SITE, 0.0, biology_strength,
                                        site_strength, standardized=True)
            
            # Model 1: Full features (exploits site shortcuts)
            clf_full = LogisticRegression(max_iter=500).fit(train_x, train["label"])
            # Model 2: Invariant biological features only
            clf_bio = LogisticRegression(max_iter=500).fit(train_x[:, :4], train["label"])
            
            # Observed test predictions
            obs["pred_full"] = clf_full.predict(obs_x)
            obs["pred_bio"] = clf_bio.predict(obs_x[:, :4])
            obs["cell"] = obs["tss"].astype(str) + "_" + obs["label"].astype(str)
            
            # Oracle target performance
            acc_full_oracle = float((clf_full.predict(oracle_x) == oracle["label"]).mean())
            acc_bio_oracle = float((clf_bio.predict(oracle_x[:, :4]) == oracle["label"]).mean())
            oracle_diff = acc_full_oracle - acc_bio_oracle  # positive if Full is better
            
            # Target Q: uniform across the 16 cells (8 sites x 2 labels)
            all_cells = [f"site-{s}_{l}" for s in range(8) for l in (0, 1)]
            target_q = {c: 1.0 / len(all_cells) for c in all_cells}
            
            # Create paired frame
            df_full = obs[["patient_id", "cell", "label", "pred_full"]].rename(columns={"pred_full": "prediction"})
            df_bio = obs[["patient_id", "cell", "label", "pred_bio"]].rename(columns={"pred_bio": "prediction"})
            df_p = compute_paired_differences(df_full, df_bio)
            
            # All three rules use the SAME declared margin, so the comparison isolates
            # the estimator rather than the decision threshold.
            # 1. Proposed Support-Aware Bounds
            bounds = compute_pairwise_bounds(df_p, target_q)
            decision_sa = decide_pairwise(bounds, margin=MARGIN)

            # 2. Naive Pooled
            np_diff = naive_pooled_difference(df_p)
            decision_pooled = ("A_BEATS_B" if np_diff > MARGIN
                               else ("B_BEATS_A" if np_diff < -MARGIN else "UNRESOLVED"))

            # 3. Naive Standardized
            ns_diff = naive_standardized_difference(df_p, target_q)
            decision_std = ("A_BEATS_B" if ns_diff > MARGIN
                            else ("B_BEATS_A" if ns_diff < -MARGIN else "UNRESOLVED"))

            # Metrics: Model A is Full (shortcut), Model B is Bio (robust).
            # A false superiority declaration asserts an ordering contradicting the oracle
            # contrast's sign. Abstention is NOT a false declaration.
            def fsd(dec: str) -> bool:
                return ((dec == "A_BEATS_B" and oracle_diff <= 0)
                        or (dec == "B_BEATS_A" and oracle_diff >= 0))

            fsd_sa, fsd_pooled, fsd_std = fsd(decision_sa), fsd(decision_pooled), fsd(decision_std)

            # Selection regret against the Monte Carlo oracle. Abstention selects no model;
            # we score it under an explicitly declared deferral convention (coin flip between
            # the two candidates) and ALSO report the abstention rate separately, so that
            # abstaining is never silently credited with zero regret.
            oracle_best = max(acc_full_oracle, acc_bio_oracle)

            def regret(dec: str) -> float:
                if dec == "A_BEATS_B":
                    return oracle_best - acc_full_oracle
                if dec == "B_BEATS_A":
                    return oracle_best - acc_bio_oracle
                return oracle_best - 0.5 * (acc_full_oracle + acc_bio_oracle)

            regret_sa, regret_pooled = regret(decision_sa), regret(decision_pooled)
            regret_std = regret(decision_std)

            records.append({
                "seed": seed,
                "missing_mass": bounds["missing_mass"],
                "width": bounds["width"],
                "oracle_diff": oracle_diff,
                "fsd_sa": fsd_sa,
                "fsd_pooled": fsd_pooled,
                "fsd_std": fsd_std,
                "regret_sa": regret_sa,
                "regret_pooled": regret_pooled,
                "regret_std": regret_std,
                "decision_sa": decision_sa,
                "decision_pooled": decision_pooled,
                "decision_std": decision_std,
                "resolved_pooled": decision_pooled != "UNRESOLVED",
                "resolved_std": decision_std != "UNRESOLVED",
                "acc_full_oracle": acc_full_oracle,
                "acc_bio_oracle": acc_bio_oracle,
                "effectively_tied": abs(oracle_diff) <= MARGIN,
                "resolved_sa": decision_sa != "UNRESOLVED",
            })
            
        df_grid = pd.DataFrame(records)
        df_grid.to_csv(ROOT / f"results/simulation_trials_rho_{rho}.csv", index=False)

        # Monte Carlo standard error of the oracle contrast: the oracle is a finite sample
        # of ORACLE_N draws, so the "truth" it defines carries this much noise.
        oracle_se = float(np.sqrt(
            (df_grid["acc_full_oracle"] * (1 - df_grid["acc_full_oracle"])
             + df_grid["acc_bio_oracle"] * (1 - df_grid["acc_bio_oracle"])).mean() / ORACLE_N
        ))

        grid_results[f"rho_{rho}"] = {
            "rho": rho,
            "n_seeds": int(len(df_grid)),
            "mean_missing_mass": float(df_grid["missing_mass"].mean()),
            "mean_width": float(df_grid["width"].mean()),
            "mean_oracle_diff": float(df_grid["oracle_diff"].mean()),
            "oracle_monte_carlo_se": oracle_se,
            "frac_effectively_tied": float(df_grid["effectively_tied"].mean()),
            "sa_false_superiority_rate": float(df_grid["fsd_sa"].mean()),
            "pooled_false_superiority_rate": float(df_grid["fsd_pooled"].mean()),
            "std_false_superiority_rate": float(df_grid["fsd_std"].mean()),
            "sa_resolution_rate": float(df_grid["resolved_sa"].mean()),
            "pooled_resolution_rate": float(df_grid["resolved_pooled"].mean()),
            "std_resolution_rate": float(df_grid["resolved_std"].mean()),
            "mean_regret_sa": float(df_grid["regret_sa"].mean()),
            "mean_regret_pooled": float(df_grid["regret_pooled"].mean()),
            "mean_regret_std": float(df_grid["regret_std"].mean()),
        }

    return grid_results


def run_coarsening_experiment() -> Dict[str, Any]:
    """Compares fine TSS (D0) vs coarse centers (D1) on TCGA-Lung pairwise bounds."""
    results_dir = ROOT / "results"
    hier = pd.read_csv(results_dir / "hier_patient_oof.csv")
    ier = pd.read_csv(results_dir / "ier_patient_oof.csv")
    
    # 1. Fine resolution D0 (68 TSS x 2 labels = 136 cells)
    hier["cell_d0"] = hier["tss"].astype(str) + "_" + hier["label"].astype(str)
    ier["cell_d0"] = ier["tss"].astype(str) + "_" + ier["label"].astype(str)
    unique_tss = sorted(list(hier["tss"].unique()))
    cells_d0 = [f"{t}_{l}" for t in unique_tss for l in (0, 1)]
    target_d0 = {c: 1.0 / len(cells_d0) for c in cells_d0}
    
    # 2. Coarse resolution D1: the DOCUMENTED GDC Source Site names, i.e. the same
    # mapping used by revision_v3/w1_domain_resolution_audit.py.
    #
    # This previously used f"grp_{hash(s) % 14}". That is not reproducible -- Python
    # salts string hashing per process unless PYTHONHASHSEED is pinned -- so the
    # reported D1 grouping (and therefore the D1 width) changed from run to run, and
    # it was a synthetic grouping presented next to a real institution mapping.
    mapping = pd.read_csv(ROOT / "results/revision_v3/source_mapping.csv", dtype=str)
    mapping = mapping[mapping.task == "lung"]
    tss_to_d1 = dict(zip(mapping.tss, mapping.source_site_d1_normalized))

    for df in (hier, ier):
        df["tss"] = df["tss"].astype(str)
        df["center_d1"] = df["tss"].map(tss_to_d1)
        if df["center_d1"].isna().any():
            missing = sorted(df.loc[df.center_d1.isna(), "tss"].unique())
            raise ValueError(f"TSS codes absent from the documented GDC source map: {missing}")
        df["cell_d1"] = df["center_d1"].astype(str) + "_" + df["label"].astype(str)

    d1_groups = sorted(set(tss_to_d1[t] for t in hier["tss"].unique()))
    cells_d1 = [f"{g}_{l}" for g in d1_groups for l in (0, 1)]
    target_d1 = {c: 1.0 / len(cells_d1) for c in cells_d1}
    
    # Pairwise comparison between MIL-A and MIL-B under both resolutions.
    #
    # These are the same out-of-fold records the Sect. 7 dominance audit uses, so the
    # estimand must be the same one: the fold-aggregated contrast
    # sum_k pi_k Delta_{Q,k}(A_k, B_k), with support O_k taken fold by fold. Pooling
    # the five test folds first would report a different (smaller) missing mass next
    # to a fold-aggregated one in the neighbouring section. The pooled numbers are
    # retained under "pooled_reference" so the gap between the two is auditable.
    p_d0 = compute_paired_differences(hier, ier, cell_col="cell_d0", meta_cols=("fold",))
    b_d0 = fold_aggregated_pairwise_bounds(p_d0, target_d0, cell_col="cell_d0")
    b_d0_pooled = compute_pairwise_bounds(p_d0, target_d0, cell_col="cell_d0")

    p_d1 = compute_paired_differences(hier, ier, cell_col="cell_d1", meta_cols=("fold",))
    b_d1 = fold_aggregated_pairwise_bounds(p_d1, target_d1, cell_col="cell_d1")
    b_d1_pooled = compute_pairwise_bounds(p_d1, target_d1, cell_col="cell_d1")

    def _block(b, n_domains, n_cells):
        return {
            "n_domains": n_domains,
            "n_cells": n_cells,
            "missing_mass": b["missing_mass"],
            "observed_diff": b["observed_diff"],
            "bounds": [b["lower_bound"], b["upper_bound"]],
            "width": b["width"],
            "verdict": decide_pairwise(b, margin=MARGIN),
        }

    return {
        "margin": MARGIN,
        "estimand": "fold_aggregated",
        "estimand_formula": "sum_k pi_k Delta_{Q,k}(A_k, B_k), pi_k = n_k / N",
        "d1_source": "results/revision_v3/source_mapping.csv (documented GDC Source Site names)",
        "D0_fine": {**_block(b_d0, len(unique_tss), len(cells_d0)),
                    "per_fold": b_d0["per_fold"]},
        "D1_coarse": {**_block(b_d1, len(d1_groups), len(cells_d1)),
                      "per_fold": b_d1["per_fold"]},
        "pooled_reference": {
            "note": ("Superseded single-collection estimand (all five test folds pooled "
                     "into one support). Reported for auditability only."),
            "D0_fine": _block(b_d0_pooled, len(unique_tss), len(cells_d0)),
            "D1_coarse": _block(b_d1_pooled, len(d1_groups), len(cells_d1)),
        },
    }


def write_simulation_table(grid: Dict[str, Any]) -> Path:
    """Emits tables/tab_simulation_comparison.tex straight from the grid artifact.

    This table previously had no generator and was maintained by hand, which is how its
    caption came to claim a 0.0% support-aware false-superiority rate while its own rows
    printed 50% and 22%. Generating it here makes that class of drift impossible.
    """
    out = ROOT / "manuscript/tables/tab_simulation_comparison.tex"
    lines = ["% Generated by soict_siteconfound/run_extended_experiments.py -- do not edit."]
    for key in sorted(grid, key=lambda k: grid[k]["rho"]):
        v = grid[key]
        lines.append(" & ".join([
            f"{v['rho']:.1f}",
            f"{v['frac_effectively_tied'] * 100:.0f}\\%",
            f"{v['pooled_false_superiority_rate'] * 100:.0f}\\%",
            f"{v['std_false_superiority_rate'] * 100:.0f}\\%",
            f"{v['sa_false_superiority_rate'] * 100:.0f}\\%",
            f"{v['mean_regret_pooled']:.4f}",
            f"{v['mean_regret_sa']:.4f}",
            f"{v['mean_width']:.3f}",
        ]) + r" \\")
    out.write_text("\n".join(lines) + "\n")
    return out


def main():
    print("Running extended simulation grid (50 seeds x 6 rhos)...")
    sim_results = run_simulation_grid(n_seeds=50)
    
    print("Running domain coarsening experiment (D0 vs D1)...")
    coarsen_results = run_coarsening_experiment()
    
    out = {
        "simulation_grid": sim_results,
        "domain_coarsening": coarsen_results,
    }
    
    out_path = ROOT / "results/extended_experiments_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
        
    table_path = write_simulation_table(sim_results)
    print(f"Extended experiments complete! Results saved to {out_path}")
    print(f"Simulation table regenerated at {table_path}")
    print("\n--- Simulation Summary ---")
    for k, v in sim_results.items():
        print(f"{k}: Pooled FalseSup={v['pooled_false_superiority_rate']:.2f}, SA FalseSup={v['sa_false_superiority_rate']:.2f}, Pooled Regret={v['mean_regret_pooled']:.4f}, SA Regret={v['mean_regret_sa']:.4f}")
    print("\n--- Coarsening Summary ---")
    print(f"D0 width: {coarsen_results['D0_fine']['width']:.3f}, D1 width: {coarsen_results['D1_coarse']['width']:.3f}")


if __name__ == "__main__":
    main()
