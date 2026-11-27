"""E5.1 round-3 fix: recompute Monte Carlo SE correctly from the EXISTING runs_final.csv --
no retraining needed, this is purely a re-aggregation of already-collected replicates.

Bug in the round-2 SE (`monte_carlo_se_of_grid_mean` in e51_simulation_standardized_estimator.py):
it treated the 9 (biology_strength, site_strength) grid cells at a FIXED seed as independent
replicates when combining their variances via a law-of-total-variance formula. They are not:
`run_one(seed, rho, biology, site, ...)` calls `np.random.default_rng(seed)` FRESH for every grid
cell, so at a fixed seed the early random draws (site-label assignment, base noise) are highly
correlated across the 9 biology/site_strength combinations before the strength multipliers are
applied -- verified empirically on the actual data: mean pairwise correlation between grid cells
at the same seed is 0.62 (some pairs above 0.99), not 0.

Correct approach (reviewer-specified, matches standard Monte Carlo practice for a design with
repeated seeds across non-random grid points): for each rho, first average the outcome ACROSS the
9 grid cells WITHIN each seed (giving n_seeds independent seed-level means, since different seed
VALUES do start independent RNG streams), then SE = SD(seed-level means, ddof=1) / sqrt(n_seeds).

Also fixes: point-estimator error (support complete) and midpoint-heuristic error (support
incomplete) are now reported as SEPARATE statistics per rho, not combined into one "estimator
error" number relying on the reader to notice `fraction_exact` first.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SC = ROOT / "soict_siteconfound"


def seed_first_se(frame: pd.DataFrame, value_col: str) -> dict:
    """Average over grid cells WITHIN each seed first, then take SD/sqrt(n) across seeds."""
    seed_means = frame.groupby("seed")[value_col].mean()
    n_seeds = len(seed_means)
    return {
        "grand_mean": float(seed_means.mean()),
        "seed_first_se": float(seed_means.std(ddof=1) / np.sqrt(n_seeds)) if n_seeds > 1 else float("nan"),
        "n_seeds": int(n_seeds),
    }


def main(tag: str = "final") -> None:
    out_dir = SC / "results" / "revision_v3" / "simulation_v3"
    frame = pd.read_csv(out_dir / f"runs_{tag}.csv")

    rows = []
    for rho, group in frame.groupby("rho"):
        pooled = seed_first_se(group, "abs_error_pooled_vs_oracle")
        # Combined estimator error (point where exact, midpoint heuristic otherwise) -- kept for
        # continuity with the earlier summary, but no longer the only number reported.
        combined = seed_first_se(group, "abs_error_estimator_vs_oracle")

        exact_only = group[group.is_exact_support_complete]
        inexact_only = group[~group.is_exact_support_complete]
        point_stats = (
            seed_first_se(exact_only, "abs_error_estimator_vs_oracle")
            if len(exact_only) > 0 else {"grand_mean": None, "seed_first_se": None, "n_seeds": 0}
        )
        midpoint_stats = (
            seed_first_se(inexact_only, "abs_error_estimator_vs_oracle")
            if len(inexact_only) > 0 else {"grand_mean": None, "seed_first_se": None, "n_seeds": 0}
        )

        rows.append({
            "rho": rho,
            "n_replicates": len(group),
            "fraction_exact_support_complete": float(group.is_exact_support_complete.mean()),
            "grid_mean_abs_error_pooled": pooled["grand_mean"],
            "seed_first_se_abs_error_pooled": pooled["seed_first_se"],
            "n_seeds": pooled["n_seeds"],
            "grid_mean_abs_error_estimator_combined": combined["grand_mean"],
            "seed_first_se_abs_error_estimator_combined": combined["seed_first_se"],
            "point_error_mean_when_support_complete": point_stats["grand_mean"],
            "point_error_seed_first_se_when_support_complete": point_stats["seed_first_se"],
            "n_seeds_contributing_to_point_error": point_stats["n_seeds"],
            "midpoint_heuristic_error_mean_when_support_incomplete": midpoint_stats["grand_mean"],
            "midpoint_heuristic_error_seed_first_se_when_support_incomplete": midpoint_stats["seed_first_se"],
            "n_seeds_contributing_to_midpoint_error": midpoint_stats["n_seeds"],
        })

    out = pd.DataFrame(rows)
    dest = out_dir / f"monte_carlo_se_{tag}_seed_first_CORRECTED.csv"
    out.to_csv(dest, index=False)
    print(out.to_string(index=False))
    print(f"\nwrote {dest}")

    # Print the old (incorrect, law-of-total-variance-over-correlated-cells) SEs alongside for
    # an explicit before/after comparison.
    old = pd.read_csv(out_dir / f"monte_carlo_se_{tag}.csv")
    print("\n--- OLD (incorrect, treated correlated grid cells as independent) ---")
    print(old[["rho", "grid_mean_se_abs_error_pooled", "grid_mean_se_abs_error_estimator"]].to_string(index=False))
    print("\nRatio new/old SE (pooled):")
    merged = out.merge(old, on="rho", suffixes=("_new", "_old"))
    print((merged.seed_first_se_abs_error_pooled / merged.grid_mean_se_abs_error_pooled).to_string())


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "final"
    main(tag)
