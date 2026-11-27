"""E5.1 (P1 core): known-truth simulation comparing pooled accuracy, a direct cell-standardized
estimator, the CABV predictor-aware envelope, and an independent oracle -- fixing R20.

Round-2 fixes (post-review) vs. the initial pilot:
  - Point estimator (support complete) and envelope (support incomplete) are now reported as
    structurally SEPARATE fields, never merged into one "point" number. A midpoint of the
    envelope is reported ONLY as an explicitly separate, clearly-labeled heuristic column, not
    substituted silently for the point estimate.
  - "Envelope containment" (does this replicate's -- possibly wide, possibly a point -- envelope
    happen to bracket the fixed oracle value) is named and reported as containment, not
    "coverage": it is a deterministic Manski-style bound re-evaluated on each random `observed`
    sample, not a stochastic confidence interval, so it has no claimed calibration/coverage
    property in the statistical sense. This is stated explicitly, not just implied by a column
    name that could be misread as validated CI coverage.
  - Monte Carlo uncertainty is computed at the correct replicate unit: the SEED, within each
    FIXED (rho, biology_strength, site_strength) grid cell (the grid itself is a deliberate design
    of distinct points, not a random sample -- pooling seeds across grid cells before computing an
    SE would conflate genuine Monte Carlo noise with systematic between-cell differences that are
    not noise at all). Per-cell SEs are reported, and a grid-mean SE is obtained by the standard
    law-of-total-variance combination of independent cell-mean variances, not by treating all
    (seeds x grid points) rows as one i.i.d. sample.

Config: revision_v3/e51_config.json, extended with e51_final_config.json for the run after this
fix (R23: config frozen before the run it governs).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[2]
SC = ROOT / "soict_siteconfound"
sys.path.insert(0, str(SC))
from simulate_protocol_bias import generate, wilson_interval  # noqa: E402
from bounds_engine import (  # noqa: E402
    PredictorType,
    cell_accuracy_from_predictions,
    predictor_aware_accuracy_bounds,
    q_uniform,
)


def cell_standardized_estimate(observed_x, observed_df, model, target):
    """Direct cell-standardization: predict on `observed`, compute per-(site,label) accuracy,
    then combine with the target's own weights via the GENERIC bounds_engine path (exact if
    every target cell is observed; an envelope otherwise -- never silently drops or zero-fills
    a missing cell)."""
    predictions = pd.DataFrame({
        "domain": observed_df.tss.to_numpy(),
        "label": observed_df.label.to_numpy(),
        "correct": (model.predict(observed_x) == observed_df.label.to_numpy()).astype(float),
    })
    cell_acc = cell_accuracy_from_predictions(predictions)
    bounds = predictor_aware_accuracy_bounds(target, cell_acc, PredictorType.GENERIC)
    return bounds


def run_one(seed, rho, biology_strength, site_strength, n_per_site, n_sites=8):
    rng = np.random.default_rng(seed)
    train_x, train = generate(rng, n_sites, n_per_site, rho, biology_strength, site_strength)
    observed_x, observed = generate(rng, n_sites, n_per_site, rho, biology_strength, site_strength)
    target_x, target_df = generate(
        rng, n_sites, 2000, rho, biology_strength, site_strength, standardized=True,
    )
    model = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
    model.fit(train_x, train.label)

    observed_pred = model.predict(observed_x)
    pooled_accuracy = float(accuracy_score(observed.label, observed_pred))
    ci_low, ci_high = wilson_interval(int((observed_pred == observed.label).sum()), len(observed))

    target_pred = model.predict(target_x)
    oracle_target_accuracy = float(accuracy_score(target_df.label, target_pred))

    target = q_uniform(
        observed.rename(columns={"tss": "domain"})[["patient_id", "domain", "label"]],
        label_universe=[0, 1],
    )
    bounds = cell_standardized_estimate(observed_x, observed, model, target)
    is_exact = bounds.is_exact
    midpoint = (bounds.lower + bounds.upper) / 2

    return {
        "seed": seed, "rho": rho, "biology_strength": biology_strength,
        "site_strength": site_strength, "n_per_site": n_per_site,
        "pooled_accuracy": pooled_accuracy,
        "pooled_ci_low": ci_low, "pooled_ci_high": ci_high,
        "pooled_ci_contains_oracle_target": ci_low <= oracle_target_accuracy <= ci_high,
        "oracle_target_accuracy": oracle_target_accuracy,
        # Structurally separate: exactly one of `point_estimate` / `envelope_*` is the
        # scientifically meaningful summary for a given replicate, selected by `is_exact`.
        "is_exact_support_complete": is_exact,
        "point_estimate_when_exact": bounds.lower if is_exact else None,
        "envelope_lower": bounds.lower,
        "envelope_upper": bounds.upper,
        "envelope_width": bounds.upper - bounds.lower,
        "envelope_midpoint_heuristic": midpoint,
        "envelope_contains_oracle_target": bounds.lower <= oracle_target_accuracy <= bounds.upper,
        "n_missing_cells_in_observed_sample": bounds.n_missing_cells,
        "abs_error_pooled_vs_oracle": abs(pooled_accuracy - oracle_target_accuracy),
        # Primary headline error metric: uses the POINT estimate when support is complete, and
        # the ENVELOPE MIDPOINT HEURISTIC only when it is not -- kept as two separate underlying
        # numbers above so a reader can recompute either choice.
        "abs_error_estimator_vs_oracle": abs(
            (bounds.lower if is_exact else midpoint) - oracle_target_accuracy
        ),
    }


def monte_carlo_se_of_grid_mean(frame: pd.DataFrame, value_col: str, seed_col: str = "seed") -> dict:
    """Correct-unit Monte Carlo SE: compute the per-seed replicate variance WITHIN each fixed
    (biology_strength, site_strength) grid cell (grid points are a deliberate design, not a random
    sample -- their differences are not noise), then combine the resulting independent cell-mean
    variances via the standard law-of-total-variance formula for an equally-weighted grand mean of
    independent cell means: Var(grand_mean) = (1/n_cells^2) * sum(cell_variance / n_seeds_in_cell).
    Returns both the per-cell SEs (for inspection) and the combined grid-mean SE.
    """
    cells = frame.groupby(["biology_strength", "site_strength"])[value_col]
    per_cell = cells.agg(["mean", "std", "count"]).reset_index()
    per_cell["se"] = per_cell["std"] / np.sqrt(per_cell["count"])
    n_cells = len(per_cell)
    grand_mean = per_cell["mean"].mean()
    grid_mean_variance = (per_cell["se"] ** 2).sum() / (n_cells ** 2)
    return {
        "grand_mean": float(grand_mean),
        "grid_mean_se": float(np.sqrt(grid_mean_variance)),
        "n_grid_cells": int(n_cells),
        "per_cell_se_min": float(per_cell["se"].min()),
        "per_cell_se_max": float(per_cell["se"].max()),
    }


def main(config_path: Path) -> None:
    config = json.loads(config_path.read_text())
    grid = config["grid"]
    n_seeds = config["n_seeds"]
    n_per_site = config["n_per_site"]
    n_sites = config["n_sites"]
    rows = []
    for seed in range(n_seeds):
        for rho in grid["rho"]:
            for biology in grid["biology_strength"]:
                for site in grid["site_strength"]:
                    rows.append(run_one(seed, rho, biology, site, n_per_site, n_sites))
    frame = pd.DataFrame(rows)
    out_dir = SC / "results" / "revision_v3" / "simulation_v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = config.get("run_tag", "pilot")
    frame.to_csv(out_dir / f"runs_{tag}.csv", index=False)

    by_rho = frame.groupby("rho").agg(
        n=("seed", "size"),
        mean_pooled_accuracy=("pooled_accuracy", "mean"),
        mean_oracle_target_accuracy=("oracle_target_accuracy", "mean"),
        mean_abs_error_pooled=("abs_error_pooled_vs_oracle", "mean"),
        mean_abs_error_estimator=("abs_error_estimator_vs_oracle", "mean"),
        pooled_ci_containment=("pooled_ci_contains_oracle_target", "mean"),
        envelope_containment=("envelope_contains_oracle_target", "mean"),
        fraction_exact=("is_exact_support_complete", "mean"),
        mean_envelope_width=("envelope_width", "mean"),
        mean_n_missing_cells=("n_missing_cells_in_observed_sample", "mean"),
    ).reset_index()
    by_rho.to_csv(out_dir / f"summary_by_rho_{tag}.csv", index=False)

    # Monte Carlo SE at the correct replicate unit (seed, within each fixed grid cell), per rho.
    se_rows = []
    for rho, group in frame.groupby("rho"):
        pooled_se = monte_carlo_se_of_grid_mean(group, "abs_error_pooled_vs_oracle")
        estimator_se = monte_carlo_se_of_grid_mean(group, "abs_error_estimator_vs_oracle")
        se_rows.append({
            "rho": rho,
            "n_seeds_per_cell": n_seeds,
            "n_grid_cells": pooled_se["n_grid_cells"],
            "grid_mean_abs_error_pooled": pooled_se["grand_mean"],
            "grid_mean_se_abs_error_pooled": pooled_se["grid_mean_se"],
            "grid_mean_abs_error_estimator": estimator_se["grand_mean"],
            "grid_mean_se_abs_error_estimator": estimator_se["grid_mean_se"],
        })
    se = pd.DataFrame(se_rows)
    se.to_csv(out_dir / f"monte_carlo_se_{tag}.csv", index=False)

    print(by_rho.to_string(index=False))
    print(f"\nMonte Carlo SE (correct unit: seed within fixed grid cell), tag={tag}:")
    print(se.to_string(index=False))
    print(f"\nn_seeds={n_seeds}, config={config_path.name}, run_tag={tag}")


if __name__ == "__main__":
    config_arg = sys.argv[1] if len(sys.argv) > 1 else "e51_config.json"
    main(Path(__file__).parent / config_arg)
