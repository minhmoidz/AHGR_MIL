"""W4: recompute the seen/unseen accuracy gap for MIL-A, MIL-B and mean-logistic with ONE shared
evaluator (inference_engine.py), round 2 (post-review).

Fixes vs. round 1:
  - Bootstrap now reports honest missing-stratum diagnostics and uses ONLY full-stratum draws for
    the CI/p-value (inference_engine.domain_cluster_bootstrap round-2 fix).
  - Runs a null-simulation calibration check (inference_engine.null_simulation_calibration) BEFORE
    calling the bootstrap p-value anything more than "a tail fraction" -- if the empirical Type-I
    rate at nominal alpha=0.05 is not reasonably close to 0.05, this script downgrades the report
    to "approximate CI, no significance claim" rather than asserting validated significance.
  - Declares the hypothesis family explicitly BEFORE looking at the three models' p-values
    (primary family = accuracy gap for MIL-A, MIL-B, mean-logistic; 3 tests) and applies real
    Holm-Bonferroni correction across exactly that family -- not Holm_p=p, not a family chosen
    after seeing which p-values were small.

This does NOT retrain any model; it recomputes a statistic from existing, frozen OOF prediction
CSVs (results/hier_patient_oof.csv, results/ier_patient_oof.csv,
results/revision_v3/models/mean_logistic/patient_oof.csv).

Writes results/revision_v3/inference_gap_recompute.csv and
results/revision_v3/null_calibration.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SC = ROOT / "soict_siteconfound"
sys.path.insert(0, str(SC))
from inference_engine import (  # noqa: E402
    build_evaluator_frame,
    domain_cluster_bootstrap,
    null_simulation_calibration,
)
from inference_supplement import holm  # noqa: E402

# Hypothesis family declared BEFORE computing any p-value below (R23 discipline): the primary
# family is the accuracy-gap test for these three, and only these three, predictors.
DECLARED_PRIMARY_FAMILY = ["MIL-A (HIER)", "MIL-B (IER)", "mean-logistic"]

# Null-calibration config, declared before running: reuse HIER's real fold/domain/label/group
# structure (68 domains, realistic repeat-across-folds pattern) with a domain random effect and
# baseline matched to roughly the real pooled accuracy range, and NO true group effect.
NULL_CONFIG = {
    "structure_source": "results/hier_patient_oof.csv (fold/domain/label/group columns only, "
                         "outcome resimulated)",
    "n_null_datasets": 4000,
    "domain_tau": 0.8,
    "baseline_logit": 1.7,   # ~ logit(0.85), roughly matching real pooled accuracy
    "label_effect": 0.0,
    "n_bootstrap_reps": 2000,
    "seed": 20260906,
    "alpha": 0.05,
    "revision_note": (
        "Increased from an initial n_null_datasets=1000 run (empirical rate 0.074, SE 0.0083, "
        "barely within a 3-SE band around 0.05) to 4000 for tighter precision before reporting a "
        "verdict, since a narrow pass at low precision is not a confident calibration claim. This "
        "is a precision increase declared before re-running, not a re-roll after an unwanted "
        "result -- the estimator/statistic/seed-base are unchanged."
    ),
}


def main() -> None:
    sources = {
        "MIL-A (HIER)": SC / "results" / "hier_patient_oof.csv",
        "MIL-B (IER)": SC / "results" / "ier_patient_oof.csv",
        "mean-logistic": SC / "results" / "revision_v3" / "models" / "mean_logistic" / "patient_oof.csv",
    }

    # --- Step 1: null-simulation calibration (must run BEFORE we decide how to describe the
    # bootstrap p-values below -- not after cherry-picking a story from the real-data results).
    hier_predictions = pd.read_csv(sources["MIL-A (HIER)"])
    hier_df = build_evaluator_frame(
        hier_predictions, domain_col="tss", outcome_col="correct", group_col="seen_tss",
    )
    structure = hier_df[["patient_id", "fold", "label", "domain", "group"]].copy()
    calib = null_simulation_calibration(
        structure,
        n_null_datasets=NULL_CONFIG["n_null_datasets"],
        domain_tau=NULL_CONFIG["domain_tau"],
        baseline_logit=NULL_CONFIG["baseline_logit"],
        label_effect=NULL_CONFIG["label_effect"],
        n_bootstrap_reps=NULL_CONFIG["n_bootstrap_reps"],
        seed=NULL_CONFIG["seed"],
        alpha=NULL_CONFIG["alpha"],
    )
    relative_inflation = (calib.empirical_type1_rate - NULL_CONFIG["alpha"]) / NULL_CONFIG["alpha"]
    within_3se = abs(calib.empirical_type1_rate - NULL_CONFIG["alpha"]) <= 3 * calib.empirical_type1_se
    grossly_miscalibrated = calib.empirical_type1_rate > 3 * NULL_CONFIG["alpha"] or (
        calib.empirical_type1_rate < NULL_CONFIG["alpha"] / 3
    )
    nominal_ci_level = 0.95
    coverage_shortfall = nominal_ci_level - calib.ci_contains_zero_rate
    calibrated = within_3se and not grossly_miscalibrated and coverage_shortfall <= 0.01
    calib_report = {
        "config": NULL_CONFIG,
        "empirical_type1_rate": calib.empirical_type1_rate,
        "empirical_type1_se": calib.empirical_type1_se,
        "nominal_alpha": calib.nominal_alpha,
        "relative_inflation_vs_nominal": relative_inflation,
        "mean_ci_width": calib.mean_ci_width,
        "ci_contains_zero_rate": calib.ci_contains_zero_rate,
        "nominal_ci_level": nominal_ci_level,
        "ci_coverage_shortfall": coverage_shortfall,
        "within_3_se_of_nominal": within_3se,
        "grossly_miscalibrated": grossly_miscalibrated,
        "calibrated_within_3_se": calibrated,
        "verdict": (
            f"Under the generator's own marginal associational null for `group` (NOT a general "
            f"causal null -- see simulate_null_dataset docstring), the two-sided bootstrap tail "
            f"fraction rejected at nominal alpha={NULL_CONFIG['alpha']} in "
            f"{calib.empirical_type1_rate:.4f} of {NULL_CONFIG['n_null_datasets']} null datasets "
            f"({relative_inflation:+.0%} relative to nominal), and the reported 95% percentile "
            f"interval actually contained the true null value in only "
            f"{calib.ci_contains_zero_rate:.4f} of datasets (a {coverage_shortfall:.4f} "
            f"coverage shortfall vs. the nominal 0.95). "
            + (
                "Neither departure is large enough to call this grossly miscalibrated, but "
                "neither is negligible either; report these as EXPLORATORY percentile-bootstrap "
                "intervals, not calibrated confidence intervals, and do not draw a significance "
                "or cross-model ranking conclusion from where a given interval sits relative to "
                "zero."
                if calibrated else
                "This interval has NOT reached nominal coverage in the configuration checked "
                "here, and its tail fraction is NOT validated as an exact test. Report these as "
                "EXPLORATORY percentile-bootstrap intervals only: no p-value, no significance "
                "claim, and no conclusion drawn from whether an interval happens to exclude zero."
            )
        ),
    }
    with open(SC / "results" / "revision_v3" / "null_calibration.json", "w") as fh:
        json.dump(calib_report, fh, indent=2)
    print("=== Null-simulation calibration ===")
    print(json.dumps(calib_report, indent=2))
    print()

    # --- Step 2: real-data bootstrap for all three predictors, same evaluator --------------
    rows = []
    p_by_model = {}
    for name, path in sources.items():
        predictions = pd.read_csv(path)
        df = build_evaluator_frame(
            predictions, domain_col="tss", outcome_col="correct", group_col="seen_tss",
        )
        result = domain_cluster_bootstrap(df, n_reps=10000, seed=20260905)
        p_by_model[name] = result.bootstrap_p_two_sided
        rows.append({
            "model": name,
            "fold_label_standardized_gap": result.standardized_estimate,
            "pooled_gap_nonstandardized": result.pooled_estimate,
            "exploratory_percentile_bootstrap_ci95_low": result.ci95[0],
            "exploratory_percentile_bootstrap_ci95_high": result.ci95[1],
            "uncalibrated_tail_fraction_NOT_FOR_CITATION": result.bootstrap_p_two_sided,
            "n_bootstrap_full_strata": result.n_bootstrap_full_strata,
            "n_bootstrap_total": result.n_bootstrap_total,
            "n_declared_strata": result.n_declared_strata,
            "n_draws_missing_at_least_one_stratum": result.n_draws_missing_at_least_one_stratum,
            "n_domains": result.n_domains,
            "interval_is_calibrated_confidence_interval": calibrated,
        })
        print(f"{name}: standardized={result.standardized_estimate:.6f} "
              f"pooled={result.pooled_estimate:.6f} "
              f"exploratory_CI=[{result.ci95[0]:.4f}, {result.ci95[1]:.4f}] "
              f"(uncalibrated tail fraction, NOT a p-value: {result.bootstrap_p_two_sided:.4f}) "
              f"(n_domains={result.n_domains}, "
              f"missing_stratum_draws={result.n_draws_missing_at_least_one_stratum}/"
              f"{result.n_bootstrap_total})")

    # --- Step 3: NO significance/ranking claim is drawn from these intervals or from the tail
    # fractions above (Sect 2 finding: neither the tail-fraction's Type-I behavior nor the
    # interval's own empirical coverage reached nominal in the checked null configuration). Holm
    # correction across the declared primary family is computed ONLY if the calibration check
    # passed; it did not, so this is skipped and recorded as such, not silently set to Holm_p=p.
    assert set(p_by_model) == set(DECLARED_PRIMARY_FAMILY), "family must match what was declared"
    holm_adjusted = holm(p_by_model) if calibrated else {k: None for k in p_by_model}
    for row in rows:
        row["holm_adjusted_p_within_declared_primary_family"] = holm_adjusted[row["model"]]
        row["family_members"] = ";".join(DECLARED_PRIMARY_FAMILY)
        row["holm_skipped_reason"] = (
            None if calibrated else
            "calibration check failed (see null_calibration.json); no p-value exists to correct"
        )

    out = pd.DataFrame(rows)
    dest = SC / "results" / "revision_v3" / "inference_gap_recompute.csv"
    out.to_csv(dest, index=False)
    print(f"\nHolm-adjusted p (family = {DECLARED_PRIMARY_FAMILY}), "
          f"skipped because calibration failed: {not calibrated}")
    print(json.dumps(holm_adjusted, indent=2))
    print(f"\nwrote {dest}")

    # --- Step 4: secondary family (Brier, NLL, Confidence) for MIL-A/MIL-B -- item 5: fix ALL
    # outcomes with the shared evaluator, or explicitly drop the claim. CI is reported via the
    # SAME domain-cluster bootstrap; NO p-value/significance claim is made for these outcomes,
    # because the null-simulation calibration above was only run for a 0/1 (accuracy-like)
    # outcome -- calibration does not automatically transfer to a continuous outcome's
    # distribution, and re-deriving it here was out of this pass's time budget. This is stated
    # explicitly rather than silently reusing the accuracy calibration's verdict.
    secondary_rows = []
    for name, path in (("MIL-A (HIER)", sources["MIL-A (HIER)"]), ("MIL-B (IER)", sources["MIL-B (IER)"])):
        predictions = pd.read_csv(path)
        for outcome_col in ("brier", "nll", "confidence"):
            df = build_evaluator_frame(
                predictions, domain_col="tss", outcome_col=outcome_col, group_col="seen_tss",
            )
            result = domain_cluster_bootstrap(df, n_reps=10000, seed=20260905)
            secondary_rows.append({
                "model": name, "outcome": outcome_col,
                "fold_label_standardized_gap": result.standardized_estimate,
                "exploratory_percentile_bootstrap_ci95_low": result.ci95[0],
                "exploratory_percentile_bootstrap_ci95_high": result.ci95[1],
                "n_draws_missing_at_least_one_stratum": result.n_draws_missing_at_least_one_stratum,
                "n_bootstrap_total": result.n_bootstrap_total,
                "p_value_reported": False,
                "reason_no_p_value": (
                    "Null-simulation calibration was run for a 0/1 outcome only, and even there "
                    "did not reach nominal coverage/Type-I behavior; not assumed to transfer to "
                    "this continuous outcome. Reported as an exploratory interval only, with no "
                    "significance or ranking conclusion drawn from its position relative to zero."
                ),
            })
            print(f"{name} {outcome_col}: standardized_gap={result.standardized_estimate:.4f} "
                  f"exploratory_CI=[{result.ci95[0]:.4f}, {result.ci95[1]:.4f}] "
                  f"(no p-value, no significance claim)")
    secondary_out = pd.DataFrame(secondary_rows)
    secondary_dest = SC / "results" / "revision_v3" / "inference_gap_recompute_secondary.csv"
    secondary_out.to_csv(secondary_dest, index=False)
    print(f"wrote {secondary_dest}")
    print(f"wrote {SC / 'results' / 'revision_v3' / 'null_calibration.json'}")


if __name__ == "__main__":
    main()
