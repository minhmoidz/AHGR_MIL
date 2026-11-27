"""W2: recompute the MIL-A/MIL-B/mean-logistic/TSS-only comparison with the predictor-aware
bounds_engine, replacing the R02-defective `partial_identification.model_bound` comparison.
Writes results/revision_v3/predictor_bounds.csv and prints a before/after summary against the
pre-revision results/partial_identification.json (kept untouched for the diff).

R05 resolution (post-review): the HIER/IER/mean-logistic OOF files each pool predictions from 5
different fold-specific models. This script now computes BOTH the pooled cell-accuracy bound (the
"pooled descriptive fallback") AND the plan's Section 6.3 *preferred* fixed-collection bound
(bounds_engine.fixed_collection_accuracy_bounds: each fold's own predictor evaluated only on its
own fold's test cells, combined with declared patient-count fold weights). The fixed-collection
bound is materially wider and is the one used for the "contains the site-only exact value" claim
in the manuscript -- the pooled number is reported alongside for transparency, not as the basis
for that claim.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SC = ROOT / "soict_siteconfound"
sys.path.insert(0, str(SC))
from bounds_engine import (  # noqa: E402
    PredictorType,
    cell_accuracy_from_predictions,
    fixed_collection_accuracy_bounds,
    predictor_aware_accuracy_bounds,
    q_uniform,
)

OLD_JSON = SC / "results" / "partial_identification.json"


def load_mean_logistic() -> pd.DataFrame:
    path = SC / "results" / "revision_v3" / "models" / "mean_logistic" / "patient_oof.csv"
    frame = pd.read_csv(path).rename(columns={"tss": "domain"})
    frame["domain"] = frame.domain.astype(str)
    return frame


def main() -> None:
    hier_oof = pd.read_csv(SC / "results" / "hier_patient_oof.csv").rename(columns={"tss": "domain"})
    hier_oof["domain"] = hier_oof.domain.astype(str)
    ier_oof = pd.read_csv(SC / "results" / "ier_patient_oof.csv").rename(columns={"tss": "domain"})
    ier_oof["domain"] = ier_oof.domain.astype(str)
    logistic_oof = load_mean_logistic()

    registry = hier_oof[["patient_id", "domain", "label"]].drop_duplicates("patient_id")
    target = q_uniform(registry, label_universe=[0, 1])  # DEFAULT_DIAGNOSTIC_TARGET, D0 raw TSS
    n_sites = registry.domain.nunique()

    rows = []

    # --- TSS-only: Proposition 2, exact value, no positivity needed --------------------
    g = registry.groupby("domain").label.agg(lambda x: int(x.value_counts().index[0])).to_dict()
    site_only_bounds = predictor_aware_accuracy_bounds(
        target, {}, PredictorType.SITE_ONLY, site_only_lookup_table=g,
    )
    rows.append({
        "predictor": "TSS-only (site-only lookup)", "predictor_type": "SITE_ONLY",
        "method": "exact", "target": "uniform over observed (TSS,label), K=2",
        "lower_bound": site_only_bounds.lower, "upper_bound": site_only_bounds.upper,
        "width": site_only_bounds.upper - site_only_bounds.lower,
        "is_exact": site_only_bounds.is_exact, "rule": site_only_bounds.missing_cell_bound_rule,
        "note": "Exact 1/K=0.5 by Proposition 2; NOT an interval derived from [0,1] fill-in.",
    })

    # --- HIER / IER / mean-logistic: GENERIC predictors, both pooled and fixed-collection (R05) --
    models = (
        ("MIL-A (HIER)", hier_oof),
        ("MIL-B (IER)", ier_oof),
        ("mean-logistic", logistic_oof),
    )
    fixed_results = {}
    for name, oof in models:
        cell_acc = cell_accuracy_from_predictions(oof[["domain", "label", "correct"]])
        pooled = predictor_aware_accuracy_bounds(target, cell_acc, PredictorType.GENERIC)
        rows.append({
            "predictor": name, "predictor_type": "GENERIC",
            "method": "pooled_5fold_fallback",
            "target": "uniform over observed (TSS,label), K=2",
            "lower_bound": pooled.lower, "upper_bound": pooled.upper,
            "width": pooled.upper - pooled.lower, "is_exact": pooled.is_exact,
            "rule": pooled.missing_cell_bound_rule,
            "note": (
                "R05 pooled descriptive fallback: treats the union of all 5 folds' predictions "
                "as one flat cell-accuracy table. UNDERSTATES uncertainty relative to the fixed-"
                "collection row below -- reported for transparency, not as the basis for any "
                "'contains the site-only value' claim."
            ),
        })
        fixed = fixed_collection_accuracy_bounds(oof, target, weight_scheme="patient_count")
        fixed_results[name] = fixed
        rows.append({
            "predictor": name, "predictor_type": "GENERIC",
            "method": "fixed_collection_5_fold_predictors_patient_count_weights",
            "target": "uniform over observed (TSS,label), K=2",
            "lower_bound": fixed.lower, "upper_bound": fixed.upper,
            "width": fixed.upper - fixed.lower, "is_exact": False,
            "rule": "FIXED_COLLECTION_per_fold_own_test_support",
            "note": (
                "Plan Sect 6.3 preferred option: 5 separate fixed predictors f_0..f_4, each "
                "bounded using ONLY its own fold's test-set cell accuracies, combined with "
                "declared weights pi_k=n_k/N. This is the number used for the 'contains 0.5' "
                "claim in the manuscript."
            ),
        })

    out = pd.DataFrame(rows)
    dest = SC / "results" / "revision_v3" / "predictor_bounds.csv"
    out.to_csv(dest, index=False)
    print(out.to_string(index=False))
    print(f"\nn_sites={n_sites}")

    # --- Before/after against the old (R02-defective) headline -------------------------
    if OLD_JSON.exists():
        old = json.loads(OLD_JSON.read_text())
        print("\n--- BEFORE (results/partial_identification.json, R02-defective) ---")
        for k in ("MIL-A", "MIL-B", "TSS-only"):
            m = old.get("models", {}).get(k)
            if m:
                print(k, {
                    "lower": m["site_standardized_lower_bound"],
                    "upper": m["site_standardized_upper_bound"],
                })
        print("old interval_overlap:", old.get("interval_overlap"))

    print("\n--- AFTER (this script, predictor-aware, R05-resolved via fixed-collection bounds) ---")
    print("TSS-only is now an EXACT VALUE (0.5), not an interval. The reportable comparison is "
          "whether each model's FIXED-COLLECTION interval contains 0.5:")
    for name, fixed in fixed_results.items():
        contains = fixed.lower <= site_only_bounds.lower <= fixed.upper
        print(f"{name}: fixed-collection [{fixed.lower:.4f}, {fixed.upper:.4f}] "
              f"contains TSS-only exact value 0.5? {contains}")


if __name__ == "__main__":
    main()
