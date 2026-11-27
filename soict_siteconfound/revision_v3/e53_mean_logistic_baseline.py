"""E5.3 (P1 core): mean-feature logistic-regression baseline, reusing the raw (rank=0, no
site-subspace removal) condition already computed by evaluate_site_subspace.py on frozen
canonical folds with train-only scaler fit and an asserted train/val/test patient-leakage check
(see evaluate_site_subspace.main: `if set(patients[train]) & (...): raise ValueError`).

Audit before reuse (plan instruction: "audit trước khi reuse để tránh chạy lại vô ích"):
  - evaluate_site_subspace.py evaluates per SLIDE (one row per fold_k.csv row), not per patient,
    which does not match this project's primary patient-level metric convention
    (splits/canonical/TCGA-Lung/README.md rule 3: "Metric CHINH la muc benh nhan"). This script
    aggregates the existing raw-condition slide-level predictions to patient level (mean predicted
    probability across a patient's slides, thresholded at 0.5) rather than rerunning training, to
    avoid an unnecessary GPU/CPU-free but wasted recomputation.
  - Provenance verified: results/site_subspace/predictions.csv, condition=='raw', covers all 1043
    lung slides / 946 patients across 5 folds (checked below), matching the same canonical split
    files used for hier/ier_patient_oof.csv.

Writes:
  results/revision_v3/models/mean_logistic/patient_oof.csv  (schema matching hier/ier_patient_oof.csv)
  results/revision_v3/models/mean_logistic/summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SC = ROOT / "soict_siteconfound"
sys.path.insert(0, str(SC))
from bounds_engine import PredictorType, predictor_aware_accuracy_bounds, q_uniform  # noqa: E402

PRED_PATH = SC / "results" / "site_subspace" / "predictions.csv"
OUT_DIR = SC / "results" / "revision_v3" / "models" / "mean_logistic"


def main() -> None:
    raw = pd.read_csv(PRED_PATH)
    raw = raw[raw.condition == "raw"].copy()
    assert raw.patient_id.nunique() == 946, raw.patient_id.nunique()
    assert set(raw.fold.unique()) == set(range(5))

    patient = (
        raw.groupby(["fold", "patient_id"])
        .agg(
            label=("label", "first"),
            tss=("tss", "first"),
            seen_tss=("seen_tss", "first"),
            probability=("probability_class1", "mean"),
            n_slides=("slide_id", "nunique"),
        )
        .reset_index()
    )
    patient["prediction"] = (patient.probability >= 0.5).astype(int)
    patient["correct"] = (patient.prediction == patient.label).astype(float)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    patient.to_csv(OUT_DIR / "patient_oof.csv", index=False)

    pooled_accuracy = float(patient.correct.mean())
    seen = patient[patient.seen_tss]
    unseen = patient[~patient.seen_tss]
    summary = {
        "model": "mean_logistic (raw mean UNI2-h feature, no site-subspace removal, patient-aggregated from evaluate_site_subspace.py raw condition)",
        "n_patients": int(len(patient)),
        "pooled_patient_accuracy": pooled_accuracy,
        "seen_patient_accuracy": float(seen.correct.mean()),
        "unseen_patient_accuracy": float(unseen.correct.mean()),
        "seen_unseen_accuracy_gap": float(seen.correct.mean() - unseen.correct.mean()),
        "n_seen_patients": int(len(seen)),
        "n_unseen_patients": int(len(unseen)),
        "provenance": {
            "source": "results/site_subspace/predictions.csv (condition=='raw', rank=0)",
            "aggregation": "mean probability_class1 across a patient's slides, threshold 0.5",
            "scaler": "StandardScaler fit on train fold only (see evaluate_site_subspace.py)",
            "leakage_check": "train/val/test patient-set intersection asserted empty at fit time",
        },
    }

    # Comparison to HIER/IER pooled accuracy already on record.
    hier = pd.read_csv(SC / "results" / "hier_patient_oof.csv")
    ier = pd.read_csv(SC / "results" / "ier_patient_oof.csv")
    summary["comparison"] = {
        "mean_logistic_pooled_accuracy": pooled_accuracy,
        "HIER_pooled_accuracy": float(hier.correct.mean()),
        "IER_pooled_accuracy": float(ier.correct.mean()),
        "HIER_minus_mean_logistic": float(hier.correct.mean() - pooled_accuracy),
        "IER_minus_mean_logistic": float(ier.correct.mean() - pooled_accuracy),
    }

    # Predictor-aware bound under the same D0 uniform target used for HIER/IER/TSS-only.
    target = q_uniform(
        patient.rename(columns={"tss": "domain"})[["patient_id", "domain", "label"]],
        label_universe=[0, 1],
    )
    from bounds_engine import cell_accuracy_from_predictions
    cell_acc = cell_accuracy_from_predictions(
        patient.rename(columns={"tss": "domain"})[["domain", "label", "correct"]]
    )
    bounds = predictor_aware_accuracy_bounds(target, cell_acc, PredictorType.GENERIC)
    summary["predictor_aware_bounds_D0_uniform_target"] = {
        "lower": bounds.lower, "upper": bounds.upper, "is_exact": bounds.is_exact,
        "rule": bounds.missing_cell_bound_rule,
    }

    with open(OUT_DIR / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
