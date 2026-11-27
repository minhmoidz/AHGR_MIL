"""Audit the fold-mixture estimand used for the lung OOF table.

The reported object is a finite collection of five fold-specific predictors,
not one predictor evaluated five times.  A single target Q is fixed over the
68 registry TSS codes and two labels.  Predictor f_k is evaluated only on
fold k; its unobserved target cells receive the declared [0, 1] accuracy
range.  Fold bounds are combined with predeclared patient-count weights.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .bounds_engine import fixed_collection_accuracy_bounds, q_uniform
except ImportError:  # pragma: no cover - direct script execution
    from bounds_engine import fixed_collection_accuracy_bounds, q_uniform


MODELS = {
    "MIL-A": ("hier_patient_oof.csv", "hier_oof_site_join.csv"),
    "MIL-B": ("ier_patient_oof.csv", "ier_oof_site_join.csv"),
}


def _reaggregate_slides(slides: pd.DataFrame) -> pd.DataFrame:
    """Apply the frozen slide-to-patient rule used by the paper."""
    required = {"patient_id", "fold", "label", "tss", "prob"}
    missing = required.difference(slides.columns)
    if missing:
        raise ValueError(f"slide artifact is missing columns: {sorted(missing)}")
    for column in ("fold", "label", "tss"):
        if slides.groupby("patient_id")[column].nunique().gt(1).any():
            raise ValueError(f"{column} is not constant within patient")
    patients = (
        slides.groupby("patient_id", as_index=False)
        .agg(fold=("fold", "first"), label=("label", "first"),
             tss=("tss", "first"), probability=("prob", "mean"),
             n_slides=("prob", "size"))
    )
    patients["prediction"] = (patients.probability >= 0.5).astype(int)
    patients["correct"] = (patients.prediction == patients.label).astype(float)
    return patients


def _verify_patient_artifact(stored: pd.DataFrame, slides: pd.DataFrame) -> None:
    recomputed = _reaggregate_slides(slides)
    columns = ["patient_id", "fold", "label", "tss", "probability",
               "n_slides", "prediction", "correct"]
    left = stored[columns].sort_values("patient_id").reset_index(drop=True)
    right = recomputed[columns].sort_values("patient_id").reset_index(drop=True)
    if left[["patient_id", "fold", "label", "tss", "n_slides", "prediction"]].astype(str).equals(
        right[["patient_id", "fold", "label", "tss", "n_slides", "prediction"]].astype(str)
    ) is False:
        raise AssertionError("stored patient rows differ from slide reaggregation")
    if not np.allclose(left.probability, right.probability, rtol=0, atol=1e-12):
        raise AssertionError("stored patient probabilities differ from slide means")
    if not np.array_equal(left.correct.to_numpy(), right.correct.to_numpy()):
        raise AssertionError("stored patient correctness differs at threshold >= 0.5")


def audit(results: Path) -> tuple[pd.DataFrame, dict]:
    loaded: dict[str, pd.DataFrame] = {}
    for model, (patient_name, slide_name) in MODELS.items():
        patient = pd.read_csv(results / patient_name)
        slides = pd.read_csv(results / slide_name)
        _verify_patient_artifact(patient, slides)
        if patient.patient_id.duplicated().any():
            raise ValueError(f"{model}: patient appears more than once in OOF rows")
        loaded[model] = patient.rename(columns={"tss": "domain"})
        loaded[model]["domain"] = loaded[model].domain.astype(str).str.zfill(2)

    reference = loaded["MIL-A"][["patient_id", "fold", "domain", "label"]]
    for model, frame in loaded.items():
        keys = frame[["patient_id", "fold", "domain", "label"]]
        if not reference.sort_values("patient_id").reset_index(drop=True).equals(
            keys.sort_values("patient_id").reset_index(drop=True)
        ):
            raise AssertionError(f"{model}: OOF registry differs from MIL-A")

    target = q_uniform(reference.rename(columns={"domain": "domain"}), label_universe=[0, 1])
    rows: list[dict] = []
    aggregate: dict[str, dict] = {}
    for model, frame in loaded.items():
        bound = fixed_collection_accuracy_bounds(frame, target, weight_scheme="patient_count")
        aggregate[model] = {
            "lower": bound.lower,
            "upper": bound.upper,
            "width": bound.upper - bound.lower,
        }
        for item in bound.per_fold:
            rows.append({"model": model, **item})

    audit_frame = pd.DataFrame(rows)
    metadata = {
        "estimand": "patient-count-weighted mixture of fold-specific predictor accuracies",
        "formula": "sum_k pi_k R_Q(f_k; K_k)",
        "target": "uniform over the fixed 68-TSS by 2-label registry universe",
        "n_target_cells": len(target),
        "fold_weighting": "pi_k = n_k / N, fixed without using outcomes",
        "domain_universe_fixed_across_folds": True,
        "support_rule": "O_k contains cells observed in fold k test patients only",
        "patient_aggregation": "arithmetic mean of slide probabilities; class 1 iff mean >= 0.5",
        "interpretation": "finite-collection envelope; not a population confidence set",
        "aggregate": aggregate,
    }
    return audit_frame, metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="soict_siteconfound/results")
    parser.add_argument("--out-dir", default="soict_siteconfound/results/revision_v6")
    args = parser.parse_args()
    frame, metadata = audit(Path(args.results))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "oof_fold_audit.csv", index=False)
    (out / "oof_estimand.json").write_text(json.dumps(metadata, indent=2) + "\n")
    lines = ["% Generated by audit_oof_estimand.py -- do not edit."]
    for fold in sorted(frame.fold.unique()):
        block = frame[frame.fold == fold].set_index("model")
        common = block.loc["MIL-A"]
        a, b = block.loc["MIL-A"], block.loc["MIL-B"]
        lines.append(
            f"{int(fold)} & {int(common.n_patients)} & {common.weight:.3f} & "
            f"{common.observed_target_mass:.3f} & {common.absent_target_mass:.3f} & "
            f"[{a.lower:.3f}, {a.upper:.3f}] & [{b.lower:.3f}, {b.upper:.3f}] \\\\"
        )
    (out / "tab_oof_fold_audit.tex").write_text("\n".join(lines) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
