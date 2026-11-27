"""Integration tests for cabv_cli.py (W3, post-review).

Covers the plan's required negative cases: negative/NaN weights, zero-sum Q, missing columns,
duplicate predictions (here: duplicate patient_id), inconsistent predictor declarations, and the
metadata-only / target-only / prediction-evaluation code paths.
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from soict_siteconfound.bounds_engine import CABVValidationError
from soict_siteconfound.cabv_cli import (
    check_registry_prediction_consistency,
    load_predictions,
    load_registry,
    load_target,
)

HERE = Path(__file__).resolve().parent


def _write_registry(tmp_path: Path) -> Path:
    df = pd.DataFrame({
        "sample": ["s1", "s2", "s3", "s4"],
        "patient": ["p1", "p2", "p3", "p4"],
        "site": ["A", "A", "B", "B"],
        "label": [0, 1, 0, 1],
    })
    path = tmp_path / "registry.csv"
    df.to_csv(path, index=False)
    return path


class _Args:
    def __init__(self, csv, label_col="label", site_col="site", patient_col="patient", sample_col="sample"):
        self.csv = str(csv)
        self.label_col = label_col
        self.site_col = site_col
        self.patient_col = patient_col
        self.sample_col = sample_col


def test_load_registry_rejects_missing_columns(tmp_path):
    path = _write_registry(tmp_path)
    args = _Args(path, label_col="not_a_column")
    with pytest.raises(ValueError):
        load_registry(args)


def test_load_registry_accepts_valid_csv(tmp_path):
    path = _write_registry(tmp_path)
    registry = load_registry(_Args(path))
    assert len(registry) == 4
    assert set(registry.columns) == {"label", "tss", "patient_id", "slide_id"}


def test_load_target_rejects_negative_weight(tmp_path):
    path = tmp_path / "target.csv"
    pd.DataFrame({"domain_id": ["A", "B"], "label": [0, 1], "weight": [-0.5, 1.5]}).to_csv(path, index=False)
    with pytest.raises(CABVValidationError):
        load_target(str(path))


def test_load_target_rejects_zero_sum(tmp_path):
    path = tmp_path / "target.csv"
    pd.DataFrame({"domain_id": ["A", "B"], "label": [0, 1], "weight": [0.0, 0.0]}).to_csv(path, index=False)
    with pytest.raises(CABVValidationError):
        load_target(str(path))


def test_load_target_accepts_valid_csv(tmp_path):
    path = tmp_path / "target.csv"
    pd.DataFrame({"domain_id": ["A", "B"], "label": [0, 1], "weight": [0.5, 0.5]}).to_csv(path, index=False)
    target = load_target(str(path))
    assert target == {("A", 0): 0.5, ("B", 1): 0.5}


def test_load_predictions_rejects_duplicate_patient_id(tmp_path):
    path = tmp_path / "preds.csv"
    pd.DataFrame({
        "patient_id": ["p1", "p1"], "label": [0, 0], "domain_id": ["A", "A"], "correct": [1.0, 0.0],
    }).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_predictions(str(path))


def test_load_predictions_rejects_missing_columns(tmp_path):
    path = tmp_path / "preds.csv"
    pd.DataFrame({"patient_id": ["p1"], "label": [0]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_predictions(str(path))


def test_registry_prediction_join_rejects_unknown_patient():
    registry = pd.DataFrame({
        "patient_id": ["p1", "p2"], "tss": ["A", "B"], "label": [0, 1], "slide_id": ["s1", "s2"],
    })
    predictions = pd.DataFrame({
        "patient_id": ["p1", "p_unknown"], "label": [0, 1], "domain": ["A", "A"], "correct": [1.0, 1.0],
    })
    with pytest.raises(CABVValidationError):
        check_registry_prediction_consistency(registry, predictions)


def test_registry_prediction_join_rejects_label_mismatch():
    registry = pd.DataFrame({
        "patient_id": ["p1", "p2"], "tss": ["A", "B"], "label": [0, 1], "slide_id": ["s1", "s2"],
    })
    predictions = pd.DataFrame({
        "patient_id": ["p1"], "label": [1], "domain": ["A"], "correct": [1.0],
    })  # registry says p1's label is 0, predictions claims 1
    with pytest.raises(CABVValidationError):
        check_registry_prediction_consistency(registry, predictions)


def test_registry_prediction_join_rejects_total_domain_scheme_mismatch():
    registry = pd.DataFrame({
        "patient_id": ["p1", "p2"], "tss": ["05", "18"], "label": [0, 1], "slide_id": ["s1", "s2"],
    })
    predictions = pd.DataFrame({
        "patient_id": ["p1", "p2"], "label": [0, 1], "domain": ["5", "18000"], "correct": [1.0, 1.0],
    })  # "05" vs "5": a numeric-coercion-style mismatch, zero real overlap
    with pytest.raises(CABVValidationError):
        check_registry_prediction_consistency(registry, predictions)


def test_registry_prediction_join_accepts_valid_join_and_reports_diagnostics():
    registry = pd.DataFrame({
        "patient_id": ["p1", "p2"], "tss": ["A", "B"], "label": [0, 1], "slide_id": ["s1", "s2"],
    })
    predictions = pd.DataFrame({
        "patient_id": ["p1", "p2"], "label": [0, 1], "domain": ["A", "B"], "correct": [1.0, 0.0],
    })
    diagnostics = check_registry_prediction_consistency(registry, predictions)
    assert diagnostics["n_prediction_patients_in_registry"] == 2
    assert diagnostics["n_prediction_domains_outside_registry"] == 0


def test_registry_prediction_join_accepts_multislide_patient_registry():
    # Round-2 regression: the round-1 implementation built its per-patient label lookup by
    # index-assigning the FULL-length (non-deduplicated) patient_id series onto the already-
    # deduplicated frame, raising a pandas length-mismatch ValueError for any registry with a
    # genuine multi-slide patient -- the NORMAL case for this project's own WSI registries.
    registry = pd.DataFrame({
        "patient_id": ["p1", "p1", "p2"], "tss": ["A", "A", "B"], "label": [0, 0, 1],
        "slide_id": ["s1", "s2", "s3"],
    })
    predictions = pd.DataFrame({
        "patient_id": ["p1", "p2"], "label": [0, 1], "domain": ["A", "B"], "correct": [1.0, 0.0],
    })
    diagnostics = check_registry_prediction_consistency(registry, predictions)  # must not raise
    assert diagnostics["n_prediction_patients_in_registry"] == 2


def test_registry_prediction_join_rejects_internally_inconsistent_multislide_registry():
    # A registry where the SAME patient's two slide rows disagree on label must be rejected
    # before any join is attempted, not silently resolved by drop_duplicates picking one row.
    registry = pd.DataFrame({
        "patient_id": ["p1", "p1"], "tss": ["A", "A"], "label": [0, 1],  # conflicting label
        "slide_id": ["s1", "s2"],
    })
    predictions = pd.DataFrame({
        "patient_id": ["p1"], "label": [0], "domain": ["A"], "correct": [1.0],
    })
    with pytest.raises(CABVValidationError):
        check_registry_prediction_consistency(registry, predictions)


def test_registry_prediction_join_rejects_swapped_domains_same_vocabulary():
    # Round-2 regression: two patients whose domains are SWAPPED between registry and
    # predictions (each domain individually still a valid registry domain, so a
    # vocabulary-overlap-only check sees no problem) must be rejected by a per-patient check.
    registry = pd.DataFrame({
        "patient_id": ["p1", "p2"], "tss": ["A", "B"], "label": [0, 1], "slide_id": ["s1", "s2"],
    })
    predictions = pd.DataFrame({
        "patient_id": ["p1", "p2"], "label": [0, 1], "domain": ["B", "A"], "correct": [1.0, 0.0],
    })
    with pytest.raises(CABVValidationError):
        check_registry_prediction_consistency(registry, predictions)


def test_load_registry_preserves_zero_padded_tss_codes(tmp_path):
    # "05" must never become the integer 5 through the CSV loader (R04 discipline).
    path = tmp_path / "registry.csv"
    pd.DataFrame({
        "sample": ["s1", "s2"], "patient": ["p1", "p2"], "site": ["05", "18"], "label": [0, 1],
    }).to_csv(path, index=False)
    registry = load_registry(_Args(path))
    assert registry.tss.tolist() == ["05", "18"]


def test_load_predictions_preserves_zero_padded_domain_codes(tmp_path):
    path = tmp_path / "preds.csv"
    pd.DataFrame({
        "patient_id": ["p1"], "label": [0], "domain_id": ["05"], "correct": [1.0],
    }).to_csv(path, index=False)
    predictions = load_predictions(str(path))
    assert predictions.domain.tolist() == ["05"]


def test_load_predictions_accepts_valid_csv(tmp_path):
    path = tmp_path / "preds.csv"
    pd.DataFrame({
        "patient_id": ["p1", "p2"], "label": [0, 1], "domain_id": ["A", "B"], "correct": [1.0, 0.0],
    }).to_csv(path, index=False)
    predictions = load_predictions(str(path))
    assert "domain" in predictions.columns


# --- End-to-end CLI smoke tests (subprocess, matching how a user actually invokes it) ----------

def _run_cli(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "soict_siteconfound.cabv_cli", *args],
        cwd=str(HERE.parent), capture_output=True, text=True,
    )


def test_cli_metadata_only_smoke(tmp_path):
    registry_path = _write_registry(tmp_path)
    out_path = tmp_path / "out.json"
    result = _run_cli([
        "--csv", str(registry_path), "--label-col", "label", "--site-col", "site",
        "--patient-col", "patient", "--sample-col", "sample", "--out", str(out_path),
    ])
    assert result.returncode == 0, result.stderr
    payload = json.loads(out_path.read_text())
    assert payload["schema_version"] == "cabv-3.0"
    assert payload["prediction_evaluation"] is None
    assert payload["declared_target_source"] == "DEFAULT_DIAGNOSTIC_TARGET"
    assert "metadata_certificate" in payload


def _write_site_only_lookup(tmp_path: Path, rows: dict) -> Path:
    path = tmp_path / "lookup.csv"
    pd.DataFrame({
        "domain_id": list(rows.keys()), "predicted_label": list(rows.values()),
    }).to_csv(path, index=False)
    return path


def test_cli_with_predictions_site_only_smoke(tmp_path):
    registry_path = _write_registry(tmp_path)
    preds_path = tmp_path / "preds.csv"
    pd.DataFrame({
        "patient_id": ["p1", "p2", "p3", "p4"], "label": [0, 1, 0, 1],
        "domain_id": ["A", "A", "B", "B"], "correct": [1.0, 0.0, 0.0, 1.0],
    }).to_csv(preds_path, index=False)
    # Frozen lookup consistent with the predictions above: g(A)=0 (correct iff label==0, matches
    # correct=[1,0] for A's two rows), g(B)=1 (correct iff label==1, matches correct=[0,1] for B).
    lookup_path = _write_site_only_lookup(tmp_path, {"A": 0, "B": 1})
    out_path = tmp_path / "out.json"
    result = _run_cli([
        "--csv", str(registry_path), "--label-col", "label", "--site-col", "site",
        "--patient-col", "patient", "--sample-col", "sample", "--out", str(out_path),
        "--predictions", str(preds_path), "--predictor-type", "SITE_ONLY",
        "--site-only-lookup", str(lookup_path),
    ])
    assert result.returncode == 0, result.stderr
    payload = json.loads(out_path.read_text())
    pe = payload["prediction_evaluation"]
    assert pe["predictor_type"] == "SITE_ONLY"
    assert pe["is_exact"] is True
    assert pe["lower_bound"] == pe["upper_bound"]


def test_cli_site_only_requires_frozen_lookup_not_predictions(tmp_path):
    # R08/CLI regression (post-review): SITE_ONLY must be REJECTED, not silently accepted, when
    # no frozen --site-only-lookup is supplied -- it must never fall back to fitting from
    # --predictions' own labels.
    registry_path = _write_registry(tmp_path)
    preds_path = tmp_path / "preds.csv"
    pd.DataFrame({
        "patient_id": ["p1", "p2"], "label": [0, 1], "domain_id": ["A", "B"], "correct": [1.0, 1.0],
    }).to_csv(preds_path, index=False)
    out_path = tmp_path / "out.json"
    result = _run_cli([
        "--csv", str(registry_path), "--label-col", "label", "--site-col", "site",
        "--patient-col", "patient", "--sample-col", "sample", "--out", str(out_path),
        "--predictions", str(preds_path), "--predictor-type", "SITE_ONLY",
    ])
    assert result.returncode != 0
    assert "site-only-lookup" in result.stderr or "site_only_lookup" in result.stderr


def test_cli_site_only_does_not_turn_a_wrong_prediction_into_exact_accuracy_one(tmp_path):
    # Reviewer's exact required regression: a SINGLE target cell whose real observed correctness
    # is 0 must NOT be reported as exact accuracy=1 just because the (frozen, honestly declared)
    # lookup's prediction disagrees with that cell's true label. Domain "A" has exactly one
    # patient at label=1, and the FROZEN lookup g(A)=0 -- so the real prediction is WRONG there
    # (correct=0.0). A circular implementation that re-derives g from the evaluation labels
    # would report g(A)=1 (matching the only label present) and claim accuracy=1; the fixed
    # implementation must use the frozen g=0 and report the true, exact value 0.0 (or reject
    # inconsistency, but never silently invert the observed correctness).
    registry_path = _write_registry(tmp_path)
    preds_path = tmp_path / "preds.csv"
    # p2 is domain A, label 1 in the base registry (_write_registry) -- reuse it (not a fresh
    # patient_id) so this test also exercises the registry-prediction join check rather than
    # bypassing it.
    pd.DataFrame({
        "patient_id": ["p2"], "label": [1], "domain_id": ["A"], "correct": [0.0],
    }).to_csv(preds_path, index=False)
    lookup_path = _write_site_only_lookup(tmp_path, {"A": 0})
    out_path = tmp_path / "out.json"
    result = _run_cli([
        "--csv", str(registry_path), "--label-col", "label", "--site-col", "site",
        "--patient-col", "patient", "--sample-col", "sample", "--out", str(out_path),
        "--predictions", str(preds_path), "--predictor-type", "SITE_ONLY",
        "--site-only-lookup", str(lookup_path),
        "--target", str(_write_uniform_target(tmp_path, [("A", 1)])),
    ])
    assert result.returncode == 0, result.stderr
    payload = json.loads(out_path.read_text())
    pe = payload["prediction_evaluation"]
    assert pe["lower_bound"] == pe["upper_bound"] == 0.0  # NOT 1.0


def _write_uniform_target(tmp_path: Path, cells: list) -> Path:
    weight = 1.0 / len(cells)
    path = tmp_path / "target.csv"
    pd.DataFrame({
        "domain_id": [c[0] for c in cells], "label": [c[1] for c in cells],
        "weight": [weight] * len(cells),
    }).to_csv(path, index=False)
    return path


def test_cli_predictor_type_required_default_label(tmp_path):
    registry_path = _write_registry(tmp_path)
    preds_path = tmp_path / "preds.csv"
    pd.DataFrame({
        "patient_id": ["p1", "p2"], "label": [0, 1], "domain_id": ["A", "B"], "correct": [1.0, 1.0],
    }).to_csv(preds_path, index=False)
    out_path = tmp_path / "out.json"
    result = _run_cli([
        "--csv", str(registry_path), "--label-col", "label", "--site-col", "site",
        "--patient-col", "patient", "--sample-col", "sample", "--out", str(out_path),
        "--predictions", str(preds_path), "--predictor-type", "CONSTANT",
    ])
    assert result.returncode != 0
    assert "default-label" in result.stderr or "default_label" in result.stderr


def test_load_registry_preserves_split_and_fold_columns(tmp_path):
    df = pd.DataFrame({
        "sample": ["s1", "s2"],
        "patient": ["p1", "p2"],
        "site": ["A", "B"],
        "label": [0, 1],
        "split": ["train", "test"],
        "fold": [0, 0],
    })
    path = tmp_path / "registry_with_split.csv"
    df.to_csv(path, index=False)
    args = _Args(path)
    args.split_col = "split"
    args.fold_col = "fold"
    reg = load_registry(args)
    assert "split" in reg.columns
    assert "fold" in reg.columns
    assert list(reg["split"]) == ["train", "test"]


def test_cli_metadata_certificate_reports_patient_and_site_overlap(tmp_path):
    df = pd.DataFrame({
        "sample": ["s1", "s2", "s3"],
        "patient": ["p1", "p2", "p1"],  # p1 is in both train and test!
        "site": ["A", "B", "A"],         # site A is in both train and test!
        "label": [0, 1, 0],
        "split": ["train", "train", "test"],
    })
    path = tmp_path / "registry_leaked.csv"
    df.to_csv(path, index=False)
    out_path = tmp_path / "out.json"
    result = _run_cli([
        "--csv", str(path), "--label-col", "label", "--site-col", "site",
        "--patient-col", "patient", "--sample-col", "sample", "--out", str(out_path),
        "--split-col", "split",
    ])
    assert result.returncode == 0, result.stderr
    payload = json.loads(out_path.read_text())
    cert = payload["metadata_certificate"]
    assert "PATIENT-OVERLAP" in cert["findings"]
    assert "TRAIN-TEST-SITE-OVERLAP" in cert["findings"]
    assert cert["split_audit"]["status"] == "ASSESSED"
    assert cert["split_audit"]["train_test_patient_overlap"] == 1
    assert cert["split_audit"]["train_test_site_overlap_count"] == 1

