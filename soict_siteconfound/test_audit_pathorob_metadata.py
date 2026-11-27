"""R14 regression tests: PathoROB's registry has no real patient identifier, so no
patient-keyed field may ever leak into the report, and every dataset entry must carry an
explicit NOT_ASSESSED note rather than silently omitting the check."""
import csv
from pathlib import Path

import pytest

try:
    from .audit_pathorob_metadata import (
        PATIENT_LEVEL_NOT_ASSESSED_NOTE,
        compact,
        observational_registry,
    )
    from .identifiability_certificate import support_certificate
except ImportError:  # pragma: no cover
    from audit_pathorob_metadata import (
        PATIENT_LEVEL_NOT_ASSESSED_NOTE,
        compact,
        observational_registry,
    )
    from identifiability_certificate import support_certificate


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_observational_registry_assigns_slide_id_as_patient_id_placeholder(tmp_path):
    path = tmp_path / "single_label.csv"
    _write_csv(path, [
        {"slide_id": "s1", "biological_class": "A", "medical_center": "X"},
        {"slide_id": "s2", "biological_class": "B", "medical_center": "X"},
        {"slide_id": "s3", "biological_class": "A", "medical_center": "Y"},
        {"slide_id": "s4", "biological_class": "B", "medical_center": "Y"},
    ])
    registry, unit = observational_registry(path)
    assert unit == "slide"
    # patient_id is a slide_id placeholder, not a real identifier -- this is documented, not hidden.
    assert (registry.patient_id == registry.slide_id).all()


def test_compact_never_reports_a_patient_keyed_field(tmp_path):
    path = tmp_path / "single_label.csv"
    _write_csv(path, [
        {"slide_id": "s1", "biological_class": "A", "medical_center": "X"},
        {"slide_id": "s2", "biological_class": "B", "medical_center": "X"},
        {"slide_id": "s3", "biological_class": "A", "medical_center": "Y"},
        {"slide_id": "s4", "biological_class": "B", "medical_center": "Y"},
    ])
    registry, _ = observational_registry(path)
    certificate = support_certificate(registry)
    assert "n_patients" in certificate  # confirms the underlying engine DOES compute it...
    reported = compact(certificate)
    # ...but compact() must never surface it, or any other patient-keyed field, for this registry.
    forbidden = {"n_patients", "patient_overlap", "effective_support_by_min_patients_per_cell"}
    assert not (forbidden & set(reported.keys()))


def test_patient_level_not_assessed_note_is_explicit_and_non_empty():
    assert "NOT_ASSESSED" in PATIENT_LEVEL_NOT_ASSESSED_NOTE
    assert "patient" in PATIENT_LEVEL_NOT_ASSESSED_NOTE.lower()
