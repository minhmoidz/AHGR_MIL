#!/usr/bin/env python3
"""R1 future-development inner-split builder (offline, deterministic, fail-closed).

Builds a patient-level 80/20 inner TRAIN/VALIDATION split from the canonical
TCGA-Lung split == "train" population ONLY. This is a FUTURE-DEVELOPMENT
artifact: it requires retraining and is NOT pointed to by any active
sensitivity code during R1.

Outputs:
  splits/development/TCGA-Lung/inner_train_v1.csv
  splits/development/TCGA-Lung/inner_train_v1.metadata.json

Deterministic: seed = 20260808 + outer_fold, sorted output, byte-identical
regeneration. No feature bags, WSI images, checkpoints, or predictions touched.
"""

from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contracts.data_contracts import (  # noqa: E402
    CANONICAL_FOLD_FILES,
    LOCKED_PER_FOLD,
    load_and_validate_canonical_splits,
    sha256_file,
)

BASE_SEED = 20260808
OUT_ROOT = "splits/development/TCGA-Lung"
OUT_CSV = "inner_train_v1.csv"
OUT_META = "inner_train_v1.metadata.json"


def _patient_rows_for_fold(registry, fold: int) -> list[dict]:
    """Canonical TRAIN-only patients for a fold, with n_slides and label."""
    rows: list[dict] = []
    count_by_patient: Counter[str] = Counter()
    for rec in registry.folds[fold]:
        if rec.role == "train":
            count_by_patient[rec.patient_id] += 1
    for pid, n in sorted(count_by_patient.items()):
        label = registry.patients[pid].label
        cohort = registry.patients[pid].cohort
        rows.append({"patient_id": pid, "label": label, "cohort": cohort, "n_slides": n})
    return rows


def _split_patients(rows: list[dict], fold: int) -> tuple[list[str], list[str]]:
    """Deterministic 80/20 patient split stratified by label, seed=20260808+fold."""
    seed = BASE_SEED + fold
    rng = random.Random(seed)
    by_label: dict[str, list[str]] = {}
    for r in rows:
        by_label.setdefault(r["label"], []).append(r["patient_id"])
    train_ids: list[str] = []
    val_ids: list[str] = []
    for label, pids in sorted(by_label.items()):
        pids = sorted(pids)
        rng.shuffle(pids)
        n_val = max(1, round(len(pids) * 0.2))
        n_val = min(n_val, len(pids) - 1) if len(pids) > 1 else 0
        val_ids.extend(pids[:n_val])
        train_ids.extend(pids[n_val:])
    # deterministic order for reproducibility
    train_ids.sort()
    val_ids.sort()
    return train_ids, val_ids


def build(registry) -> tuple[list[dict], dict]:
    out_rows: list[dict] = []
    per_fold: dict[str, dict] = {}
    for fold in range(5):
        rows = _patient_rows_for_fold(registry, fold)
        train_ids, val_ids = _split_patients(rows, fold)
        id_to_row = {r["patient_id"]: r for r in rows}
        for pid in train_ids:
            r = id_to_row[pid]
            out_rows.append({
                "outer_fold": fold, "patient_id": pid, "label": r["label"],
                "cohort": r["cohort"], "inner_role": "TRAIN",
                "n_slides": r["n_slides"], "source_outer_role": "train",
            })
        for pid in val_ids:
            r = id_to_row[pid]
            out_rows.append({
                "outer_fold": fold, "patient_id": pid, "label": r["label"],
                "cohort": r["cohort"], "inner_role": "VALIDATION",
                "n_slides": r["n_slides"], "source_outer_role": "train",
            })
        per_fold[str(fold)] = {
            "inner_train_patients": len(train_ids),
            "inner_validation_patients": len(val_ids),
            "inner_train_slides": sum(id_to_row[p]["n_slides"] for p in train_ids),
            "inner_validation_slides": sum(id_to_row[p]["n_slides"] for p in val_ids),
            "per_class": {
                label: {
                    "inner_train_patients": sum(1 for p in train_ids if id_to_row[p]["label"] == label),
                    "inner_validation_patients": sum(1 for p in val_ids if id_to_row[p]["label"] == label),
                }
                for label in sorted({r["label"] for r in rows})
            },
        }
    # deterministic sorted output
    out_rows.sort(key=lambda r: (r["outer_fold"], r["patient_id"]))
    return out_rows, per_fold


def write_artifacts(registry) -> tuple[Path, Path, dict]:
    out_dir = Path(OUT_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / OUT_CSV
    meta_path = out_dir / OUT_META

    out_rows, per_fold = build(registry)
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "outer_fold", "patient_id", "label", "cohort",
            "inner_role", "n_slides", "source_outer_role",
        ])
        w.writeheader()
        for r in out_rows:
            w.writerow(r)

    metadata = {
        "schema_version": "1.0",
        "generated_utc": "2026-08-15T00:00:00Z",
        "requires_retraining": True,
        "compatible_with_existing_checkpoints": False,
        "scientific_use_status": "NOT_ACTIVE_UNTIL_R5_AND_RETRAINING",
        "population": "canonical split == 'train' ONLY",
        "unit": "patient_id",
        "ratio": {"inner_train": 0.8, "inner_validation": 0.2},
        "stratification": "patient label",
        "seed_rule": "20260808 + outer_fold",
        "source_outer_role": "train",
        "per_fold": per_fold,
        "inner_csv_sha256": sha256_file(csv_path),
        "n_inner_train_patients": sum(v["inner_train_patients"] for v in per_fold.values()),
        "n_inner_validation_patients": sum(v["inner_validation_patients"] for v in per_fold.values()),
        "reason": (
            "existing checkpoints were already trained on the complete canonical "
            "TRAIN role; this inner-validation subset is NOT independent for those "
            "checkpoints unless the model is retrained on inner TRAIN only."
        ),
    }
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return csv_path, meta_path, metadata


def main(argv=None) -> int:
    registry = load_and_validate_canonical_splits(Path("splits/canonical/TCGA-Lung"))
    csv_path, meta_path, _ = write_artifacts(registry)
    print(f"wrote {csv_path} ({csv_path.stat().st_size} bytes)")
    print(f"wrote {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())