"""W0 data-integrity check: canonical TCGA-Lung/-Kidney splits vs MIL OOF predictions.

Read-only. Does not modify canonical splits, checkpoints or predictions. Writes
results/revision_v3/data_integrity.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SC = ROOT / "soict_siteconfound"
sys.path.insert(0, str(SC))
from audit_metadata import TASKS, load_task  # noqa: E402

SPLIT_ROOT = ROOT / "Meta_Ours" / "w8yi_suite" / "common" / "splits"


def check_task(task: str, cohorts: list[str]) -> dict:
    report: dict = {"task": task, "cohorts": cohorts, "folds": []}
    all_test_patients: list[str] = []
    label_by_patient: dict[str, int] = {}
    tss_by_patient: dict[str, str] = {}
    label_conflicts = []
    tss_conflicts = []
    for fold in range(5):
        frame = load_task(str(SPLIT_ROOT), cohorts, fold)
        train = set(frame[frame.split == "train"].patient_id)
        val = set(frame[frame.split == "val"].patient_id) if (frame.split == "val").any() else set()
        test = set(frame[frame.split == "test"].patient_id)
        tt = train & test
        tv = train & val
        vt = val & test
        fold_report = {
            "fold": fold,
            "n_train_patients": len(train),
            "n_val_patients": len(val),
            "n_test_patients": len(test),
            "train_test_patient_overlap": len(tt),
            "train_val_patient_overlap": len(tv),
            "val_test_patient_overlap": len(vt),
        }
        report["folds"].append(fold_report)
        all_test_patients.extend(sorted(test))
        for _, row in frame.drop_duplicates("patient_id").iterrows():
            pid = row.patient_id
            if pid in label_by_patient and label_by_patient[pid] != row.label:
                label_conflicts.append(pid)
            label_by_patient[pid] = row.label
            if pid in tss_by_patient and tss_by_patient[pid] != row.tss:
                tss_conflicts.append(pid)
            tss_by_patient[pid] = row.tss

    n_unique_test_appearances = len(all_test_patients)
    n_unique_test_patients = len(set(all_test_patients))
    from collections import Counter
    counts = Counter(all_test_patients)
    repeated = {p: c for p, c in counts.items() if c != 1}

    base_fold0 = load_task(str(SPLIT_ROOT), cohorts, 0)
    n_registry_patients = base_fold0.patient_id.nunique()

    report["n_registry_patients_fold0"] = int(n_registry_patients)
    report["n_unique_test_patient_appearances_across_5_folds"] = n_unique_test_appearances
    report["n_unique_test_patients_across_5_folds"] = n_unique_test_patients
    report["test_partition_is_exact_one_appearance_per_patient"] = (
        n_unique_test_appearances == n_registry_patients
        and n_unique_test_patients == n_registry_patients
        and len(repeated) == 0
    )
    report["test_patients_appearing_not_exactly_once"] = repeated
    report["label_conflicts_across_folds"] = label_conflicts
    report["tss_conflicts_across_folds"] = tss_conflicts
    return report


def check_oof_matches_registry(task: str, oof_path: Path, cohorts: list[str]) -> dict | None:
    if not oof_path.exists():
        return {"oof_path": str(oof_path), "exists": False}
    oof = pd.read_csv(oof_path)
    base = load_task(str(SPLIT_ROOT), cohorts, 0)
    registry_patients = set(base.patient_id)
    oof_patients = set(oof.patient_id)
    label_by_patient = base.drop_duplicates("patient_id").set_index("patient_id").label.to_dict()
    tss_by_patient = base.drop_duplicates("patient_id").set_index("patient_id").tss.to_dict()
    label_mismatch = [
        p for p in oof.patient_id
        if p in label_by_patient and label_by_patient[p] != oof.set_index("patient_id").loc[p, "label"]
    ] if False else []
    # vectorized mismatch check
    merged = oof.merge(
        base.drop_duplicates("patient_id")[["patient_id", "label", "tss"]],
        on="patient_id", how="left", suffixes=("_oof", "_registry"),
    )
    n_label_mismatch = int((merged.label_oof != merged.label_registry).sum())
    n_tss_mismatch = int((merged.tss_oof != merged.tss_registry).sum())
    return {
        "oof_path": str(oof_path.relative_to(ROOT)),
        "exists": True,
        "n_oof_patients": int(oof.patient_id.nunique()),
        "n_oof_rows": int(len(oof)),
        "oof_patient_id_unique": bool(oof.patient_id.is_unique),
        "n_registry_patients": len(registry_patients),
        "oof_patients_not_in_registry": len(oof_patients - registry_patients),
        "registry_patients_missing_from_oof": len(registry_patients - oof_patients),
        "n_label_mismatch_oof_vs_registry": n_label_mismatch,
        "n_tss_mismatch_oof_vs_registry": n_tss_mismatch,
    }


def main() -> None:
    out = {"generated_at_utc": "2026-09-05T09:48:15Z", "tasks": {}}
    for task, cohorts in TASKS.items():
        out["tasks"][task] = check_task(task, cohorts)

    out["oof_vs_registry"] = {
        "hier_lung": check_oof_matches_registry(
            "lung", SC / "results" / "hier_patient_oof.csv", TASKS["lung"]
        ),
        "ier_lung": check_oof_matches_registry(
            "lung", SC / "results" / "ier_patient_oof.csv", TASKS["lung"]
        ),
    }
    dest = SC / "results" / "revision_v3" / "data_integrity.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
