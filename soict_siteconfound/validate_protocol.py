"""Confound-Aware Benchmark Validator (CABV) for TCGA subtype tasks."""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

try:  # Support both ``python file.py`` and package imports in tests.
    from .audit_metadata import TASKS, load_task
except ImportError:  # pragma: no cover - exercised by the CLI entry point
    from audit_metadata import TASKS, load_task


def validate_fold(frame: pd.DataFrame, fold: int) -> dict:
    roles = {r: frame[frame.split == r] for r in ("train", "val", "test")}
    patient_sets = {r: set(g.patient_id) for r, g in roles.items()}
    patient_overlap = {
        "train_val": len(patient_sets["train"] & patient_sets["val"]),
        "train_test": len(patient_sets["train"] & patient_sets["test"]),
        "val_test": len(patient_sets["val"] & patient_sets["test"]),
    }
    support = pd.crosstab(frame.tss, frame.label)
    cross_class_sites = int((support.gt(0).sum(axis=1) > 1).sum())
    test_support = pd.crosstab(roles["test"].tss, roles["test"].label)
    degenerate_test_sites = int((test_support.gt(0).sum(axis=1) < 2).sum())
    train_sites, test_sites = set(roles["train"].tss), set(roles["test"].tss)
    overlap_sites = train_sites & test_sites

    verdicts = []
    if any(patient_overlap.values()):
        verdicts.append("PATIENT-LEAKAGE")
    if overlap_sites:
        verdicts.append("SITE-SHORTCUT-PRONE")
    if degenerate_test_sites:
        verdicts.append("WITHIN-SITE-AUC-UNDEFINED")
    if cross_class_sites == 0:
        verdicts.append("EMPIRICAL-TARGET-SUPPORT-VIOLATION")
        verdicts.append("CAUSAL-IDENTIFIABILITY-NOT-ASSESSED")
        verdicts.append("EXTERNAL-VALIDATION-REQUIRED")
    if not verdicts:
        verdicts.append("VALID")
    return {
        "fold": fold,
        "n": {r: int(len(g)) for r, g in roles.items()},
        "patient_overlap": patient_overlap,
        "n_tss": int(frame.tss.nunique()),
        "cross_class_tss": cross_class_sites,
        "test_tss": int(len(test_sites)),
        "train_test_tss_overlap": int(len(overlap_sites)),
        "test_slides_from_seen_tss_fraction": float(
            roles["test"].tss.isin(train_sites).mean()
        ),
        "degenerate_test_tss": degenerate_test_sites,
        "verdicts": verdicts,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-root", default="Meta_Ours/w8yi_suite/common/splits")
    ap.add_argument("--out", default="soict_siteconfound/results/protocol_validation.json")
    args = ap.parse_args()
    report = {}
    for task, cohorts in TASKS.items():
        report[task] = [
            validate_fold(load_task(args.split_root, cohorts, fold), fold)
            for fold in range(5)
        ]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
