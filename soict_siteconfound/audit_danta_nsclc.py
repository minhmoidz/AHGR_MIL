"""Audit DANTA-MIL's released NSCLC folds against the local TCGA registry.

DANTA releases held-out patient IDs but not the analytical label manifest.  We
join only patients whose LUAD/LUSC membership is independently available in the
frozen local registry and explicitly report unmatched IDs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

try:
    from .audit_metadata import load_task
    from .identifiability_certificate import support_certificate
except ImportError:  # pragma: no cover
    from audit_metadata import load_task
    from identifiability_certificate import support_certificate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--local-split-root", default="Meta_Ours/w8yi_suite/common/splits")
    ap.add_argument("--out", default="soict_siteconfound/results/danta_nsclc_cabv.json")
    args = ap.parse_args()
    root = Path(args.repo_root)
    split_dir = root / "split/TCGA_NSCLC/subtyping_LUAD_vs_LUSC"
    fold_rows, hashes = [], {}
    for fold in range(5):
        path = split_dir / f"fold_{fold}.csv"
        frame = pd.read_csv(path, encoding="utf-8-sig")
        frame["fold"] = fold
        fold_rows.append(frame)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    assignments = pd.concat(fold_rows, ignore_index=True)
    if assignments.ID.duplicated().any():
        raise ValueError("DANTA patient occurs in more than one held-out fold")
    local = load_task(args.local_split_root, ["TCGA-LUAD", "TCGA-LUSC"], 0)
    patients = local[["patient_id", "label", "tss"]].drop_duplicates()
    if patients.patient_id.duplicated().any():
        raise ValueError("local patient has conflicting cohort membership")
    joined = assignments.merge(patients, left_on="ID", right_on="patient_id",
                               how="left", validate="one_to_one")
    matched = joined.dropna(subset=["label"]).copy()
    matched["label"] = matched.label.astype(int)
    matched["slide_id"] = matched.patient_id
    certificate = support_certificate(matched)
    fold_audit = []
    for fold in range(5):
        test = matched[matched.fold == fold]
        train = matched[matched.fold != fold]
        train_sites = set(train.tss)
        fold_audit.append({
            "fold": fold, "n_test_patients": int(len(test)),
            "patient_overlap": int(len(set(train.patient_id) & set(test.patient_id))),
            "test_seen_site_fraction": float(test.tss.isin(train_sites).mean()),
            "n_training_sites_with_all_labels": int(
                (pd.crosstab(train.tss, train.label).gt(0).sum(axis=1)
                 == train.label.nunique()).sum()
            ),
        })
    report = {
        "source": "https://github.com/Kinajus/DANTA-MIL",
        "commit": subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip(),
        "task": "TCGA_NSCLC/subtyping_LUAD_vs_LUSC",
        "fold_sha256": hashes,
        "n_released_patient_ids": int(len(assignments)),
        "n_matched_to_frozen_local_registry": int(len(matched)),
        "n_unmatched_without_released_label_manifest": int(joined.label.isna().sum()),
        "unmatched_ids": sorted(joined.loc[joined.label.isna(), "ID"].tolist()),
        "support": certificate,
        "fold_audit": fold_audit,
        "limitation": (
            "This validates an independently released split protocol on matched "
            "patients; it is not an independent biological cohort."
        ),
    }
    destination = Path(args.out); destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "w") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
