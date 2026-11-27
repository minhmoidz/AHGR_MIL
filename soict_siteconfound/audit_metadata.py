"""Audit TSS/label support and metadata-only shortcut performance."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


TASKS = {
    "lung": ["TCGA-LUAD", "TCGA-LUSC"],
    "kidney": ["TCGA-KICH", "TCGA-KIRC", "TCGA-KIRP"],
}


def load_task(split_root, cohorts, fold):
    rows = []
    for label, cohort in enumerate(cohorts):
        path = os.path.join(split_root, cohort, f"fold_{fold}.csv")
        frame = pd.read_csv(path)
        required = {"slide_id", "patient_id", "split"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        frame = frame[["slide_id", "patient_id", "split"]].copy()
        frame["label"] = label
        frame["cohort"] = cohort
        frame["tss"] = frame.patient_id.astype(str).str.split("-").str[1]
        if frame.tss.isna().any():
            raise ValueError(f"{path}: unparseable TCGA patient barcode")
        rows.append(frame)
    out = pd.concat(rows, ignore_index=True)
    if out.slide_id.duplicated().any():
        raise ValueError("duplicate slide_id across task cohorts")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-root", default=(
        "Meta_Ours/w8yi_suite/common/splits"
    ))
    ap.add_argument("--out-dir", default="soict_siteconfound/results")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    summary = {}
    fold_rows = []
    for task, cohorts in TASKS.items():
        base = load_task(args.split_root, cohorts, 0)
        support = pd.crosstab(base.tss, base.label)
        totals = support.sum(axis=1)
        purity = support.max(axis=1) / totals
        support.assign(n=totals, purity=purity).to_csv(
            os.path.join(args.out_dir, f"{task}_tss_support.csv")
        )

        for fold in range(5):
            frame = load_task(args.split_root, cohorts, fold)
            train = frame[frame.split == "train"]
            test = frame[frame.split == "test"]
            mapping = train.groupby("tss").label.agg(
                lambda x: int(x.value_counts().index[0])
            )
            default = int(train.label.value_counts().index[0])
            pred = test.tss.map(mapping).fillna(default).astype(int)
            seen = test.tss.isin(mapping.index)
            fold_rows.append({
                "task": task, "fold": fold, "n_test": int(len(test)),
                "accuracy": float(accuracy_score(test.label, pred)),
                "balanced_accuracy": float(balanced_accuracy_score(test.label, pred)),
                "macro_f1": float(f1_score(test.label, pred, average="macro")),
                "seen_tss_fraction": float(seen.mean()),
                "n_test_tss": int(test.tss.nunique()),
                "n_unseen_test_tss": int(test.loc[~seen, "tss"].nunique()),
            })

        summary[task] = {
            "classes": cohorts,
            "n_slides": int(len(base)),
            "n_patients": int(base.patient_id.nunique()),
            "n_tss": int(len(support)),
            "pure_tss": int((purity == 1.0).sum()),
            "weighted_tss_label_purity": float(np.average(purity, weights=totals)),
            "cross_class_tss": int((support.gt(0).sum(axis=1) > 1).sum()),
            "any_within_site_contrast_supported": bool(
                (support.gt(0).sum(axis=1) > 1).any()
            ),
        }

    folds = pd.DataFrame(fold_rows)
    folds.to_csv(os.path.join(args.out_dir, "tss_only_fivefold.csv"), index=False)
    for task, group in folds.groupby("task"):
        summary[task]["tss_only_mean_accuracy"] = float(group.accuracy.mean())
        summary[task]["tss_only_mean_balanced_accuracy"] = float(
            group.balanced_accuracy.mean()
        )
        summary[task]["tss_only_mean_macro_f1"] = float(group.macro_f1.mean())
    with open(os.path.join(args.out_dir, "metadata_audit.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
