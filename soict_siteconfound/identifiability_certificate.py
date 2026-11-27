"""Estimand-aware certificate for site--label support and evaluability."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .audit_metadata import TASKS, load_task
    from .bounds_engine import unsupported_mass, validate_target
except ImportError:  # pragma: no cover
    from audit_metadata import TASKS, load_task
    from bounds_engine import unsupported_mass, validate_target


def entropy(counts) -> float:
    values = np.asarray(counts, dtype=float)
    values = values[values > 0]
    probability = values / values.sum()
    return float(-(probability * np.log2(probability)).sum())


def support_certificate(frame: pd.DataFrame) -> dict:
    table = pd.crosstab(frame.tss, frame.label)
    labels = list(table.columns)
    observed = table.gt(0)
    label_entropy = entropy(table.sum(axis=0))
    conditional = sum(
        row.sum() / table.to_numpy().sum() * entropy(row)
        for row in table.to_numpy()
    )
    pair_overlap = {
        f"{left}|{right}": int((observed[left] & observed[right]).sum())
        for i, left in enumerate(labels) for right in labels[i + 1:]
    }
    total = table.to_numpy().sum()
    shortcut_accuracy = float(table.max(axis=1).sum() / total)
    patient_cells = pd.crosstab(
        frame[["patient_id", "tss", "label"]].drop_duplicates().tss,
        frame[["patient_id", "tss", "label"]].drop_duplicates().label,
    ).reindex(index=table.index, columns=table.columns, fill_value=0)
    effective_support = {}
    for minimum in (1, 2, 5, 10):
        adequate = patient_cells >= minimum
        effective_support[str(minimum)] = {
            "positivity_coverage": float(adequate.to_numpy().mean()),
            "sites_with_all_labels": int(adequate.all(axis=1).sum()),
            "full_target_support_complete": bool(adequate.all(axis=1).all()),
        }
    return {
        "support_scope": "EMPIRICAL_FIXED_COLLECTION",
        "population_structural_zero_inference": "NOT_ASSESSED",
        "occupancy_threshold_one_name": "EMPIRICAL_OCCUPANCY",
        "n_observations": int(len(frame)),
        "n_slides": int(frame.slide_id.nunique()) if "slide_id" in frame else int(len(frame)),
        "n_patients": int(frame.patient_id.nunique()),
        "n_sites": int(len(table)),
        "n_labels": int(len(labels)),
        "observed_site_label_cells": int(observed.to_numpy().sum()),
        "possible_site_label_cells": int(observed.size),
        "positivity_coverage": float(observed.to_numpy().mean()),
        "sites_with_all_labels": int(observed.all(axis=1).sum()),
        "fraction_sites_with_all_labels": float(observed.all(axis=1).mean()),
        "label_entropy_bits": label_entropy,
        "conditional_label_entropy_given_site_bits": conditional,
        "normalized_site_label_information": (
            float(1 - conditional / label_entropy) if label_entropy > 0 else None
        ),
        "site_only_bayes_accuracy": shortcut_accuracy,
        "class_pair_shared_site_counts": pair_overlap,
        "sites_with_identifiable_within_site_contrast": int(
            observed.all(axis=1).sum()
        ),
        "any_within_site_contrast_identifiable": bool(observed.all(axis=1).any()),
        "full_site_label_target_support_complete": bool(
            observed.all(axis=1).all()
        ),
        "effective_support_by_min_patients_per_cell": effective_support,
    }


def fold_evaluability(frame: pd.DataFrame, fold: int) -> dict:
    train = frame[frame.split == "train"]
    test = frame[frame.split == "test"]
    n_labels = frame.label.nunique()
    train_support = pd.crosstab(train.tss, train.label)
    full_support_sites = set(
        train_support.index[train_support.gt(0).sum(axis=1) == n_labels]
    )
    seen_sites = set(train.tss)
    patient_overlap = set(train.patient_id) & set(test.patient_id)
    return {
        "fold": fold,
        "patient_overlap_train_test": int(len(patient_overlap)),
        "test_seen_site_fraction": float(test.tss.isin(seen_sites).mean()),
        "test_unseen_site_fraction": float((~test.tss.isin(seen_sites)).mean()),
        "counterfactual_site_invariance_evaluable_fraction": float(
            test.tss.isin(full_support_sites).mean()
        ),
        "n_training_sites_with_all_labels": int(len(full_support_sites)),
    }


def certify(
    frame: pd.DataFrame,
    task: str,
    target: dict | None = None,
    split_col: str | None = None,
    fold_col: str | None = None,
    patient_assessed: bool = True,
) -> dict:
    """`target`: optional declared Q as a {(domain,label): weight} mapping (bounds_engine.Cell
    keys). When given, positivity/support status is determined against THIS target via
    `bounds_engine.unsupported_mass` -- the SAME primitive `cabv_cli.py` and `build_tables.py`
    use -- instead of this function's own hardcoded 'every observed site has every observed
    label' default check. Fixes a gap where the CLI accepted `--target` but this function, the
    actual source of `metadata_certificate`, silently ignored it and always used its own internal
    default target regardless of what was declared. When `target` is None, behavior is
    unchanged from before (the implicit DEFAULT_DIAGNOSTIC_TARGET: uniform over observed sites x
    observed labels).

    When a split column is present (either via `split_col` or standard column 'split' with both
    train and test partitions), the certificate additionally audits split partition overlap:
      - PATIENT-OVERLAP: test partition contains patients seen in train partition (identity leakage)
      - TRAIN-TEST-SITE-OVERLAP: test partition contains site/domain codes seen in train partition
    When multiple folds are present (via `fold_col` or standard column 'fold'), the audit is
    evaluated WITHIN each fold to avoid false-positive leakage warnings caused by cross-validation
    role-swapping across distinct folds.
    """
    support = support_certificate(frame)
    reasons = []

    # Split audit
    split_column_name = split_col if split_col and split_col in frame.columns else ("split" if "split" in frame.columns else None)
    fold_column_name = fold_col if fold_col and fold_col in frame.columns else ("fold" if "fold" in frame.columns else None)

    if split_column_name is not None:
        split_series = frame[split_column_name].astype(str).str.lower()
        site_col = "tss" if "tss" in frame.columns else ("domain" if "domain" in frame.columns else None)

        if fold_column_name is not None:
            # Within-fold audit: iterate over each fold separately
            per_fold = {}
            any_p_overlap = False
            any_s_overlap = False
            total_within_fold_p_overlap = 0
            folds_with_p_overlap = 0

            unique_folds = sorted(frame[fold_column_name].unique())
            for f in unique_folds:
                f_df = frame[frame[fold_column_name] == f]
                f_split = f_df[split_column_name].astype(str).str.lower()
                f_train = f_df[f_split == "train"]
                f_test = f_df[f_split == "test"]

                if len(f_train) > 0 and len(f_test) > 0:
                    if patient_assessed and "patient_id" in f_df.columns:
                        p_ov = set(f_train.patient_id.astype(str)) & set(f_test.patient_id.astype(str))
                        p_ov_count = len(p_ov)
                        if p_ov_count > 0:
                            any_p_overlap = True
                            folds_with_p_overlap += 1
                            total_within_fold_p_overlap += p_ov_count
                    else:
                        p_ov_count = "NOT_ASSESSED"

                    if site_col:
                        s_ov = set(f_train[site_col].astype(str)) & set(f_test[site_col].astype(str))
                        s_ov_count = len(s_ov)
                        if s_ov_count > 0:
                            any_s_overlap = True
                        s_ov_list = sorted(s_ov)
                    else:
                        s_ov_count = 0
                        s_ov_list = []

                    per_fold[str(f)] = {
                        "status": "ASSESSED",
                        "train_test_patient_overlap": p_ov_count,
                        "train_test_site_overlap_count": s_ov_count,
                        "train_test_site_overlap_sites": s_ov_list,
                    }
                else:
                    per_fold[str(f)] = {
                        "status": "NOT_ASSESSED",
                        "reason": f"fold {f} does not contain both train and test partitions",
                    }

            if any_p_overlap:
                reasons.append("PATIENT-OVERLAP")
            if any_s_overlap:
                reasons.append("TRAIN-TEST-SITE-OVERLAP")

            split_audit = {
                "status": "ASSESSED",
                "split_column": split_column_name,
                "fold_column": fold_column_name,
                "num_folds": len(unique_folds),
                "folds_with_patient_overlap": folds_with_p_overlap,
                "total_within_fold_patient_overlap": total_within_fold_p_overlap,
                "train_test_patient_overlap": total_within_fold_p_overlap,
                "per_fold": per_fold,
            }
        else:
            # Single-split global audit
            has_train = (split_series == "train").any()
            has_test = (split_series == "test").any()
            if has_train and has_test:
                train_part = frame[split_series == "train"]
                test_part = frame[split_series == "test"]
                if patient_assessed and "patient_id" in frame.columns:
                    p_overlap = set(train_part.patient_id.astype(str)) & set(test_part.patient_id.astype(str))
                    if p_overlap:
                        reasons.append("PATIENT-OVERLAP")
                    p_overlap_count: int | str = len(p_overlap)
                else:
                    p_overlap_count = "NOT_ASSESSED"

                if site_col:
                    s_overlap = set(train_part[site_col].astype(str)) & set(test_part[site_col].astype(str))
                    if s_overlap:
                        reasons.append("TRAIN-TEST-SITE-OVERLAP")
                    s_overlap_count = len(s_overlap)
                    s_overlap_list = sorted(s_overlap)
                else:
                    s_overlap_count = 0
                    s_overlap_list = []

                split_audit = {
                    "status": "ASSESSED",
                    "split_column": split_column_name,
                    "fold_column": None,
                    "train_test_patient_overlap": p_overlap_count,
                    "train_test_site_overlap_count": s_overlap_count,
                    "train_test_site_overlap_sites": s_overlap_list,
                }
            else:
                split_audit = {
                    "status": "NOT_ASSESSED",
                    "reason": f"split column '{split_column_name}' does not contain both train and test partitions",
                }
    else:
        split_audit = {
            "status": "NOT_ASSESSED",
            "reason": "no split column in registry",
        }

    if not support["any_within_site_contrast_identifiable"]:
        reasons.append("LOCAL-CONTRAST-UNSUPPORTED")
    if support["normalized_site_label_information"] == 1.0:
        reasons.append("LABEL-IS-DETERMINISTIC-GIVEN-SITE")

    if target is not None:
        validate_target(target)
        observed_cells = {
            (str(s), int(y))
            for s, y in frame[["tss", "label"]].drop_duplicates().to_numpy()
        }
        declared_unsupported_mass = unsupported_mass(target, observed_cells)
        target_positivity_violation = declared_unsupported_mass > 0.0
        estimand_target_support = f"USER_DECLARED ({len(target)} cells)"
    else:
        declared_unsupported_mass = None
        target_positivity_violation = not support["full_site_label_target_support_complete"]
        estimand_target_support = "DEFAULT_DIAGNOSTIC_TARGET (all observed sites x all observed labels)"

    if target_positivity_violation:
        reasons.append("EMPIRICAL-TARGET-SUPPORT-VIOLATION")

    if target_positivity_violation:
        status = "EMPIRICAL-TARGET-SUPPORT-VIOLATION"
    elif "LOCAL-CONTRAST-UNSUPPORTED" in reasons:
        status = "LOCAL-CONTRAST-UNSUPPORTED"
    else:
        status = "EMPIRICAL-SUPPORT-COMPLETE"

    return {
        "schema_version": "cabv-2.0",
        "task": task,
        "status": status,
        "estimand": {
            "name": "full-site-label-standardized-model-risk",
            "target_support": estimand_target_support,
            "declared_target_applied": target is not None,
            "declared_target_unsupported_mass": declared_unsupported_mass,
            "causal_interpretation": "NOT-ASSESSED",
        },
        "split_audit": split_audit,
        "support": support,
        "findings": reasons + ["CAUSAL-IDENTIFIABILITY-NOT-ASSESSED"],
        "required_reporting": [
            "SITE_LABEL_SUPPORT_MATRIX",
            "METADATA_ONLY_BASELINE",
            "SEEN_UNSEEN_SITE_PERFORMANCE",
            "PATIENT_LEVEL_UNCERTAINTY",
        ],
        "required_for_clinical_generalization_claim": [
            "EXTERNAL_COHORT_WITH_LABEL_SUPPORT",
            "PREDECLARED_EXTERNAL_ESTIMAND",
        ] if status == "EMPIRICAL-TARGET-SUPPORT-VIOLATION" else [],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-root", default="Meta_Ours/w8yi_suite/common/splits")
    ap.add_argument("--out", default="soict_siteconfound/results/identifiability_certificates.json")
    args = ap.parse_args()
    report = {}
    for task, cohorts in TASKS.items():
        base = load_task(args.split_root, cohorts, 0)
        certificate = certify(base, task)
        certificate["fold_evaluability"] = [
            fold_evaluability(load_task(args.split_root, cohorts, fold), fold)
            for fold in range(5)
        ]
        report[task] = certificate
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "w") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
