"""Pilot Study: Evaluating Support-Aware Model Comparisons and Rankings.

Evaluates naive vs. support-aware decision rules on:
1. TCGA-Lung (MIL-A, MIL-B, Mean-Logistic, TSS-Only lookup on 946 patients, OOF)
2. PathoROB-Camelyon (ResNet-50 vs Phikon on the 5,459-patch reference split)

Protocol declarations (fixed before the run; see FIX_TRACKER.md):
  * Superiority margin delta = 0.01 for every decision rule compared here. It is a
    practical superiority threshold, not an equivalence margin.
  * TCGA-Lung target Q: label-uniform over 68 TSS x 2 labels = 136 cells.
  * Camelyon target Q: label-uniform over 5 centres x 2 labels = 10 cells.
  * Every predictor entering the dominance graph is scored out-of-fold. The
    registry-wide TSS lookup is reported ONLY as a separately-named oracle
    diagnostic, because it is fit on the same patients it is scored on.
  * TCGA-Lung comparative estimand (declared before the run, matching the
    single-model fixed-collection envelope reported in the same section):

        Delta = sum_k pi_k Delta_{Q,k}(A_k, B_k),    pi_k = n_k / N,

    i.e. a patient-count-weighted mixture of the five fold-specific contrasts.
    A_k and B_k are the predictors trained without fold k; Q_k = Q is the same
    136-cell universe in every fold; support O_k is the set of cells carrying
    fold-k TEST records only. Pooling the five test folds into one support and
    taking a single envelope answers a different question and gives a smaller
    missing mass (0.500 rather than 0.628); the two must not be mixed in one
    table. Camelyon has no fold structure (one frozen reference split), so it
    uses the single-collection estimand.
"""
from __future__ import annotations

import json
import itertools
import sys
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd

from soict_siteconfound.pairwise_bounds_engine import (
    compute_paired_differences,
    compute_pairwise_bounds,
    decide_pairwise,
    naive_pooled_difference,
    naive_standardized_difference,
    build_dominance_graph,
)

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent

# Pre-declared decision margin, applied identically to every rule under comparison.
MARGIN = 0.01

# Canonical Camelyon artifacts. Both describe the SAME frozen reference split
# (5,459 patches / 28 slides). results/revision_v4/external_predictions.parquet is a
# superseded 25-slide / 5,528-row run and must not be paired against the v5 encoder.
CAMELYON_RESNET = "results/revision_v4_round4/external_predictions.parquet"
CAMELYON_PHIKON = "results/revision_v5/w2_phikon/final_verified/external_predictions.parquet"

# Camelyon evaluation units are identified by (slide_id, patch_id); patch_id alone
# repeats across slides (5,236 unique of 5,459 rows).
CAMELYON_KEY = ["slide_id", "patch_id"]

LUNG_SPLITS = "Meta_Ours/w8yi_suite/common/splits"


def build_oof_tss_lookup(splits_root: str, task_key: str = "lung") -> pd.DataFrame:
    """Fold-wise TSS -> majority-label lookup, fit on TRAINING patients only.

    This is the site-metadata baseline that belongs in an out-of-fold comparison: for
    each fold the mapping is estimated on that fold's training patients, unseen TSS
    codes fall back to the training-majority label, and test labels are never read.
    It reproduces the 0.883 figure in tables/tab_consequence.tex by construction,
    because both call the same split loader.
    """
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from audit_metadata import TASKS, load_task  # noqa: E402

    frames: List[pd.DataFrame] = []
    for fold in range(5):
        frame = load_task(splits_root, TASKS[task_key], fold)
        patients = frame[["patient_id", "tss", "label", "split"]].drop_duplicates("patient_id")
        train = patients[patients.split == "train"]
        test = patients[patients.split == "test"]

        mapping = train.groupby("tss").label.agg(lambda x: int(x.value_counts().index[0]))
        default = int(train.label.value_counts().index[0])
        pred = test.tss.map(mapping).fillna(default).astype(int)

        frames.append(pd.DataFrame({
            "patient_id": test.patient_id.to_numpy(),
            "tss": test.tss.to_numpy(),
            "label": test.label.to_numpy(),
            "prediction": pred.to_numpy(),
            "fold": fold,
            "tss_seen_in_train": test.tss.isin(mapping.index).to_numpy(),
        }))

    oof = pd.concat(frames, ignore_index=True)
    if oof.patient_id.duplicated().any():
        raise ValueError("OOF TSS lookup produced duplicate patients across folds")
    return oof


def run_tcga_lung_pilot() -> Dict[str, Any]:
    """Evaluates pairwise model comparisons on TCGA-Lung across 4 paired OOF models."""
    results_dir = ROOT / "results"

    hier = pd.read_csv(results_dir / "hier_patient_oof.csv")
    ier = pd.read_csv(results_dir / "ier_patient_oof.csv")
    log = pd.read_csv(results_dir / "revision_v3/models/mean_logistic/patient_oof.csv")

    for df in (hier, ier, log):
        df["cell"] = df["tss"].astype(str) + "_" + df["label"].astype(str)

    # Out-of-fold site-metadata baseline (train-fold-only; no test labels).
    tss_oof = build_oof_tss_lookup(str(REPO_ROOT / LUNG_SPLITS))
    tss_oof["cell"] = tss_oof["tss"].astype(str) + "_" + tss_oof["label"].astype(str)
    tss_oof_accuracy = float((tss_oof.prediction == tss_oof.label).mean())

    # Registry-wide lookup: fit on ALL patients including those it is scored on. Reported
    # only as an oracle diagnostic; it is NOT a member of the dominance graph.
    registry_majority = hier.groupby("tss")["label"].agg(lambda x: int(x.mode().iloc[0])).to_dict()
    oracle_pred = hier["tss"].map(registry_majority)
    oracle_accuracy = float((oracle_pred == hier["label"]).mean())
    n_label_pure = int((hier.groupby("tss")["label"].nunique() == 1).sum())
    n_tss = int(hier["tss"].nunique())

    models = {
        "MIL-A (HIER)": hier,
        "MIL-B (IER)": ier,
        "Mean-Logistic": log,
        "TSS-Only (OOF)": tss_oof,
    }

    unique_tss = sorted(list(hier["tss"].unique()))
    all_cells = [f"{t}_{l}" for t in unique_tss for l in (0, 1)]
    target_q = {c: 1.0 / len(all_cells) for c in all_cells}

    # Fold-aggregated estimand: fold_col="fold" makes the engine build the envelope
    # fold by fold and combine with pi_k = n_k / N. The engine also fails closed if any
    # patient is assigned to different folds by two artifacts.
    graph = build_dominance_graph(
        models, target_q, margin=MARGIN,
        id_col="patient_id", label_col="label", pred_col="prediction", cell_col="cell",
        fold_col="fold", weight_scheme="patient_count",
    )

    # Reference computation under the superseded pooled estimand, retained so the
    # difference between the two is auditable rather than asserted.
    graph_pooled = build_dominance_graph(
        models, target_q, margin=MARGIN,
        id_col="patient_id", label_col="label", pred_col="prediction", cell_col="cell",
        fold_col=None,
    )

    first = graph["comparisons"][list(graph["comparisons"].keys())[0]]
    first_pooled = graph_pooled["comparisons"][list(graph_pooled["comparisons"].keys())[0]]

    # Per-fold pairwise audit: one row per (pair, fold), so the aggregate can be
    # recomputed by hand from the artifact.
    fold_rows: List[Dict[str, Any]] = []
    for (mA, mB), comp in graph["comparisons"].items():
        for rec in comp["bounds"]["per_fold"]:
            fold_rows.append({"model_A": mA, "model_B": mB, **rec})
    fold_audit = pd.DataFrame(fold_rows)
    audit_dir = ROOT / "results/revision_v6"
    audit_dir.mkdir(parents=True, exist_ok=True)
    fold_audit.to_csv(audit_dir / "pairwise_fold_audit.csv", index=False)

    summary = {
        "n_models": len(models),
        "n_patients": len(hier),
        "n_target_cells": len(all_cells),
        "margin": MARGIN,
        "estimand": graph["estimand"],
        "estimand_formula": "sum_k pi_k Delta_{Q,k}(A_k, B_k)",
        "fold_weight_scheme": graph["weight_scheme"],
        "fold_weights": {str(k): v for k, v in
                         first["bounds"]["fold_weights"].items()},
        "pairwise_fold_audit": "results/revision_v6/pairwise_fold_audit.csv",
        "missing_mass": first["bounds"]["missing_mass"],
        "pooled_estimand_reference": {
            "note": ("Superseded single-collection estimand: all five test folds pooled "
                     "into one support. Reported for auditability only; the headline "
                     "numbers use the fold-aggregated estimand above."),
            "missing_mass": first_pooled["bounds"]["missing_mass"],
            "resolution_rate": graph_pooled["resolution_rate"],
            "candidate_set": graph_pooled["candidate_set"],
            "pairwise": {
                f"{a} vs {b}": {
                    "bounds": [c["bounds"]["lower_bound"], c["bounds"]["upper_bound"]],
                    "width": c["bounds"]["width"],
                    "observed_diff": c["bounds"]["observed_diff"],
                    "support_aware_verdict": c["verdict"],
                }
                for (a, b), c in graph_pooled["comparisons"].items()
            },
        },
        "resolution_rate": graph["resolution_rate"],
        "candidate_set": graph["candidate_set"],
        "edges": [f"{e[0]} -> {e[1]}" for e in graph["edges"]],
        "tss_only_oof_accuracy": tss_oof_accuracy,
        "tss_lookup_oracle_diagnostic": {
            "accuracy": oracle_accuracy,
            "n_tss": n_tss,
            "n_label_pure_tss": n_label_pure,
            "note": (
                "Registry-wide TSS->majority-label lookup, fit on all 946 patients "
                "including those it scores. Every TSS code is label-pure, so this "
                "attains 1.000 by construction. It is an oracle diagnostic that "
                "quantifies how much label information the site code alone carries; "
                "it is NOT an out-of-fold baseline and is excluded from the "
                "dominance graph."
            ),
        },
        "pairwise_details": {},
    }

    for (mA, mB), comp in graph["comparisons"].items():
        summary["pairwise_details"][f"{mA} vs {mB}"] = {
            "bounds": [comp["bounds"]["lower_bound"], comp["bounds"]["upper_bound"]],
            "width": comp["bounds"]["width"],
            "missing_mass": comp["bounds"]["missing_mass"],
            "observed_diff": comp["bounds"]["observed_diff"],
            "per_fold": comp["bounds"]["per_fold"],
            "support_aware_verdict": comp["verdict"],
            "naive_pooled_diff": comp["naive_pooled"],
            "naive_standardized_diff": comp["naive_standardized"],
            "n_paired": comp["bounds"]["n_observed_units"],
        }

    return summary


def run_pathorob_camelyon_pilot() -> Dict[str, Any]:
    """Evaluates ResNet-50 vs Phikon on the frozen PathoROB-Camelyon reference split."""
    df_resnet = pd.read_parquet(ROOT / CAMELYON_RESNET)
    df_phikon = pd.read_parquet(ROOT / CAMELYON_PHIKON)

    for df in (df_resnet, df_phikon):
        df["cell"] = df["center"].astype(str) + "_" + df["label"].astype(str)

    # Pair on (slide_id, patch_id). The engine fails closed on duplicate keys and on any
    # label/centre disagreement between the two artifacts.
    paired = compute_paired_differences(
        df_phikon, df_resnet,
        id_col=CAMELYON_KEY, label_col="label",
        pred_col="pred", cell_col="cell",
        require_full_match=True,
    )

    cells = sorted(list(paired["cell"].unique()))
    n_cells = len(cells)
    target_q = {c: 1.0 / n_cells for c in cells}

    # Reference-truth on the full reference split (omega = 0 -> the envelope is a point).
    oracle_bounds = compute_pairwise_bounds(paired, target_q, cell_col="cell")
    oracle_truth = oracle_bounds["observed_diff"]
    if oracle_bounds["missing_mass"] != 0.0:
        raise ValueError("Full reference split should have zero missing mass")
    oracle_winner = "Phikon" if oracle_truth > 0 else "ResNet"

    mask_sizes = [1, 2, 3, 5]
    records = []

    for k in mask_sizes:
        for mask_dropped in itertools.combinations(cells, k):
            kept_cells = set(cells) - set(mask_dropped)
            df_masked = paired[paired["cell"].isin(kept_cells)].copy()

            bounds = compute_pairwise_bounds(df_masked, target_q, cell_col="cell")
            decision_sa = decide_pairwise(bounds, margin=MARGIN)

            naive_pool = naive_pooled_difference(df_masked)
            decision_pooled = ("A_BEATS_B" if naive_pool > MARGIN
                               else ("B_BEATS_A" if naive_pool < -MARGIN else "UNRESOLVED"))

            naive_std = naive_standardized_difference(df_masked, target_q, cell_col="cell")
            decision_std = ("A_BEATS_B" if naive_std > MARGIN
                            else ("B_BEATS_A" if naive_std < -MARGIN else "UNRESOLVED"))

            # A = Phikon, B = ResNet. A false superiority declaration asserts an ordering
            # that contradicts the reference-truth sign; abstention is never a false
            # declaration (it is scored separately by the resolution rate).
            def fsd(dec: str) -> bool:
                return ((dec == "A_BEATS_B" and oracle_truth <= 0)
                        or (dec == "B_BEATS_A" and oracle_truth >= 0))

            records.append({
                "mask_size": k,
                "dropped_cells": "|".join(mask_dropped),
                "missing_mass": bounds["missing_mass"],
                "width": bounds["width"],
                "oracle_truth": oracle_truth,
                "sa_lower": bounds["lower_bound"],
                "sa_upper": bounds["upper_bound"],
                "decision_sa": decision_sa,
                "decision_pooled": decision_pooled,
                "decision_std": decision_std,
                "fsd_sa": fsd(decision_sa),
                "fsd_pooled": fsd(decision_pooled),
                "fsd_std": fsd(decision_std),
                "covered": bounds["lower_bound"] <= oracle_truth <= bounds["upper_bound"],
                "resolved_sa": decision_sa != "UNRESOLVED",
                "resolved_pooled": decision_pooled != "UNRESOLVED",
                "resolved_std": decision_std != "UNRESOLVED",
            })

    df_rec = pd.DataFrame(records)
    df_rec.to_csv(ROOT / "results/pilot_camelyon_mask_audit.csv", index=False)

    agg = {}
    for k in mask_sizes:
        sub = df_rec[df_rec["mask_size"] == k]
        agg[f"mask_size_{k}"] = {
            "n_masks": len(sub),
            "missing_mass": float(sub["missing_mass"].iloc[0]),
            "mean_width": float(sub["width"].mean()),
            "sa_resolution_rate": float(sub["resolved_sa"].mean()),
            "pooled_resolution_rate": float(sub["resolved_pooled"].mean()),
            "std_resolution_rate": float(sub["resolved_std"].mean()),
            "sa_false_superiority_rate": float(sub["fsd_sa"].mean()),
            "pooled_false_superiority_rate": float(sub["fsd_pooled"].mean()),
            "std_false_superiority_rate": float(sub["fsd_std"].mean()),
            "sa_coverage": float(sub["covered"].mean()),
        }

    return {
        "dataset": "PathoROB-Camelyon",
        "resnet_artifact": CAMELYON_RESNET,
        "phikon_artifact": CAMELYON_PHIKON,
        "join_key": CAMELYON_KEY,
        "n_patches_paired": int(len(paired)),
        "n_slides": int(paired["slide_id"].nunique()),
        "n_unmatched_resnet": int(paired.attrs["n_unmatched_B"]),
        "n_unmatched_phikon": int(paired.attrs["n_unmatched_A"]),
        "margin": MARGIN,
        "reference_truth_phikon_minus_resnet": float(oracle_truth),
        "reference_winner": oracle_winner,
        "total_masks_evaluated": int(len(df_rec)),
        "mask_size_summaries": agg,
    }


def main():
    print("Running TCGA-Lung pilot...")
    tcga_summary = run_tcga_lung_pilot()

    print("Running PathoROB-Camelyon pilot (427 masks)...")
    camelyon_summary = run_pathorob_camelyon_pilot()

    full_pilot = {
        "protocol": {
            "margin": MARGIN,
            "camelyon_join_key": CAMELYON_KEY,
            "camelyon_resnet_artifact": CAMELYON_RESNET,
            "camelyon_phikon_artifact": CAMELYON_PHIKON,
        },
        "tcga_lung": tcga_summary,
        "pathorob_camelyon": camelyon_summary,
    }

    out_path = ROOT / "results/pilot_study_results.json"
    with open(out_path, "w") as f:
        json.dump(full_pilot, f, indent=2)

    print(f"Pilot study complete! Results written to {out_path}")
    print("\n--- Summary Highlights ---")
    print("TCGA-Lung resolution rate:", tcga_summary["resolution_rate"])
    print("TCGA-Lung candidate set:", tcga_summary["candidate_set"])
    print("TSS-Only OOF accuracy: %.4f" % tcga_summary["tss_only_oof_accuracy"])
    print("TSS oracle diagnostic: %.4f (%d/%d label-pure TSS)" % (
        tcga_summary["tss_lookup_oracle_diagnostic"]["accuracy"],
        tcga_summary["tss_lookup_oracle_diagnostic"]["n_label_pure_tss"],
        tcga_summary["tss_lookup_oracle_diagnostic"]["n_tss"]))
    print("Camelyon paired patches:", camelyon_summary["n_patches_paired"])
    print("Camelyon reference truth (Phikon - ResNet): %.6f"
          % camelyon_summary["reference_truth_phikon_minus_resnet"])
    for k, v in camelyon_summary["mask_size_summaries"].items():
        print(f"{k}: SA Coverage={v['sa_coverage']:.2f}, SA FalseSup={v['sa_false_superiority_rate']:.2f}, "
              f"SA ResRate={v['sa_resolution_rate']:.2f}, Pooled ResRate={v['pooled_resolution_rate']:.2f}")


if __name__ == "__main__":
    main()
