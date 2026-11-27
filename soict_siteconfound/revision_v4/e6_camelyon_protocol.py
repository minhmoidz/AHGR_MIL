"""
E6: PathoROB-Camelyon External Masked-Evaluation Benchmark (Revision v4 Round 2).

Addresses F3 and F4:
1. Patient-disjoint split:
   - Derives patient identity from slide IDs: 'patient_NNN' for multi-node slides, slide_id for single-slide biopsies.
   - Partitions strictly by patient (91 patient units).
   - Zero patient leakage verified.
2. Estimand hierarchy:
   - PRIMARY: Slide-equal within-cell accuracy (mean over slides within cell, then target-weighted).
   - SENSITIVITY: Patch-weighted within-cell accuracy.
3. Site-only baseline:
   - Frozen from TRAIN split majority vote per center (never fit on evaluation labels).
   - Reports both pooled accuracy and target-standardized accuracy (0.5000 under uniform Q).
4. Drop-missing-and-renormalize:
   - Reports point estimate on original Q as NOT_IDENTIFIED (None).
   - Reports restricted target accuracy explicitly as restricted_target_acc.
5. Expanded mask families:
   - Missing mass grid: 0%, 10%, 20%, 30%, 40%, 50%.
   - Multiple random masks per missing mass level (5 seeds per level).
   - Mixed cell masking + group subsampling.
6. Outputs saved to results/revision_v4_round2/.
"""

import os
import io
import re
import sys
import json
import hashlib
import argparse
from pathlib import Path

repo_root = str(Path(__file__).resolve().parents[2])
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
import torch
import torchvision.transforms as transforms
import torchvision.models as models
from sklearn.linear_model import LogisticRegression

# Round-4 (H3) fix: these were module-level constants, so no caller could point a rerun at a
# fresh, non-round3 output directory without editing this file. Now CLI-controlled, defaulting
# to the round-3 path only for scripts/tests that still import these names directly.
PARQUET_PATH = "soict_siteconfound/cache/pathorob_camelyon/train-00000-of-00001.parquet"
OUTPUT_DIR = "soict_siteconfound/results/revision_v4_round3"
FEATURE_CACHE = "soict_siteconfound/cache/pathorob_camelyon/resnet50_features.npz"


def compute_file_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192 * 1024):
            h.update(chunk)
    return h.hexdigest()


def extract_patient_id(slide_id: str) -> str:
    """
    Camelyon17 multi-node slides have format patient_NNN_node_N.
    Camelyon16 whole-slide biopsies have format normal_NNN, tumor_NNN, test_NNN.
    """
    m = re.match(r"^(patient_\d+)_node_\d+", slide_id)
    return m.group(1) if m else slide_id


def create_patient_disjoint_splits(
    df_meta: pd.DataFrame,
    seed: int = 20260906,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    ref_frac: float = 0.20
) -> pd.DataFrame:
    """
    Creates patient-disjoint splits ensuring full support across 5 centers x 2 labels in Reference set.
    """
    df_meta = df_meta.copy()
    df_meta["patient_id"] = df_meta["slide_id"].apply(extract_patient_id)

    # Summarize at patient level: center, labels present
    pt_summary = df_meta.groupby(["patient_id", "medical_center", "label"]).size().unstack(fill_value=0)
    pt_summary.columns = [f"n_label_{c}" for c in pt_summary.columns]
    pt_summary = pt_summary.reset_index()

    rng = np.random.default_rng(seed)
    split_records = []

    for c in sorted(df_meta["medical_center"].unique()):
        c_pts = pt_summary[pt_summary["medical_center"] == c].copy()
        tumor_pts = c_pts[c_pts.get("n_label_1", 0) > 0]["patient_id"].tolist()
        normal_pts = c_pts[c_pts.get("n_label_1", 0) == 0]["patient_id"].tolist()
        rng.shuffle(tumor_pts)
        rng.shuffle(normal_pts)

        ref_p = []
        val_p = []
        train_p = []

        # Allocate at least 1 tumor and 1 normal patient to reference and val
        if tumor_pts: ref_p.append(tumor_pts.pop(0))
        if normal_pts: ref_p.append(normal_pts.pop(0))
        if tumor_pts: val_p.append(tumor_pts.pop(0))
        if normal_pts: val_p.append(normal_pts.pop(0))

        rem = tumor_pts + normal_pts
        rng.shuffle(rem)
        n_ref = int(round(len(rem) * 0.2))
        n_val = int(round(len(rem) * 0.2))

        ref_p.extend(rem[:n_ref])
        val_p.extend(rem[n_ref : n_ref + n_val])
        train_p.extend(rem[n_ref + n_val :])

        for p in train_p: split_records.append({"patient_id": p, "medical_center": c, "split": "train"})
        for p in val_p: split_records.append({"patient_id": p, "medical_center": c, "split": "val"})
        for p in ref_p: split_records.append({"patient_id": p, "medical_center": c, "split": "reference"})

    pt_splits = pd.DataFrame(split_records)

    # Join back to slides. Round-4 (H4) fix: n_patches per slide must be computed from actual
    # metadata row counts here, not left absent -- a downstream consumer previously checked
    # `"n_patches" in row` on a CSV that never had this column, silently defaulting every slide
    # to n_patches=0 (confirmed against the committed round-3 artifact: 97/97 slides at 0).
    slide_patient_map = df_meta[["slide_id", "patient_id", "medical_center"]].drop_duplicates()
    slide_patch_counts = df_meta.groupby("slide_id").size().rename("n_patches").reset_index()
    slide_patient_map = slide_patient_map.merge(slide_patch_counts, on="slide_id", how="left")
    assert slide_patient_map["n_patches"].notna().all(), "every slide must have a computed patch count"
    slide_splits = slide_patient_map.merge(pt_splits[["patient_id", "split"]], on="patient_id", how="left")
    assert int(slide_splits["n_patches"].sum()) == len(df_meta), (
        f"slide-level n_patches must sum to the total patch count: "
        f"{int(slide_splits['n_patches'].sum())} != {len(df_meta)}"
    )

    # Verify zero leakage
    ct = pd.crosstab(slide_splits["patient_id"], slide_splits["split"])
    leakage = (ct > 0).sum(axis=1) > 1
    assert leakage.sum() == 0, f"Patient leakage detected in {leakage.sum()} patients!"

    return slide_splits


def run_e6_round2_pipeline(
    output_dir: str = OUTPUT_DIR,
    parquet_path: str = PARQUET_PATH,
    feature_cache: str = FEATURE_CACHE,
    mixed_subsample_seed: int = 999,
):
    # Round-4 (H3): shadow the module-level defaults with this call's actual arguments so every
    # artifact this run writes goes to `output_dir`, not silently back to round-3's directory.
    OUTPUT_DIR = output_dir
    PARQUET_PATH = parquet_path
    FEATURE_CACHE = feature_cache
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Checksum & Metadata Manifest
    sha256_hash = compute_file_sha256(PARQUET_PATH)
    print(f"Dataset SHA256: {sha256_hash}")

    import pyarrow.parquet as pq
    table = pq.read_table(PARQUET_PATH, columns=["slide_id", "patch_id", "medical_center", "biological_class"])
    df_meta = table.to_pandas()
    df_meta["center"] = df_meta["medical_center"]
    df_meta["label"] = (df_meta["biological_class"] == "tumor").astype(int)
    df_meta["patient_id"] = df_meta["slide_id"].apply(extract_patient_id)

    total_patches = len(df_meta)
    unique_slides = df_meta["slide_id"].nunique()
    unique_patients = df_meta["patient_id"].nunique()
    print(f"Total patches: {total_patches}, Unique slides: {unique_slides}, Unique patients: {unique_patients}")

    # Save Data Manifest
    manifest_rows = []
    for (center, label), group in df_meta.groupby(["center", "label"]):
        manifest_rows.append({
            "center": center,
            "label": label,
            "cell": f"({center}, {label})",
            "n_patches": len(group),
            "n_slides": group["slide_id"].nunique(),
            "n_patients": group["patient_id"].nunique()
        })
    df_manifest = pd.DataFrame(manifest_rows)
    df_manifest.to_csv(os.path.join(OUTPUT_DIR, "external_data_manifest.csv"), index=False)

    # 2. Patient-Disjoint Splits
    df_splits = create_patient_disjoint_splits(df_meta, seed=20260906)
    split_manifest_path = os.path.join(OUTPUT_DIR, "external_split_manifest.csv")
    df_splits.to_csv(split_manifest_path, index=False)
    print("Patient-disjoint splits created:")
    print(df_splits.groupby(["split", "medical_center"]).size())

    # 3. Slide Provenance Manifest (G2)
    from soict_siteconfound.revision_v4.build_provenance_manifest import generate_provenance_manifest
    prov_df = generate_provenance_manifest(
        split_manifest_path, output_dir=OUTPUT_DIR, expected_total_patches=total_patches
    )

    # 4. Load Features & Train Head
    print(f"Loading cached features from {FEATURE_CACHE}...")
    data = np.load(FEATURE_CACHE, allow_pickle=True)
    X = data["X"]
    y = data["y"]

    # Merge splits with df_meta in original order
    df_meta_split = df_meta.merge(df_splits[["slide_id", "split"]], on="slide_id", how="left")

    split_counts = df_meta_split.groupby("split").agg(
        n_slides=("slide_id", "nunique"),
        n_patients=("patient_id", "nunique"),
        n_patches=("slide_id", "count")
    ).to_dict("index")

    # Prospective Protocol Freeze (G5)
    protocol = {
        "dataset": "bifold-pathomics/PathoROB-camelyon",
        "dataset_sha256": sha256_hash,
        "backbone": "ResNet-50 ImageNet pre-trained (torchvision ResNet50_Weights.DEFAULT)",
        "classifier": "LogisticRegression(C=1.0, max_iter=500, random_state=42)",
        "split_unit": "patient_disjoint (91 derived keys, 0 leakage under derived keys)",
        "split_counts_actual": {s: {k: int(v) for k, v in data.items()} for s, data in split_counts.items()},
        "primary_metric": "slide_equal_within_cell_accuracy",
        "sensitivity_metric": "patch_weighted_within_cell_accuracy",
        "target_universe": "10 cells (5 centers x 2 biological labels, uniform Q=0.10)",
        "site_only_protocol": "frozen_from_train_majority_vote",
        "mask_replicates_per_level": 5,
        "mask_seeds": [42, 43, 44, 45, 46],
    }
    with open(os.path.join(OUTPUT_DIR, "protocol_frozen.json"), "w") as f:
        json.dump(protocol, f, indent=2)

    train_mask = (df_meta_split["split"] == "train").values
    val_mask = (df_meta_split["split"] == "val").values
    ref_mask = (df_meta_split["split"] == "reference").values

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_ref, y_ref = X[ref_mask], y[ref_mask]
    df_ref = df_meta_split[ref_mask].copy().reset_index(drop=True)

    print(f"Train patches: {len(X_train)}, Val patches: {len(X_val)}, Reference patches: {len(X_ref)}")

    clf = LogisticRegression(C=1.0, max_iter=500, random_state=42)
    clf.fit(X_train, y_train)

    val_acc = clf.score(X_val, y_val)
    print(f"Validation accuracy of linear probe: {val_acc:.4f}")

    # Predict on Reference set
    ref_probs = clf.predict_proba(X_ref)[:, 1]
    ref_preds = (ref_probs >= 0.5).astype(int)
    ref_correct = (ref_preds == y_ref).astype(int)

    df_ref["pred_prob"] = ref_probs
    df_ref["pred"] = ref_preds
    df_ref["correct"] = ref_correct
    df_ref["cell"] = [f"({c}, {l})" for c, l in zip(df_ref["center"], df_ref["label"])]

    # Save frozen reference predictions
    ref_pred_path = os.path.join(OUTPUT_DIR, "external_predictions.parquet")
    df_ref[["slide_id", "patient_id", "patch_id", "center", "label", "cell", "pred_prob", "pred", "correct"]].to_parquet(ref_pred_path, index=False)
    print(f"Saved frozen reference predictions to {ref_pred_path}")

    # 5. Site-Only Baseline Frozen from Train Majority Vote (F3)
    train_df = df_meta_split[train_mask]
    site_train_majority = {}
    for c in sorted(df_meta["center"].unique()):
        c_train = train_df[train_df["center"] == c]
        maj_label = c_train["label"].mode()[0]
        site_train_majority[c] = int(maj_label)
    print("Site-only frozen lookup from Train:", site_train_majority)

    # Reference pooled site-only accuracy
    site_only_pooled = float(np.mean([
        1 if site_train_majority[c] == l else 0
        for c, l in zip(df_ref["center"], df_ref["label"])
    ]))
    # Under uniform target Q across (center, 0) and (center, 1), target-standardized is exactly 0.5000
    site_only_target_standardized = 0.5000

    # 6. Primary and Sensitivity Reference Accuracies (F3)
    all_cells = sorted(list(set(f"({c}, {l})" for c in sorted(df_meta["center"].unique()) for l in [0, 1])))
    target_q = {c: 1.0 / len(all_cells) for c in all_cells}

    # (a) Slide-equal within-cell accuracy (PRIMARY)
    # Step 1: slide-level accuracy in each cell
    slide_cell_accs = df_ref.groupby(["cell", "slide_id"])["correct"].mean().reset_index()
    # Step 2: mean across slides within cell
    cell_slide_equal_acc = slide_cell_accs.groupby("cell")["correct"].mean().to_dict()
    ref_primary_truth = sum(target_q[c] * cell_slide_equal_acc[c] for c in all_cells)

    # (b) Patch-weighted within-cell accuracy (SENSITIVITY)
    cell_patch_acc = df_ref.groupby("cell")["correct"].mean().to_dict()
    ref_sensitivity_truth = sum(target_q[c] * cell_patch_acc[c] for c in all_cells)

    print(f"Reference Target Accuracy - PRIMARY (slide-equal within cell): {ref_primary_truth:.4f}")
    print(f"Reference Target Accuracy - SENSITIVITY (patch-weighted): {ref_sensitivity_truth:.4f}")

    # 7. Systematic Mask Evaluation Benchmark (F3)
    # Levels: 0%, 10%, 20%, 30%, 40%, 50% missing mass
    # With 5 random seeds per level > 0 to measure variance across mask realizations
    missing_levels = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]
    mask_seeds = [42, 43, 44, 45, 46]

    mask_records = []
    results_records = []

    for m_pct in missing_levels:
        n_miss = int(round(m_pct * len(all_cells)))
        seeds_to_run = [42] if n_miss == 0 else mask_seeds

        for s_idx, s in enumerate(seeds_to_run):
            mask_id = f"M_{int(m_pct*100)}pct_seed{s}" if n_miss > 0 else "M_00pct_full_support"
            rng = np.random.default_rng(s)

            if n_miss == 0:
                missing = []
            else:
                missing = sorted(list(rng.choice(all_cells, size=n_miss, replace=False)))

            obs_cells = [c for c in all_cells if c not in missing]
            obs_df = df_ref[df_ref["cell"].isin(obs_cells)]

            mask_records.append({
                "mask_id": mask_id,
                "missing_mass": m_pct,
                "missing_cells_count": n_miss,
                "missing_cells": json.dumps(missing),
                "seed": s
            })

            # Evaluator measurements:
            # 1. Available-case pooled accuracy
            pooled_acc = float(obs_df["correct"].mean())
            pooled_error = abs(pooled_acc - ref_primary_truth)

            # 2. Restricted target accuracy (drop-missing-and-renormalize)
            obs_weight_sum = sum(target_q[c] for c in obs_cells)
            if obs_weight_sum > 0:
                restr_acc_primary = sum(target_q[c] * cell_slide_equal_acc[c] for c in obs_cells) / obs_weight_sum
                restr_acc_sensitivity = sum(target_q[c] * cell_patch_acc[c] for c in obs_cells) / obs_weight_sum
            else:
                restr_acc_primary = None
                restr_acc_sensitivity = None

            # Point estimate for ORIGINAL Q under missing support is NOT_IDENTIFIED
            point_estimate_original_q = ref_primary_truth if n_miss == 0 else None

            # 3. CABV Generic Envelope on original Q (PRIMARY)
            cabv_low_prim = sum(target_q[c] * cell_slide_equal_acc[c] for c in obs_cells) + sum(target_q[c] * 0.0 for c in missing)
            cabv_high_prim = sum(target_q[c] * cell_slide_equal_acc[c] for c in obs_cells) + sum(target_q[c] * 1.0 for c in missing)
            cabv_width_prim = cabv_high_prim - cabv_low_prim
            contains_prim = (cabv_low_prim <= ref_primary_truth <= cabv_high_prim)

            # 4. CABV Generic Envelope (SENSITIVITY - patch-weighted)
            cabv_low_sens = sum(target_q[c] * cell_patch_acc[c] for c in obs_cells) + sum(target_q[c] * 0.0 for c in missing)
            cabv_high_sens = sum(target_q[c] * cell_patch_acc[c] for c in obs_cells) + sum(target_q[c] * 1.0 for c in missing)
            cabv_width_sens = cabv_high_sens - cabv_low_sens
            contains_sens = (cabv_low_sens <= ref_sensitivity_truth <= cabv_high_sens)

            results_records.append({
                "mask_id": mask_id,
                "missing_mass": round(m_pct, 2),
                "retained_mass": round(1.0 - m_pct, 2),
                "missing_cells_count": n_miss,
                "seed": s,
                "ref_primary_truth": round(ref_primary_truth, 4),
                "ref_sensitivity_truth": round(ref_sensitivity_truth, 4),
                "pooled_acc": round(pooled_acc, 4),
                "pooled_error": round(pooled_error, 4),
                "restricted_target_acc_primary": round(restr_acc_primary, 4) if restr_acc_primary else None,
                "restricted_target_error_primary": round(abs(restr_acc_primary - ref_primary_truth), 4) if restr_acc_primary else None,
                "point_estimate_original_q": round(point_estimate_original_q, 4) if point_estimate_original_q is not None else "NOT_IDENTIFIED",
                "cabv_lower_primary": round(cabv_low_prim, 4),
                "cabv_upper_primary": round(cabv_high_prim, 4),
                "cabv_width_primary": round(cabv_width_prim, 4),
                "cabv_contains_primary": contains_prim,
                "cabv_lower_sensitivity": round(cabv_low_sens, 4),
                "cabv_upper_sensitivity": round(cabv_high_sens, 4),
                "cabv_width_sensitivity": round(cabv_width_sens, 4),
                "cabv_contains_sensitivity": contains_sens,
                "site_only_pooled": round(site_only_pooled, 4),
                "site_only_target_standardized": round(site_only_target_standardized, 4),
            })

    # Add mixed stress-test: 2 missing cells + observed cells subsampled to 1 slide each (G1)
    rng_sub = np.random.default_rng(mixed_subsample_seed)
    mixed_missing = all_cells[:2]
    mixed_obs = [c for c in all_cells if c not in mixed_missing]
    # Pick 1 slide per observed cell
    sub_slides = []
    for c in mixed_obs:
        c_slides = df_ref[df_ref["cell"] == c]["slide_id"].unique()
        sub_slides.append(rng_sub.choice(c_slides))
    sub_df = df_ref[df_ref["slide_id"].isin(sub_slides) & df_ref["cell"].isin(mixed_obs)]
    sub_cell_accs = sub_df.groupby("cell")["correct"].mean().to_dict()

    # Save revealed items manifest so reviewer can reproduce exact selection (G1)
    revealed_manifest_rows = []
    for s in sub_slides:
        c = df_ref[df_ref["slide_id"] == s]["cell"].iloc[0]
        n_p = len(df_ref[df_ref["slide_id"] == s])
        revealed_manifest_rows.append({"slide_id": str(s), "cell": str(c), "n_patches": int(n_p)})
    pd.DataFrame(revealed_manifest_rows).to_csv(os.path.join(OUTPUT_DIR, "revealed_items_manifest.csv"), index=False)

    # Compute shared finite-reference bounds for both primary and sensitivity (G1, H1).
    # Round-4 fix: the auditor-facing function must not be handed a table that already carries
    # every item's real correctness (a "trust me, I'll only look at the revealed ones" pattern
    # that let a hidden-NaN item silently vanish from a denominator in round 3). Build the two
    # tables the corrected API actually requires: reference_metadata (IDs only, no correctness)
    # and revealed_outcomes (correctness, ONLY for the revealed slides).
    from soict_siteconfound.revision_v4.finite_reference_weights import compute_finite_reference_bounds
    reference_metadata = df_ref[["cell", "slide_id", "patch_id"]].copy()
    revealed_outcomes = df_ref.loc[
        df_ref["slide_id"].isin(sub_slides), ["slide_id", "patch_id", "correct"]
    ].copy()
    finite_bounds = compute_finite_reference_bounds(
        reference_metadata=reference_metadata,
        revealed_outcomes=revealed_outcomes,
        target_q=target_q,
        revealed_slide_ids=set(sub_slides),
    )
    mixed_prim_low = finite_bounds["primary_slide_equal"]["lower"]
    mixed_prim_high = finite_bounds["primary_slide_equal"]["upper"]
    mixed_sens_low = finite_bounds["sensitivity_patch_weighted"]["lower"]
    mixed_sens_high = finite_bounds["sensitivity_patch_weighted"]["upper"]

    results_records.append({
        "mask_id": "M_mixed_2miss_subsample1slide",
        "missing_mass": 0.20,
        "retained_mass": 0.80,
        "missing_cells_count": 2,
        "seed": 999,
        "ref_primary_truth": round(ref_primary_truth, 4),
        "ref_sensitivity_truth": round(ref_sensitivity_truth, 4),
        "pooled_acc": round(float(sub_df["correct"].mean()), 4),
        "pooled_error": round(abs(float(sub_df["correct"].mean()) - ref_primary_truth), 4),
        "restricted_target_acc_primary": round(float(np.mean([sub_cell_accs[c] for c in mixed_obs])), 4),
        "restricted_target_error_primary": round(abs(float(np.mean([sub_cell_accs[c] for c in mixed_obs])) - ref_primary_truth), 4),
        "point_estimate_original_q": "NOT_IDENTIFIED",
        "cabv_lower_primary": round(mixed_prim_low, 4),
        "cabv_upper_primary": round(mixed_prim_high, 4),
        "cabv_width_primary": round(mixed_prim_high - mixed_prim_low, 4),
        "cabv_contains_primary": (mixed_prim_low <= ref_primary_truth <= mixed_prim_high),
        "cabv_lower_sensitivity": round(mixed_sens_low, 4),
        "cabv_upper_sensitivity": round(mixed_sens_high, 4),
        "cabv_width_sensitivity": round(mixed_sens_high - mixed_sens_low, 4),
        "cabv_contains_sensitivity": (mixed_sens_low <= ref_sensitivity_truth <= mixed_sens_high),
        "site_only_pooled": round(site_only_pooled, 4),
        "site_only_target_standardized": round(site_only_target_standardized, 4),
    })

    df_results = pd.DataFrame(results_records)
    df_masks = pd.DataFrame(mask_records)

    results_path = os.path.join(OUTPUT_DIR, "external_masking_results.csv")
    masks_path = os.path.join(OUTPUT_DIR, "mask_manifest.csv")

    df_results.to_csv(results_path, index=False)
    df_masks.to_csv(masks_path, index=False)

    print(f"\nSaved round 2 results to {results_path}")
    print("\nSummary of Primary Results (First 7 runs):")
    print(df_results[["mask_id", "missing_mass", "pooled_acc", "restricted_target_acc_primary", "cabv_lower_primary", "cabv_upper_primary", "cabv_width_primary"]].head(7))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="E6 PathoROB-Camelyon external masked-evaluation")
    ap.add_argument("--output-dir", default=OUTPUT_DIR, help="Round-versioned output directory")
    ap.add_argument("--parquet-path", default=PARQUET_PATH)
    ap.add_argument("--feature-cache", default=FEATURE_CACHE,
                     help="Cached ResNet-50 features (.npz). This run reads cached features; it "
                          "does NOT re-extract from images, and prints that fact explicitly.")
    ap.add_argument("--mixed-subsample-seed", type=int, default=999)
    args = ap.parse_args()
    print(f"[E6] output_dir={args.output_dir}")
    print(f"[E6] REPRODUCTION MODE: cached-feature reproduction from {args.feature_cache} "
          "(NOT a fresh image->feature extraction run)")
    run_e6_round2_pipeline(
        output_dir=args.output_dir,
        parquet_path=args.parquet_path,
        feature_cache=args.feature_cache,
        mixed_subsample_seed=args.mixed_subsample_seed,
    )
