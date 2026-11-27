"""Frozen v5 Phikon linear-probe external sensitivity experiment.

This consumes only complete, explicit-ID validated feature chunks.  It never changes the
v4 split, fits its linear head on train only, and keeps observed-case estimates distinct from
the original-target finite-reference interval under whole-cell masks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression

from soict_siteconfound.revision_v4.confidence_set_engine import compute_finite_reference_envelope


ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cell(center: str, label: int) -> str:
    return f"{center}::{int(label)}"


def load_features(chunks_dir: Path, parquet_path: Path) -> tuple[np.ndarray, pd.DataFrame, list[dict]]:
    expected = pq.read_table(parquet_path, columns=["slide_id", "patch_id", "medical_center", "biological_class"]).to_pandas()
    expected["label"] = (expected["biological_class"] == "tumor").astype(np.int8)
    chunks = []
    manifests = []
    offset = 0
    for path in sorted(chunks_dir.glob("chunk_*.npz")):
        manifest_path = path.with_suffix(".manifest.json")
        if not manifest_path.exists():
            raise FileNotFoundError(f"missing validation manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text())
        if manifest["source_row_offset"] != offset:
            raise ValueError(f"non-contiguous or wrong-order chunk at {path}; expected offset {offset}")
        data = np.load(path, allow_pickle=False)
        n = len(data["X"])
        source = expected.iloc[offset:offset + n]
        ids = list(zip(data["slide_id"].tolist(), data["patch_id"].tolist()))
        expected_ids = list(zip(source["slide_id"].astype(str), source["patch_id"].astype(str)))
        if ids != expected_ids or not np.array_equal(data["label"], source["label"].to_numpy()):
            raise ValueError(f"explicit IDs or labels fail revalidation in {path}")
        if not np.array_equal(data["center"], source["medical_center"].astype(str).to_numpy()):
            raise ValueError(f"centers fail revalidation in {path}")
        chunks.append(data["X"])
        manifests.append({"path": str(path.resolve()), "sha256": sha256(path), **manifest})
        offset += n
    if offset != len(expected):
        raise ValueError(f"incomplete feature extraction: have {offset} rows, require {len(expected)}")
    return np.concatenate(chunks, axis=0), expected, manifests


def target_maps(reference: pd.DataFrame) -> dict[str, dict[str, float]]:
    centers = sorted(reference["center"].astype(str).unique())
    labels = sorted(reference["label"].astype(int).unique())
    cells = [cell(c, y) for c in centers for y in labels]
    uniform = {c: 1.0 / len(cells) for c in cells}
    center_marginal = reference[["slide_id", "center"]].drop_duplicates()["center"].value_counts(normalize=True).to_dict()
    marginal = {cell(c, y): float(center_marginal[c]) / len(labels) for c in centers for y in labels}
    return {"primary_uniform_center_label": uniform, "secondary_reference_center_marginal_label_uniform": marginal}


def standardize(frame: pd.DataFrame, q: dict[str, float], weighting: str, value: str = "correct") -> float:
    if frame.empty:
        return float("nan")
    local = frame.copy()
    local["cell_key"] = [cell(c, y) for c, y in zip(local["center"], local["label"])]
    if weighting == "slide_equal_primary":
        means = local.groupby(["cell_key", "slide_id"])[value].mean().groupby("cell_key").mean()
    elif weighting == "patch_weighted_sensitivity":
        means = local.groupby("cell_key")[value].mean()
    else:
        raise ValueError(weighting)
    if set(q) - set(means.index):
        return float("nan")
    return float(sum(q[k] * means[k] for k in q))


def restricted_standardize(frame: pd.DataFrame, q: dict[str, float], weighting: str) -> float:
    available = {cell(c, y) for c, y in zip(frame["center"], frame["label"])}
    q_available = sum(q[k] for k in available)
    if not q_available:
        return float("nan")
    return standardize(frame, {k: q[k] / q_available for k in available}, weighting)


def mask_evaluation(reference: pd.DataFrame, mask_path: Path, output_path: Path) -> None:
    masks = pd.read_csv(mask_path)
    targets = target_maps(reference)
    prepared = reference.copy()
    prepared["cell_key"] = [cell(c, y) for c, y in zip(prepared["center"], prepared["label"])]
    universe = sorted(targets["primary_uniform_center_label"])
    patch_count = prepared.groupby("cell_key").size().to_dict()
    patch_success = prepared.groupby("cell_key")["correct"].sum().to_dict()
    slide_count = prepared.groupby("cell_key")["slide_id"].nunique().to_dict()
    slide_success = prepared.groupby(["cell_key", "slide_id"])["correct"].mean().groupby("cell_key").sum().to_dict()
    patch_mean = {key: float(patch_success[key] / patch_count[key]) for key in universe}
    slide_mean = {key: float(slide_success[key] / slide_count[key]) for key in universe}
    total_patches = sum(patch_count.values())
    total_successes = sum(patch_success.values())
    results = []
    for mask in masks.itertuples(index=False):
        hidden = set(json.loads(mask.masked_cells_json))
        revealed = [key for key in universe if key not in hidden]
        observed_patches = sum(patch_count[key] for key in revealed)
        observed_successes = sum(patch_success[key] for key in revealed)
        for target_name, q in targets.items():
            for weighting in ["slide_equal_primary", "patch_weighted_sensitivity"]:
                means = slide_mean if weighting == "slide_equal_primary" else patch_mean
                truth = float(sum(q[key] * means[key] for key in universe))
                q_revealed = sum(q[key] for key in revealed)
                restricted = float(sum(q[key] / q_revealed * means[key] for key in revealed))
                available_case = float(observed_successes / observed_patches)
                # The interval retains the original Q.  Its width is a masking/support property;
                # this code records it once and does not compare it across encoders.
                if weighting == "slide_equal_primary":
                    ref_counts = {key: int(slide_count[key]) for key in universe}
                    rev_counts = {key: int(slide_count[key]) if key in revealed else 0 for key in universe}
                    revealed_sums = {key: float(slide_success[key]) if key in revealed else 0.0 for key in universe}
                    interval, status = compute_finite_reference_envelope(target_weights=q, full_universe=universe, reference_counts=ref_counts, revealed_counts=rev_counts, revealed_slide_sums=revealed_sums, mode="slide_mean")
                else:
                    ref_counts = {key: int(patch_count[key]) for key in universe}
                    rev_counts = {key: int(patch_count[key]) if key in revealed else 0 for key in universe}
                    successes = {key: int(patch_success[key]) if key in revealed else 0 for key in universe}
                    interval, status = compute_finite_reference_envelope(target_weights=q, full_universe=universe, reference_counts=ref_counts, revealed_counts=rev_counts, revealed_successes=successes, mode="bernoulli")
                if interval is None:
                    raise RuntimeError(f"unexpected finite-reference state: {status}")
                results.append({
                    "mask_id": mask.mask_id, "mask_size": mask.mask_size, "target": target_name,
                    "weighting": weighting, "original_q_reference_accuracy": truth,
                    "available_case_accuracy": available_case,
                    "available_case_error_vs_reference": available_case - truth,
                    "restricted_target_accuracy": restricted,
                    "restricted_target_error_vs_reference": restricted - truth,
                    "original_q_lower": interval[0], "original_q_upper": interval[1],
                    "original_q_width": interval[1] - interval[0], "status": status,
                    "masked_cells_json": mask.masked_cells_json,
                })
    pd.DataFrame(results).to_csv(output_path, index=False)


def main(chunks_dir: Path, parquet_path: Path, split_path: Path, mask_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    X, meta, feature_manifests = load_features(chunks_dir, parquet_path)
    splits = pd.read_csv(split_path)
    meta = meta.merge(splits[["slide_id", "patient_id", "split"]], on="slide_id", how="left", validate="many_to_one")
    if meta["split"].isna().any():
        raise ValueError("a feature row lacks its frozen split")
    train = meta["split"].eq("train").to_numpy()
    val = meta["split"].eq("val").to_numpy()
    ref = meta["split"].eq("reference").to_numpy()
    clf = LogisticRegression(C=1.0, max_iter=500, random_state=42)
    clf.fit(X[train], meta.loc[train, "label"])
    meta["pred_prob"] = clf.predict_proba(X)[:, 1]
    meta["pred"] = (meta["pred_prob"] >= 0.5).astype(np.int8)
    meta["correct"] = (meta["pred"] == meta["label"]).astype(np.int8)
    reference = meta.loc[ref, ["slide_id", "patient_id", "patch_id", "medical_center", "label", "pred_prob", "pred", "correct"]].copy()
    reference = reference.rename(columns={"medical_center": "center"})
    reference["cell"] = [f"({c}, {y})" for c, y in zip(reference.center, reference.label)]
    reference.to_parquet(output_dir / "external_predictions.parquet", index=False)
    targets = target_maps(reference)
    metrics = []
    cells = []
    for subset, frame in [("train", meta.loc[train]), ("validation", meta.loc[val]), ("reference", meta.loc[ref])]:
        standardized_frame = frame.rename(columns={"medical_center": "center"})
        metrics.append({"split": subset, "metric": "pooled_accuracy", "target": "pooled", "weighting": "patch", "value": float(frame["correct"].mean()), "status": "ASSESSED"})
        for target_name, q in targets.items():
            for weighting in ["slide_equal_primary", "patch_weighted_sensitivity"]:
                value = standardize(standardized_frame, q, weighting)
                metrics.append({"split": subset, "metric": "target_standardized_accuracy", "target": target_name, "weighting": weighting, "value": value, "status": "ASSESSED" if np.isfinite(value) else "NOT_DEFINED_IN_SPLIT"})
    for (center, label), group in reference.groupby(["center", "label"]):
        cells.append({"center": center, "label": int(label), "n_patches": len(group), "n_slides": group.slide_id.nunique(), "accuracy_patch": group.correct.mean(), "accuracy_slide_equal": group.groupby("slide_id").correct.mean().mean()})
    # Site-only is fixed from train labels, then standardized with each actual Q (never hard-code .5).
    train_meta = meta.loc[train].copy()
    majority = train_meta.groupby("medical_center")["label"].agg(lambda x: int(x.mode().iat[0])).to_dict()
    site = reference.copy(); site["correct"] = [int(majority[c] == y) for c, y in zip(site.center, site.label)]
    for target_name, q in targets.items():
        for weighting in ["slide_equal_primary", "patch_weighted_sensitivity"]:
            metrics.append({"split": "reference", "metric": "site_only_frozen_train", "target": target_name, "weighting": weighting, "value": standardize(site, q, weighting), "status": "ASSESSED"})
    pd.DataFrame(metrics).to_csv(output_dir / "metrics.csv", index=False)
    pd.DataFrame(cells).to_csv(output_dir / "cell_performance.csv", index=False)
    mask_evaluation(reference, mask_path, output_dir / "masking_evaluation.csv")
    manifest = {
        "status": "COMPLETE", "feature_chunks": feature_manifests,
        "parquet_sha256": sha256(parquet_path), "split_manifest_sha256": sha256(split_path),
        "mask_family_sha256": sha256(mask_path), "head": "LogisticRegression(C=1.0,max_iter=500,random_state=42), fit train only",
        "n_total": len(meta), "n_train": int(train.sum()), "n_validation": int(val.sum()), "n_reference": int(ref.sum()),
        "reference_predictions_sha256": sha256(output_dir / "external_predictions.parquet"),
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks-dir", type=Path, required=True)
    parser.add_argument("--parquet", type=Path, default=ROOT / "soict_siteconfound/cache/pathorob_camelyon/train-00000-of-00001.parquet")
    parser.add_argument("--split-manifest", type=Path, default=ROOT / "soict_siteconfound/results/revision_v4_round4/external_split_manifest.csv")
    parser.add_argument("--mask-family", type=Path, default=ROOT / "soict_siteconfound/results/revision_v5/e8_final_verified/mask_family.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    main(args.chunks_dir.resolve(), args.parquet.resolve(), args.split_manifest.resolve(), args.mask_family.resolve(), args.output_dir.resolve())
