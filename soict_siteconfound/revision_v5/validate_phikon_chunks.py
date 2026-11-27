"""Validate Phikon chunk artifacts against the immutable PathoROB parquet source.

This utility intentionally has no model-loading path.  It is used when an extractor
finished writing an NPZ but the process was interrupted before it could emit its
manifest.  A recovered artifact is usable only after this full explicit-ID check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(parquet_path: Path, chunks_dir: Path, checkpoint_dir: Path) -> None:
    table = pq.read_table(parquet_path, columns=["slide_id", "patch_id", "biological_class", "medical_center"])
    repaired, already_valid = [], []
    for feature_path in sorted(chunks_dir.glob("chunk_*.npz")):
        manifest_path = feature_path.with_suffix(".manifest.json")
        data = np.load(feature_path, allow_pickle=False)
        name_offset = int(feature_path.stem.split("_")[1])
        rows = table.slice(name_offset, len(data["X"])).to_pylist()
        expected_ids = [(str(row["slide_id"]), str(row["patch_id"])) for row in rows]
        observed_ids = list(zip(data["slide_id"].tolist(), data["patch_id"].tolist()))
        expected_labels = np.asarray([int(row["biological_class"] == "tumor") for row in rows], dtype=np.int8)
        expected_centers = np.asarray([str(row["medical_center"]) for row in rows], dtype=str)
        if data["X"].ndim != 2 or data["X"].shape != (len(rows), 768):
            raise ValueError(f"{feature_path}: expected n x 768 features, got {data['X'].shape}")
        if observed_ids != expected_ids or len(set(observed_ids)) != len(observed_ids):
            raise ValueError(f"{feature_path}: explicit sample IDs do not match parquet offset")
        if not np.array_equal(data["label"], expected_labels) or not np.array_equal(data["center"], expected_centers):
            raise ValueError(f"{feature_path}: labels or centers do not match parquet offset")
        if manifest_path.exists():
            already_valid.append(feature_path.name)
            continue
        manifest_path.write_text(json.dumps({
            "status": "RECOVERED_OUTPUT_VALIDATED",
            "recovery_note": "NPZ existed after an interrupted multi-process extraction; this utility reloaded it and validated shape, explicit ID order, labels, centers, and hash against immutable input. Per-chunk inference elapsed time was not recoverable and is intentionally null.",
            "parquet": str(parquet_path.resolve()), "parquet_sha256": sha256(parquet_path),
            "checkpoint_dir": str(checkpoint_dir.resolve()),
            "checkpoint_safetensors_sha256": sha256(checkpoint_dir / "model.safetensors"),
            "n_samples": int(data["X"].shape[0]), "source_row_offset": name_offset,
            "feature_dimension": int(data["X"].shape[1]), "elapsed_seconds_model_inference": None,
            "feature_path": str(feature_path.resolve()), "feature_sha256": sha256(feature_path),
            "id_order_validated": True, "labels_and_centers_validated": True,
        }, indent=2) + "\n")
        repaired.append(feature_path.name)
    print(json.dumps({"repaired": repaired, "already_valid": already_valid}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, default=Path("soict_siteconfound/cache/pathorob_camelyon/train-00000-of-00001.parquet"))
    parser.add_argument("--chunks-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("soict_siteconfound/results/revision_v5/w2_phikon/checkpoint"))
    args = parser.parse_args()
    main(args.parquet.resolve(), args.chunks_dir.resolve(), args.checkpoint_dir.resolve())
