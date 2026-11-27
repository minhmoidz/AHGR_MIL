"""Pinned CPU feature extraction for the v5 PathoROB-Camelyon Phikon sensitivity run."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


REPO_ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main(parquet_path: Path, checkpoint_dir: Path, output_path: Path, n_samples: int, batch_size: int, offset: int, run_label: str) -> None:
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing feature artifact: {output_path}")
    table = pq.read_table(parquet_path, columns=["image", "slide_id", "patch_id", "biological_class", "medical_center"])
    if offset < 0 or offset >= len(table):
        raise ValueError(f"offset must be in [0, {len(table) - 1}], got {offset}")
    take = len(table) - offset if n_samples <= 0 else min(n_samples, len(table) - offset)
    table = table.slice(offset, take)
    rows = table.to_pylist()
    ids = [(str(row["slide_id"]), str(row["patch_id"])) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate explicit (slide_id, patch_id) IDs in selected extraction input")
    images = [Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB") for row in rows]
    labels = np.array([int(row["biological_class"] == "tumor") for row in rows], dtype=np.int8)
    centers = np.array([str(row["medical_center"]) for row in rows], dtype=str)
    processor = AutoImageProcessor.from_pretrained(checkpoint_dir, local_files_only=True)
    model = AutoModel.from_pretrained(checkpoint_dir, local_files_only=True)
    model.eval()
    outputs = []
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = processor(images=images[start:start + batch_size], return_tensors="pt")
            values = model(**batch).last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32, copy=False)
            outputs.append(values)
    features = np.concatenate(outputs, axis=0)
    elapsed = time.perf_counter() - started
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        X=features,
        slide_id=np.array([x[0] for x in ids], dtype=str),
        patch_id=np.array([x[1] for x in ids], dtype=str),
        center=centers,
        label=labels,
    )
    # Reload rather than trusting in-memory ordering: explicit IDs/labels are part of the artifact contract.
    saved = np.load(output_path, allow_pickle=False)
    if saved["X"].shape[0] != len(ids) or saved["X"].shape[1] != features.shape[1]:
        raise AssertionError("saved feature matrix shape differs from extraction result")
    if list(zip(saved["slide_id"].tolist(), saved["patch_id"].tolist())) != ids:
        raise AssertionError("saved sample IDs differ from input order")
    if not np.array_equal(saved["label"], labels) or not np.array_equal(saved["center"], centers):
        raise AssertionError("saved labels or centers differ from input metadata")
    manifest = {
        "status": f"{run_label.upper()}_COMPLETE",
        "parquet": str(parquet_path.resolve()), "parquet_sha256": sha256(parquet_path),
        "checkpoint_dir": str(checkpoint_dir.resolve()), "checkpoint_safetensors_sha256": sha256(checkpoint_dir / "model.safetensors"),
        "n_samples": len(ids), "source_row_offset": offset, "feature_dimension": int(features.shape[1]), "batch_size": batch_size,
        "elapsed_seconds_model_inference": elapsed, "samples_per_second": len(ids) / elapsed if elapsed else None,
        "torch": torch.__version__, "transformers": __import__("transformers").__version__,
        "device": "cpu", "cuda_available": bool(torch.cuda.is_available()), "platform": platform.platform(),
        "feature_path": str(output_path.resolve()), "feature_sha256": sha256(output_path),
        "id_order_validated": True, "labels_and_centers_validated": True,
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--parquet", type=Path, default=REPO_ROOT / "soict_siteconfound/cache/pathorob_camelyon/train-00000-of-00001.parquet")
    p.add_argument("--checkpoint-dir", type=Path, default=REPO_ROOT / "soict_siteconfound/results/revision_v5/w2_phikon/checkpoint")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--n-samples", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--run-label", choices=["smoke", "chunk", "full"], default="smoke")
    args = p.parse_args()
    main(args.parquet.resolve(), args.checkpoint_dir.resolve(), args.output.resolve(), args.n_samples, args.batch_size, args.offset, args.run_label)
