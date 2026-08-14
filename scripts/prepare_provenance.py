#!/usr/bin/env python3
"""Generate feature manifest, redact split CSVs, and compute checksums.

Usage:
  python scripts/prepare_provenance.py \\
      --dataset TCGA-ESCA \\
      --feature-dir data/TCGA-ESCA/features \\
      --splits-dir splits/TCGA-ESCA

Outputs a JSON summary (to stdout and --output file) with manifest path,
per-fold original SHA256 hashes, and redacted CSV paths.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path


FEATURE_MANIFEST_FORMAT = "candidate-e-h5-sha256-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def eprint(*args: object, **kwargs: object) -> None:
    print(*args, **kwargs, file=sys.stderr)


def generate_feature_manifest(feature_dir: Path, output_path: Path) -> dict:
    feature_dir = feature_dir.resolve()
    paths = sorted(feature_dir.glob("*.h5"))
    if not paths:
        raise FileNotFoundError(f"No .h5 files found in {feature_dir}")
    records = []
    for path in paths:
        records.append({
            "path": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    payload = {
        "format": FEATURE_MANIFEST_FORMAT,
        "feature_dir": str(feature_dir),
        "files": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    eprint(f"[provenance] Feature manifest written: {output_path}  ({len(records)} files)")
    return payload


def redact_split_csv(original_csv: Path, output_csv: Path) -> Path:
    rows = []
    fieldnames: list[str] | None = None
    with open(original_csv, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            split = row.get("split", "").strip().lower()
            if split in ("train", "val"):
                rows.append(row)
    if not rows:
        raise ValueError(f"No train/val rows in {original_csv}")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    eprint(f"[provenance] Redacted CSV: {output_csv}  ({len(rows)} train/val rows)")
    return output_csv


def process_dataset(
    dataset: str,
    feature_dir: Path,
    splits_dir: Path,
    manifest_dir: Path,
    redacted_dir: Path,
) -> dict:
    manifest_path = manifest_dir / f"{dataset}_feature_manifest.json"
    generate_feature_manifest(feature_dir, manifest_path)
    manifest_sha256 = sha256_file(manifest_path)

    folds: dict[str, dict] = {}
    for fold_path in sorted(splits_dir.glob("fold_*.csv")):
        if "_train_val" in fold_path.name or "_negative_control" in fold_path.name:
            continue
        if not fold_path.is_file():
            continue
        fold_name = fold_path.stem
        original_sha256 = sha256_file(fold_path)
        redacted_path = redacted_dir / f"{fold_name}_train_val.csv"
        redact_split_csv(fold_path, redacted_path)

        folds[fold_name] = {
            "original_path": str(fold_path.resolve()),
            "original_sha256": original_sha256,
            "redacted_path": str(redacted_path.resolve()),
            "redacted_sha256": sha256_file(redacted_path),
        }

    return {
        "dataset": dataset,
        "feature_dir": str(feature_dir.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": manifest_sha256,
        "folds": folds,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("TCGA-ESCA", "TCGA-Lung"))
    parser.add_argument("--feature-dir", type=Path, required=True,
                        help="Directory containing .h5 feature files")
    parser.add_argument("--splits-dir", type=Path, required=True,
                        help="Directory containing fold_*.csv split files")
    parser.add_argument("--manifest-dir", type=Path, default=None,
                        help="Where to write the feature manifest (default: same as --feature-dir)")
    parser.add_argument("--redacted-dir", type=Path, default=None,
                        help="Where to write redacted CSVs (default: same as --splits-dir)")
    parser.add_argument("--output", type=Path, default=None,
                        help="JSON summary path (default: stdout-only)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    feature_dir = args.feature_dir.resolve()
    splits_dir = args.splits_dir.resolve()
    manifest_dir = (args.manifest_dir or feature_dir).resolve()
    redacted_dir = (args.redacted_dir or splits_dir).resolve()

    if not feature_dir.is_dir():
        raise NotADirectoryError(feature_dir)
    if not splits_dir.is_dir():
        raise NotADirectoryError(splits_dir)

    result = process_dataset(
        args.dataset, feature_dir, splits_dir, manifest_dir, redacted_dir,
    )

    output_json = json.dumps(result, indent=2)
    print(output_json)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output_json + "\n")
        eprint(f"[provenance] Summary saved: {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
