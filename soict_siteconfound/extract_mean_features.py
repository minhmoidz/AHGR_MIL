"""Stream slide-level mean embeddings from large UNI2-h HDF5 bags.

The per-slide cache makes the 74 GB extraction resumable.  Writes are atomic,
so interruption cannot leave a valid-looking partial embedding.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def mean_h5(path: Path, chunk_patches: int = 4096) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        if "features" not in handle:
            raise ValueError(f"{path}: missing 'features' dataset")
        data = handle["features"]
        if data.ndim == 3 and data.shape[0] == 1:
            n, width = data.shape[1], data.shape[2]
            get = lambda a, b: data[0, a:b]
        elif data.ndim == 2:
            n, width = data.shape
            get = lambda a, b: data[a:b]
        else:
            raise ValueError(f"{path}: unsupported feature shape {data.shape}")
        if n == 0:
            raise ValueError(f"{path}: empty feature bag")
        total = np.zeros(width, dtype=np.float64)
        for start in range(0, n, chunk_patches):
            block = np.asarray(get(start, min(start + chunk_patches, n)))
            if not np.isfinite(block).all():
                raise ValueError(f"{path}: non-finite feature values")
            total += block.sum(axis=0, dtype=np.float64)
    return (total / n).astype(np.float32)


def load_registry(split_root: Path, cohorts: list[str]) -> pd.DataFrame:
    rows = []
    for cohort in cohorts:
        frame = pd.read_csv(split_root / cohort / "fold_0.csv")
        required = {"slide_id", "patient_id"}
        if missing := required - set(frame.columns):
            raise ValueError(f"{cohort}: missing columns {sorted(missing)}")
        frame = frame[["slide_id", "patient_id"]].copy()
        frame["cohort"] = cohort
        frame["tss"] = frame.patient_id.astype(str).str.split("-").str[1]
        rows.append(frame)
    registry = pd.concat(rows, ignore_index=True)
    if registry.slide_id.duplicated().any():
        raise ValueError("duplicate slide IDs in registry")
    return registry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--split-root", default="Meta_Ours/w8yi_suite/common/splits")
    ap.add_argument("--cohorts", nargs="+", default=["TCGA-LUAD", "TCGA-LUSC"])
    ap.add_argument("--cache-dir", default="soict_siteconfound/cache/mean_features")
    ap.add_argument("--out", default="soict_siteconfound/results/lung_mean_features.npz")
    ap.add_argument("--chunk-patches", type=int, default=4096)
    args = ap.parse_args()

    registry = load_registry(Path(args.split_root), args.cohorts)
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    vectors, missing = [], []
    for index, row in enumerate(registry.itertuples(index=False), 1):
        cached = cache / f"{row.slide_id}.npy"
        source = Path(args.data_root) / row.cohort / "features" / f"{row.slide_id}.h5"
        if not cached.exists():
            if not source.exists():
                missing.append(str(source))
                continue
            vector = mean_h5(source, args.chunk_patches)
            temporary = cached.with_suffix(".npy.tmp")
            with open(temporary, "wb") as stream:
                np.save(stream, vector, allow_pickle=False)
            os.replace(temporary, cached)
        vector = np.load(cached, allow_pickle=False)
        if vector.ndim != 1 or not np.isfinite(vector).all():
            raise ValueError(f"{cached}: invalid cached vector")
        vectors.append((row, vector))
        if index % 25 == 0 or index == len(registry):
            print(f"processed {index}/{len(registry)} slides", flush=True)
    if missing:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(f"missing {len(missing)} feature files:\n{preview}")
    widths = {len(vector) for _, vector in vectors}
    if len(widths) != 1 or len(vectors) != len(registry):
        raise ValueError("inconsistent embedding dimensions or incomplete registry")
    metadata = pd.DataFrame([row._asdict() for row, _ in vectors])
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        features=np.stack([vector for _, vector in vectors]),
        slide_id=metadata.slide_id.to_numpy(dtype=str),
        patient_id=metadata.patient_id.to_numpy(dtype=str),
        cohort=metadata.cohort.to_numpy(dtype=str),
        tss=metadata.tss.to_numpy(dtype=str),
    )
    print(f"wrote {len(metadata)} embeddings of width {widths.pop()} to {destination}")


if __name__ == "__main__":
    main()
