"""Validate and compact the bounded-runtime chunks of the frozen v5 E8 enumeration."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for b in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main(chunks_root: Path, output_dir: Path) -> None:
    chunks = sorted(path for path in chunks_root.iterdir() if path.is_dir() and path.name.startswith("chunk_"))
    if not chunks:
        raise FileNotFoundError(f"no chunk directories under {chunks_root}")
    output_dir.mkdir(parents=True, exist_ok=False)
    effective = [json.loads((path / "effective_config.json").read_text()) for path in chunks]
    for path, cfg in zip(chunks, effective):
        required = ["mask_family.csv", "per_run_trajectories.csv", "per_run_auwbc.csv", "thresholds_and_censoring.csv", "per_mask_summary.csv"]
        missing = [name for name in required if not (path / name).exists()]
        if missing:
            raise FileNotFoundError(f"incomplete chunk {path}: {missing}")
        if cfg["smoke"]:
            raise ValueError(f"smoke chunk cannot enter final aggregate: {path}")
    config_hashes = {cfg["config_sha256"] for cfg in effective}
    input_hashes = {cfg["input_predictions_sha256"] for cfg in effective}
    if len(config_hashes) != 1 or len(input_hashes) != 1:
        raise ValueError("chunks do not share one frozen config and input hash")
    masks = pd.concat([pd.read_csv(path / "mask_family.csv") for path in chunks], ignore_index=True)
    if masks["mask_id"].duplicated().any():
        raise ValueError("duplicate masks across chunks")
    expected = {1: 10, 2: 45, 3: 120, 5: 252}
    observed = masks.groupby("mask_size").size().to_dict()
    if observed != expected or len(masks) != sum(expected.values()):
        raise ValueError(f"mask enumeration incomplete: expected {expected}, observed {observed}")
    per_mask = pd.concat([pd.read_csv(path / "per_mask_summary.csv") for path in chunks], ignore_index=True)
    auwbc = pd.concat([pd.read_csv(path / "per_run_auwbc.csv") for path in chunks], ignore_index=True)
    thresholds = pd.concat([pd.read_csv(path / "thresholds_and_censoring.csv") for path in chunks], ignore_index=True)
    aggregate = auwbc.groupby(["mask_size", "target", "policy", "weighting"], as_index=False).agg(
        n_mask_seed_runs=("auwbc", "size"), mean_auwbc=("auwbc", "mean"), std_auwbc=("auwbc", "std")
    )
    paired_rows = []
    for weighting, current in auwbc.groupby("weighting"):
        pivot = current.pivot(index=["mask_id", "mask_size", "target", "policy_seed"], columns="policy", values="auwbc").reset_index()
        for baseline in ["uniform_groups", "uniform_cells", "missing_cell_prioritized"]:
            diff = pivot["target_weighted"] - pivot[baseline]
            for (target, size), use in pivot.groupby(["target", "mask_size"]).groups.items():
                values = diff.loc[list(use)]
                paired_rows.append({"weighting": weighting, "target": target, "mask_size": size, "comparison": f"target_weighted_minus_{baseline}", "n_paired_mask_seed_runs": len(values), "mean_auwbc_difference": values.mean(), "std_auwbc_difference": values.std()})
    threshold_summary = thresholds.groupby(["mask_size", "target", "policy", "weighting", "threshold"], as_index=False).agg(
        n_runs=("censored", "size"), success_rate=("censored", lambda x: float((~x).mean())),
        mean_budget_among_achieved=("budget_if_achieved", "mean"), mean_actual_final_spend=("actual_final_spend", "mean"),
    )
    # Every chunk has 30 seeds per mask.  Combine per-chunk figure means by its count of masks
    # in each size, avoiding a 400+ MB duplicate trajectory file in the compact final directory.
    figure_parts = []
    for path in chunks:
        fig = pd.read_csv(path / "figure_data.csv")
        counts = pd.read_csv(path / "mask_family.csv").groupby("mask_size").size().to_dict()
        fig["n_masks_weight"] = fig["mask_size"].map(counts)
        figure_parts.append(fig)
    figure = pd.concat(figure_parts, ignore_index=True)
    metrics = ["mean_primary_width", "mean_sensitivity_width", "mean_missing_mass", "mean_actual_spend"]
    for metric in metrics:
        figure[metric] = figure[metric] * figure["n_masks_weight"]
    figure = figure.groupby(["mask_size", "target", "policy", "step"], as_index=False).agg(
        n_masks_weight=("n_masks_weight", "sum"), **{metric: (metric, "sum") for metric in metrics}
    )
    for metric in metrics:
        figure[metric] = figure[metric] / figure["n_masks_weight"]
    masks.to_csv(output_dir / "mask_family.csv", index=False)
    per_mask.to_csv(output_dir / "per_mask_summary.csv", index=False)
    aggregate.to_csv(output_dir / "aggregate_summary.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(output_dir / "paired_comparisons.csv", index=False)
    threshold_summary.to_csv(output_dir / "threshold_summary.csv", index=False)
    figure.to_csv(output_dir / "figure_data.csv", index=False)
    pd.DataFrame({
        "chunk_dir": [str(path.resolve()) for path in chunks],
        "per_run_trajectories_sha256": [sha256(path / "per_run_trajectories.csv") for path in chunks],
        "n_masks": [cfg["n_masks"] for cfg in effective],
        "mask_offset": [cfg["mask_offset"] for cfg in effective],
    }).to_csv(output_dir / "per_run_trajectory_chunk_index.csv", index=False)
    manifest = {
        "status": "COMPLETE_ENUMERATION",
        "n_chunks": len(chunks), "n_masks": len(masks), "mask_counts": {str(k): int(v) for k, v in observed.items()},
        "n_trajectory_rows": int(sum(sum(1 for _ in (path / "per_run_trajectories.csv").open()) - 1 for path in chunks)),
        "config_sha256": next(iter(config_hashes)), "input_predictions_sha256": next(iter(input_hashes)),
        "note": "Per-run trajectories remain losslessly in chunk files indexed here; compact summaries are generated from exactly those chunks.",
    }
    (output_dir / "aggregate_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    main(args.chunks_root.resolve(), args.output_dir.resolve())
