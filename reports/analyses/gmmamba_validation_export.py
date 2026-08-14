#!/usr/bin/env python3
"""Standalone GMMamba validation export script for the gmmamba conda env.

Run with: /opt/anaconda3/envs/gmmamba/bin/python reports/analyses/gmmamba_validation_export.py

This script performs replay-verified checkpoint validation export for GMMamba
baselines on Direct ESCA-156 and Direct Lung-647 protocols. It reads the
Candidate A manifest, loads each GMMamba checkpoint, runs inference on val+test
splits, verifies test replay against saved predictions, and writes validation
sidecars to generated_predictions/.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

ROOT = Path("/home/minhtt/Gmmamba_ours")
MANIFEST_PATH = ROOT / "reports/analyses/candidate_a_manifest.yaml"
OUTPUT_ROOT = ROOT / "reports/analyses/candidate_a/generated_predictions"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# Add project paths
GMMAMBA_ROOT = ROOT / "GMMamba/GMMamba"
MAMBAMIL_ROOT = ROOT / "MambaMIL/MambaMIL"
sys.path.insert(0, str(MAMBAMIL_ROOT))
sys.path.insert(0, str(GMMAMBA_ROOT))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_gmmamba_components():
    """Load GMMamba model components."""
    from datasets.pre_input_data import grouping  # type: ignore
    from datasets.toloda_datasets import h5file_Dataset  # type: ignore
    from utils.createmode import create_model  # type: ignore
    return grouping, h5file_Dataset, create_model


def select_feature_path(row: pd.Series, feature_dir: Path) -> Path:
    """Find the .h5 feature file for a slide."""
    slide_id = str(row["slide_id"])
    candidates = [
        feature_dir / f"{slide_id}.h5",
        feature_dir / f"{slide_id}.svs.h5",
    ]
    for c in candidates:
        if c.exists():
            return c
    # Glob fallback
    matches = list(feature_dir.glob(f"{slide_id}*"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No feature file for slide {slide_id} in {feature_dir}")


def make_inner_args(config: dict, feature_dim: int, split_csv: str, feature_dir: str):
    """Build a SimpleNamespace mimicking the training args."""
    from types import SimpleNamespace
    return SimpleNamespace(
        in_chans=feature_dim,
        embed_dim=512,
        num_subbags=int(config.get("num_subbags", 10)),
        mask_ratio=float(config.get("mask_ratio", 0.3)),
        n_classes=int(config.get("n_classes", 2)),
        num_layers=1,
        mambamil_layer=1,
        mambamil_type="BiMamba",
        drop_out=0.25,
        epoch=int(config.get("epoch", 100)),
        seed=int(config.get("seed", 42)),
        save_dir=str(config.get("output_dir", "")),
        attn="normal",
        h5=feature_dir,
        csv=split_csv,
        flod=str(config.get("fold", "0")),
        arch=str(config.get("dataset", "TCGA-ESCA")),
        cls=True,
        num_msg=1,
        ape=True,
    )


def infer_split(frame: pd.DataFrame, split_name: str, entry: dict,
                feature_dir: Path, grouping_obj, basedmodel, classifymodel,
                memory, super_token_model, device: torch.device) -> list[dict]:
    """Run GMMamba inference on a split."""
    rows = []
    with torch.no_grad():
        for _, row in frame.iterrows():
            h5_path = select_feature_path(row, feature_dir)
            with h5py.File(h5_path, "r") as hf:
                features = torch.from_numpy(hf["features"][:]).float().to(device)
                coords = torch.from_numpy(hf["coords"][:]).to(device)

            feat_groups = grouping_obj.coords_grouping(coords, features)
            for fg in feat_groups:
                h = basedmodel(fg, first=True)
                memory.msg_states.append(h)
            x = torch.stack(memory.msg_states, dim=1).view(1, -1, 1, 512)
            sf = super_token_model.stoken_forward(x)
            res = classifymodel(sf)
            memory.clear_memory()

            prob = float(F.softmax(res["logits"], dim=1)[0, 1].detach().cpu())
            pred = int(prob >= 0.5)
            rows.append({
                "slide_id": row["slide_id"],
                "label": int(row["label"]),
                "prob": prob,
                "pred": pred,
                "fold": int(entry["fold"]),
                "split": split_name,
            })
    return rows


def compare_predictions(replay_df: pd.DataFrame, saved_path: Path, n_classes: int) -> dict:
    """Compare replayed test predictions against saved historical predictions."""
    saved_df = pd.read_csv(saved_path)
    # Align by slide_id
    replay_sorted = replay_df.sort_values("slide_id").reset_index(drop=True)

    if "slide_id" in saved_df.columns:
        saved_sorted = saved_df.sort_values("slide_id").reset_index(drop=True)
    else:
        saved_sorted = saved_df.reset_index(drop=True)

    # Find probability column in saved file
    prob_col = None
    for col_name in ["prob", "prob_1", "p_1"]:
        if col_name in saved_sorted.columns:
            prob_col = col_name
            break
    if prob_col is None:
        # If no named prob column, use last numeric column
        numeric_cols = saved_sorted.select_dtypes(include=[np.number]).columns.tolist()
        prob_col = numeric_cols[-1] if numeric_cols else None

    label_mismatches = 0
    pred_mismatches = 0
    prob_diffs = []

    for i in range(min(len(replay_sorted), len(saved_sorted))):
        if "label" in saved_sorted.columns:
            if int(replay_sorted.loc[i, "label"]) != int(saved_sorted.loc[i, "label"]):
                label_mismatches += 1
        if "pred" in saved_sorted.columns:
            if int(replay_sorted.loc[i, "pred"]) != int(saved_sorted.loc[i, "pred"]):
                pred_mismatches += 1
        elif "prediction" in saved_sorted.columns:
            if int(replay_sorted.loc[i, "pred"]) != int(saved_sorted.loc[i, "prediction"]):
                pred_mismatches += 1
        if prob_col:
            diff = abs(float(replay_sorted.loc[i, "prob"]) - float(saved_sorted.loc[i, prob_col]))
            prob_diffs.append(diff)

    max_diff = max(prob_diffs) if prob_diffs else 0.0
    mean_diff = float(np.mean(prob_diffs)) if prob_diffs else 0.0

    status = "READY"
    if label_mismatches > 0 or pred_mismatches > 0:
        status = "MISMATCH"
    elif max_diff > 1e-4 or mean_diff > 5e-5:
        status = "PROB_DRIFT"

    return {
        "status": status,
        "label_mismatches": label_mismatches,
        "prediction_mismatches": pred_mismatches,
        "max_probability_abs_diff": max_diff,
        "mean_probability_abs_diff": mean_diff,
        "replay_rows": len(replay_sorted),
        "saved_rows": len(saved_sorted),
    }


def export_entry(entry: dict) -> dict:
    """Export GMMamba validation predictions for a single manifest entry."""
    artifact_id = entry["artifact_id"]
    val_output = OUTPUT_ROOT / f"{artifact_id}.validation.csv"
    replay_output = OUTPUT_ROOT / f"{artifact_id}.replay_test.csv"
    provenance_path = OUTPUT_ROOT / f"{artifact_id}.provenance.json"

    print(f"  Processing {artifact_id}...")

    config = yaml.safe_load(Path(entry["config_path"]).read_text(encoding="utf-8"))
    feature_dir = Path(config["feature_dir"])
    if not feature_dir.exists():
        if "TCGA-Lung" in str(feature_dir):
            fallback_dir = ROOT / "data/TCGA-Lung/all_features"
            if fallback_dir.exists():
                print(f"      [WARN] feature_dir {feature_dir} not found. Using fallback {fallback_dir}")
                feature_dir = fallback_dir
    if not feature_dir.exists():
        raise FileNotFoundError(f"feature_dir missing: {feature_dir}")

    grouping_cls, _, create_model = load_gmmamba_components()

    split_csv = Path(entry["split_path"])
    sample_files = sorted(feature_dir.glob("*.h5"))
    with h5py.File(sample_files[0], "r") as handle:
        feature_dim = int(handle["features"].shape[-1])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inner_args = make_inner_args(config, feature_dim, str(split_csv), str(feature_dir))

    basedmodel, classifymodel, memory, super_token_model = create_model(inner_args)
    checkpoint = torch.load(entry["checkpoint_path"], map_location=device)
    basedmodel.load_state_dict(checkpoint["basedmodel"])
    super_token_model.load_state_dict(checkpoint["super_token_model"])
    classifymodel.load_state_dict(checkpoint["classifymodel"])
    basedmodel.eval()
    classifymodel.eval()
    super_token_model.eval()

    split_df = pd.read_csv(split_csv)
    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)

    grp = grouping_cls(int(config.get("num_subbags", 10)))

    val_rows = infer_split(val_df, "validation", entry, feature_dir, grp,
                           basedmodel, classifymodel, memory, super_token_model, device)
    test_rows = infer_split(test_df, "test", entry, feature_dir, grp,
                            basedmodel, classifymodel, memory, super_token_model, device)

    pd.DataFrame(val_rows).to_csv(val_output, index=False)
    pd.DataFrame(test_rows).to_csv(replay_output, index=False)

    # Compare replay with saved test predictions
    replay_df = pd.DataFrame(test_rows)
    replay_result = compare_predictions(replay_df, Path(entry["test_prediction_path"]), n_classes=2)

    provenance = {
        "artifact_id": artifact_id,
        "protocol_id": entry["protocol_id"],
        "method": entry["method"],
        "fold": entry["fold"],
        "checkpoint_path": entry["checkpoint_path"],
        "checkpoint_sha256": sha256_file(Path(entry["checkpoint_path"])),
        "split_sha256": sha256_file(split_csv),
        "validation_output_sha256": sha256_file(val_output),
        "replay_output_sha256": sha256_file(replay_output),
        "saved_test_sha256": sha256_file(Path(entry["test_prediction_path"])),
        "replay_result": replay_result,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "env": "gmmamba",
    }
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"    Replay status: {replay_result['status']}")
    print(f"    label_mismatches={replay_result['label_mismatches']}, "
          f"pred_mismatches={replay_result['prediction_mismatches']}, "
          f"max_diff={replay_result['max_probability_abs_diff']:.6f}")
    return provenance


def main():
    manifest = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
    gmmamba_entries = [
        e for e in manifest["entries"]
        if e["method"] == "GMMamba" and e["availability"] == "available"
    ]
    print(f"Found {len(gmmamba_entries)} available GMMamba entries to export")

    results = []
    for entry in gmmamba_entries:
        artifact_id = entry["artifact_id"]
        val_output = OUTPUT_ROOT / f"{artifact_id}.validation.csv"
        replay_output = OUTPUT_ROOT / f"{artifact_id}.replay_test.csv"
        provenance_path = OUTPUT_ROOT / f"{artifact_id}.provenance.json"

        if val_output.exists() and replay_output.exists() and provenance_path.exists():
            try:
                prov_data = json.loads(provenance_path.read_text(encoding="utf-8"))
                if prov_data.get("replay_result", {}).get("status") == "READY":
                    print(f"  Skipping {artifact_id} (already READY)")
                    results.append(prov_data)
                    continue
            except Exception:
                pass

        try:
            prov = export_entry(entry)
            results.append(prov)
        except Exception as exc:
            print(f"  ERROR for {entry['artifact_id']}: {exc}")
            results.append({"artifact_id": entry["artifact_id"], "error": str(exc)})

    # Summary
    ready = sum(1 for r in results if r.get("replay_result", {}).get("status") == "READY")
    failed = len(results) - ready
    print(f"\nDone: {ready} READY, {failed} failed/error out of {len(results)} total")


if __name__ == "__main__":
    main()
