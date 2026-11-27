#!/usr/bin/env python3
"""Separate hash-checked validation or authorized test inference for Candidate E."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import pandas as pd
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from train_candidate_e_fold import (
    AttrArgs,
    ContractError,
    ModelBundle,
    atomic_write_json,
    build_prediction_frame,
    calculate_metrics,
    derive_patient_id,
    feature_source_hash,
    git_provenance,
    infer_loader,
    load_checkpoint,
    make_model_args,
    sha256_file,
    sha256_json,
    utc_now,
    verify_feature_manifest,
)
ROOT = HERE.parent


def load_structured(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml
        except ImportError as error:
            raise ContractError(f"{path} is not JSON and PyYAML is unavailable") from error
        value = yaml.safe_load(text)
    if not isinstance(value, dict):
        raise ContractError(f"{path} must contain a mapping")
    return value


def require_test_authorization(
    checkpoint_config: Mapping[str, Any],
    registry_path: Path | None,
    authorization_path: Path | None,
) -> dict[str, Any]:
    if checkpoint_config.get("stage") != "full_confirmatory":
        raise ContractError("Test inference requires a full_confirmatory training checkpoint")
    if registry_path is None or authorization_path is None:
        raise ContractError("Test inference requires --registry and --authorization-config")
    registry = load_structured(registry_path)
    authorization = load_structured(authorization_path)
    if authorization.get("stage") != "full_confirmatory" or authorization.get("test_authorized") is not True:
        raise ContractError("Authorization config must set stage=full_confirmatory and test_authorized=true")
    if registry.get("stage") != "full_confirmatory" or registry.get("test_authorized") is not True:
        raise ContractError("Registry must set top-level stage=full_confirmatory and test_authorized=true")
    for key in ("dataset", "fold", "seed", "variant", "protocol_id", "run_id"):
        expected = checkpoint_config.get(key)
        observed = authorization.get(key)
        if observed != expected:
            raise ContractError(f"Authorization {key} mismatch: expected {expected!r}, got {observed!r}")
    return {
        "registry": str(registry_path),
        "registry_sha256": sha256_file(registry_path),
        "authorization_config": str(authorization_path),
        "authorization_sha256": sha256_file(authorization_path),
        "registry_stage": "full_confirmatory",
    }


def verify_checkpoint_hashes(
    checkpoint: Mapping[str, Any],
    split_csv: Path,
    feature_dir: Path,
    feature_manifest: Path | None,
    split_name: str = "val",
) -> dict[str, Any]:
    config = checkpoint["resolved_config"]
    hashes = checkpoint["hashes"]
    if sha256_json(config) != hashes.get("config_sha256"):
        raise ContractError("Checkpoint config hash mismatch")
    expected_split_hash = hashes.get("source_split_sha256") if split_name == "test" else hashes.get("split_sha256")
    if sha256_file(split_csv) != expected_split_hash:
        raise ContractError("Split hash mismatch")
    if feature_manifest is None:
        raise ContractError("A strong feature manifest is mandatory")
    current_feature_hash, current_mode = feature_source_hash(feature_dir, feature_manifest)
    if current_feature_hash != hashes.get("feature_sha256") or current_mode != hashes.get("feature_hash_mode"):
        raise ContractError("Feature provenance hash mismatch")
    root = git_provenance(ROOT)
    method = git_provenance(HERE, include_untracked_python=True)
    comparisons = {
        "root_commit": root["commit"],
        "root_sha256": root["snapshot_sha256"],
        "method_commit": method["commit"],
        "method_sha256": method["snapshot_sha256"],
    }
    for key, observed in comparisons.items():
        if hashes.get(key) != observed:
            raise ContractError(f"Current source does not match checkpoint: {key}")
    return dict(hashes)


def validate_selected_checkpoint(checkpoint: Mapping[str, Any], checkpoint_path: Path) -> None:
    if checkpoint.get("selection_status") != "selected" or checkpoint.get("best_record") is None:
        raise ContractError("Predictor accepts only a selected best checkpoint")
    if checkpoint_path.name != "best.ckpt":
        raise ContractError("Predictor requires the frozen best.ckpt path")


def recover_test_transaction(
    *,
    output: Path,
    metrics_output: Path,
    staged_predictions: Path,
    staged_metrics: Path,
    access_audit_path: Path,
    transaction_dir: Path,
    transaction_id: str,
    checkpoint_sha: str,
    accessed_at: str | None,
    authorization_record: Mapping[str, Any] | None,
) -> bool:
    prediction_available = output.is_file() or staged_predictions.is_file()
    metrics_available = metrics_output.is_file() or staged_metrics.is_file()
    if prediction_available and metrics_available:
        if not output.is_file():
            os.replace(staged_predictions, output)
        if not metrics_output.is_file():
            os.replace(staged_metrics, metrics_output)
        atomic_write_json(
            access_audit_path,
            {
                "status": "SEALED", "transaction_id": transaction_id,
                "test_accessed_at": accessed_at, "checkpoint_sha256": checkpoint_sha,
                "output": str(output), "output_sha256": sha256_file(output),
                "metrics_output": str(metrics_output), "metrics_sha256": sha256_file(metrics_output),
                "authorization": dict(authorization_record) if authorization_record else None,
            },
        )
        shutil.rmtree(transaction_dir, ignore_errors=True)
        return True
    if output.exists() or metrics_output.exists():
        raise ContractError("Partial final test output lacks a recoverable counterpart")
    staged_predictions.unlink(missing_ok=True)
    staged_metrics.unlink(missing_ok=True)
    return False


def materialize_inference_csv(
    split_csv: Path,
    output_csv: Path,
    split_name: str,
) -> pd.DataFrame:
    source = pd.read_csv(split_csv)
    required = {"split", "slide_id", "label"}
    missing = required.difference(source.columns)
    if missing:
        raise ContractError(f"Split CSV missing columns: {sorted(missing)}")
    selected = source[source["split"] == split_name].copy().reset_index(drop=True)
    if selected.empty:
        raise ContractError(f"No {split_name} rows in split CSV")
    selected["slide_stem"] = selected.apply(
        lambda row: Path(str(row["path"])).name.removesuffix(".h5")
        if "path" in row and not pd.isna(row.get("path")) and str(row.get("path")).strip()
        else str(row["slide_id"]).removesuffix(".h5"),
        axis=1,
    )
    patient_values = []
    for _, row in selected.iterrows():
        patient_id, _ = derive_patient_id(row["slide_id"], row.get("patient_id"))
        patient_values.append(patient_id)
    selected["patient_id_resolved"] = patient_values
    frame = pd.DataFrame({split_name: selected["slide_stem"], f"{split_name}_label": selected["label"].astype(int)})
    frame.to_csv(output_csv, index=False)
    return selected


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--split-csv", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--feature-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics-output", type=Path)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--authorization-config", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    checkpoint_path = args.checkpoint.resolve()
    split_csv = args.split_csv.resolve()
    feature_dir = args.feature_dir.resolve()
    output = args.output.resolve()
    metrics_output = args.metrics_output.resolve() if args.metrics_output else output.with_name(
        "test_metrics.json" if args.split == "test" else "val_metrics.json"
    )
    if not checkpoint_path.is_file() or not split_csv.is_file() or not feature_dir.is_dir():
        raise FileNotFoundError("Checkpoint, split CSV, or feature directory is missing")
    access_audit_path = output.with_name("test_access_audit.json")
    transaction_dir = output.with_name(f".{output.name}.transaction")
    staged_predictions = transaction_dir / "predictions.csv"
    staged_metrics = transaction_dir / "metrics.json"
    transaction_manifest = transaction_dir / "transaction.json"
    if args.split != "test" and (output.exists() or metrics_output.exists()):
        raise ContractError("Validation output already exists")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ContractError("The current create_model implementation requires CUDA")
    if device.index is not None:
        torch.cuda.set_device(device.index)
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    validate_selected_checkpoint(checkpoint, checkpoint_path)
    config = checkpoint["resolved_config"]
    if str(feature_dir) != config.get("feature_dir"):
        raise ContractError("Inference feature path does not match the frozen training config")
    if args.split == "val" and str(split_csv) != config.get("split_csv"):
        raise ContractError("Validation split path does not match the frozen training config")
    manifest = args.feature_manifest.resolve()
    expected_manifest = config.get("feature_manifest")
    if str(manifest) != expected_manifest:
        raise ContractError("Feature manifest path mismatch")
    hashes = verify_checkpoint_hashes(checkpoint, split_csv, feature_dir, manifest, args.split)
    checkpoint_sha = sha256_file(checkpoint_path)

    authorization_record: dict[str, Any] | None = None
    accessed_at: str | None = None
    transaction_id = sha256_json(
        {
            "checkpoint_sha256": checkpoint_sha,
            "config_sha256": hashes["config_sha256"],
            "split": args.split,
            "output": str(output),
            "metrics_output": str(metrics_output),
        }
    )
    if args.split == "test":
        authorization_record = require_test_authorization(
            config,
            args.registry.resolve() if args.registry else None,
            args.authorization_config.resolve() if args.authorization_config else None,
        )
        if access_audit_path.is_file():
            audit = load_structured(access_audit_path)
            if audit.get("transaction_id") != transaction_id:
                raise ContractError("Existing test transaction belongs to another checkpoint/config")
            if audit.get("status") == "SEALED":
                if output.is_file() and metrics_output.is_file():
                    return 0
                raise ContractError("Sealed test output is incomplete")
            accessed_at = audit.get("test_accessed_at")
        if transaction_manifest.is_file():
            transaction = load_structured(transaction_manifest)
            if transaction.get("transaction_id") != transaction_id:
                raise ContractError("Staged test transaction mismatch")
        if recover_test_transaction(
            output=output, metrics_output=metrics_output,
            staged_predictions=staged_predictions, staged_metrics=staged_metrics,
            access_audit_path=access_audit_path, transaction_dir=transaction_dir,
            transaction_id=transaction_id, checkpoint_sha=checkpoint_sha,
            accessed_at=accessed_at, authorization_record=authorization_record,
        ):
            return 0
        accessed_at = accessed_at or utc_now()
        transaction_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            transaction_manifest,
            {"transaction_id": transaction_id, "status": "ACCESSING", "checkpoint_sha256": checkpoint_sha},
        )
        atomic_write_json(
            access_audit_path,
            {
                "status": "ACCESSING", "transaction_id": transaction_id,
                "test_accessed_at": accessed_at, "checkpoint_sha256": checkpoint_sha,
                "output": str(output), "authorization": authorization_record,
            },
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_parent = transaction_dir if args.split == "test" else output.parent
    temporary_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="candidate-e-infer-", dir=str(temporary_parent)) as temporary_directory:
        inference_csv = Path(temporary_directory) / "inference.csv"
        selected = materialize_inference_csv(split_csv, inference_csv, args.split)
        verify_feature_manifest(feature_dir, manifest, selected["slide_stem"].astype(str).tolist())
        sample_path = feature_dir / f"{selected.iloc[0]['slide_stem']}.h5"
        with h5py.File(sample_path, "r") as handle:
            feature_dim = int(handle["features"].shape[-1])
        if feature_dim != int(config["feature_dim"]):
            raise ContractError("Feature dimension mismatch")
        from datasets.toloda_datasets import h5file_Dataset
        from utils.createmode import create_model

        model_args = make_model_args(config, feature_dim, inference_csv)
        basedmodel, classifymodel, memory, super_token_model = create_model(model_args)
        bundle = ModelBundle(
            basedmodel=basedmodel.to(device), classifymodel=classifymodel.to(device),
            memory=memory, super_token_model=super_token_model.to(device),
        )
        try:
            bundle.basedmodel.load_state_dict(checkpoint["basedmodel"])
            bundle.super_token_model.load_state_dict(checkpoint["super_token_model"])
            bundle.classifymodel.load_state_dict(checkpoint["classifymodel"])
            dataset = h5file_Dataset(str(inference_csv), str(feature_dir), args.split)
            loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True)
            split_frame = selected.copy()
            split_frame["split"] = args.split
            frame, metrics = infer_loader(bundle, loader, split_frame, args.split, config, hashes, device, checkpoint_sha)
        finally:
            memory.clear_memory()

    frame = build_prediction_frame(frame.to_dict("records"), int(config["n_classes"]))
    payload = {
        "run_id": config["run_id"], "dataset": config["dataset"],
        "protocol_id": config["protocol_id"], "fold": config["fold"],
        "seed": config["seed"], "variant": config["variant"], "split": args.split,
        "metrics": metrics, "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha, "hashes": hashes,
        "authorization": authorization_record, "test_accessed_at": accessed_at,
        "created_at": utc_now(),
    }
    destination_predictions = staged_predictions if args.split == "test" else output
    destination_metrics = staged_metrics if args.split == "test" else metrics_output
    temporary_output = destination_predictions.with_name(f".{destination_predictions.name}.tmp")
    frame.to_csv(temporary_output, index=False)
    os.replace(temporary_output, destination_predictions)
    atomic_write_json(destination_metrics, payload)
    if args.split == "test":
        atomic_write_json(transaction_manifest, {"transaction_id": transaction_id, "status": "STAGED"})
        os.replace(staged_predictions, output)
        os.replace(staged_metrics, metrics_output)
        atomic_write_json(
            access_audit_path,
            {
                "status": "SEALED", "transaction_id": transaction_id,
                "test_accessed_at": accessed_at, "checkpoint_sha256": checkpoint_sha,
                "output": str(output), "output_sha256": sha256_file(output),
                "metrics_output": str(metrics_output), "metrics_sha256": sha256_file(metrics_output),
                "authorization": authorization_record,
            },
        )
        shutil.rmtree(transaction_dir, ignore_errors=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
