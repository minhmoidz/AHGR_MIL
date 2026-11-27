#!/usr/bin/env python3
"""Validation-only Candidate E fold trainer with immutable provenance."""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import platform
import random
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from models.calibration_loss import CandidateELoss
from models.focal_loss import FocalLoss


VARIANTS: dict[str, dict[str, float]] = {
    "CE": {"label_smoothing": 0.0, "lambda_ent": 0.0, "lambda_margin": 0.0},
    "LS": {"label_smoothing": 0.05, "lambda_ent": 0.0, "lambda_margin": 0.0},
    "ENT": {"label_smoothing": 0.0, "lambda_ent": 0.10, "lambda_margin": 0.0},
    "MARGIN": {"label_smoothing": 0.0, "lambda_ent": 0.0, "lambda_margin": 1.0},
    "FULL": {"label_smoothing": 0.05, "lambda_ent": 0.10, "lambda_margin": 1.0},
    "LS_ENT": {"label_smoothing": 0.05, "lambda_ent": 0.10, "lambda_margin": 0.0},
    "LS_MARGIN": {"label_smoothing": 0.05, "lambda_ent": 0.0, "lambda_margin": 1.0},
    "ENT_MARGIN": {"label_smoothing": 0.0, "lambda_ent": 0.10, "lambda_margin": 1.0},
}
PREDICTION_BASE_COLUMNS = [
    "run_id", "dataset", "protocol_id", "fold", "seed", "variant", "split",
    "slide_id", "patient_id", "label", "pred",
]
MODEL_STATE_KEYS = ("basedmodel", "super_token_model", "classifymodel")
CHECKPOINT_REQUIRED_KEYS = {
    *MODEL_STATE_KEYS,
    "optimizer", "scheduler", "epoch", "best_record", "selection_status",
    "rng_states", "dataloader_generator_state", "history",
    "resolved_config", "hashes",
}
FEATURE_MANIFEST_FORMAT = "candidate-e-h5-sha256-v1"
TCGA_PATIENT_RE = re.compile(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})(?:-|$)", re.IGNORECASE)


class ContractError(RuntimeError):
    """Raised when an immutable run contract is violated."""


@dataclass
class ModelBundle:
    basedmodel: torch.nn.Module
    classifymodel: torch.nn.Module
    memory: Any
    super_token_model: torch.nn.Module

    def modules(self) -> tuple[torch.nn.Module, ...]:
        return self.basedmodel, self.super_token_model, self.classifymodel


class AttrArgs:
    def __init__(self, **values: Any) -> None:
        self.__dict__.update(values)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: os.PathLike[str] | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def _atomic_replace(path: Path, writer: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    temporary_path = Path(temporary)
    try:
        writer(temporary_path)
        with open(temporary_path, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary_path.unlink(missing_ok=True)


def atomic_write_text(path: os.PathLike[str] | str, text: str) -> None:
    destination = Path(path)
    _atomic_replace(destination, lambda temporary: temporary.write_text(text, encoding="utf-8"))


def atomic_write_json(path: os.PathLike[str] | str, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def atomic_torch_save(path: os.PathLike[str] | str, value: Any) -> None:
    destination = Path(path)
    _atomic_replace(destination, lambda temporary: torch.save(value, temporary))


def load_checkpoint(path: os.PathLike[str] | str, map_location: Any = "cpu") -> dict[str, Any]:
    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=map_location)
    if not isinstance(checkpoint, dict):
        raise ContractError("Checkpoint is not a mapping")
    missing = CHECKPOINT_REQUIRED_KEYS.difference(checkpoint)
    if missing:
        raise ContractError(f"Checkpoint is missing keys: {sorted(missing)}")
    return checkpoint


def _git(repo: Path, *arguments: str) -> str:
    process = subprocess.run(
        ["git", "-C", str(repo), *arguments],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return process.stdout.strip()


def git_provenance(repo: Path, include_untracked_python: bool = False) -> dict[str, str]:
    commit = _git(repo, "rev-parse", "HEAD") or "UNAVAILABLE"
    diff = _git(repo, "diff", "--binary", "HEAD", "--", ".")
    payload = bytearray(commit.encode("utf-8") + b"\0" + diff.encode("utf-8"))
    if include_untracked_python:
        names = _git(repo, "ls-files", "--others", "--exclude-standard", "--", "*.py").splitlines()
        for name in sorted(n for n in names if "__pycache__" not in n):
            path = repo / name
            if path.is_file():
                payload.extend(name.encode("utf-8") + b"\0")
                payload.extend(path.read_bytes())
    return {"commit": commit, "snapshot_sha256": sha256_bytes(bytes(payload))}


def generate_feature_manifest(
    feature_dir: Path,
    output_path: Path,
    required_stems: Iterable[str] | None = None,
) -> dict[str, Any]:
    feature_dir = feature_dir.resolve()
    if not feature_dir.is_dir():
        raise FileNotFoundError(feature_dir)
    if required_stems is None:
        paths = sorted(feature_dir.glob("*.h5"))
    else:
        paths = [feature_dir / f"{stem}.h5" for stem in sorted(set(required_stems))]
    if not paths:
        raise FileNotFoundError(f"No H5 feature files selected in {feature_dir}")
    records: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        records.append(
            {
                "path": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    payload = {
        "format": FEATURE_MANIFEST_FORMAT,
        "feature_dir": str(feature_dir),
        "files": records,
    }
    atomic_write_json(output_path, payload)
    return payload


def verify_feature_manifest(
    feature_dir: Path,
    manifest: Path,
    required_stems: Iterable[str] | None = None,
) -> dict[str, Any]:
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"Invalid feature manifest: {manifest}") from error
    if not isinstance(payload, dict) or payload.get("format") != FEATURE_MANIFEST_FORMAT:
        raise ContractError(f"Feature manifest format must be {FEATURE_MANIFEST_FORMAT}")
    if str(feature_dir.resolve()) != payload.get("feature_dir"):
        raise ContractError("Feature manifest directory mismatch")
    files = payload.get("files")
    if not isinstance(files, list) or not files:
        raise ContractError("Feature manifest must contain nonempty files")
    seen: set[str] = set()
    for record in files:
        if not isinstance(record, dict):
            raise ContractError("Feature manifest file entries must be mappings")
        name = record.get("path")
        expected_sha = record.get("sha256")
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".h5"):
            raise ContractError(f"Unsafe feature manifest path: {name!r}")
        if name in seen:
            raise ContractError(f"Duplicate feature manifest path: {name}")
        seen.add(name)
        path = feature_dir / name
        if not path.is_file():
            raise ContractError(f"Feature manifest file missing: {path}")
        if path.stat().st_size != record.get("size_bytes"):
            raise ContractError(f"Feature size mismatch: {name}")
        if not isinstance(expected_sha, str) or sha256_file(path) != expected_sha.lower():
            raise ContractError(f"Feature content hash mismatch: {name}")
    if required_stems is not None:
        required_names = {f"{stem}.h5" for stem in required_stems}
        missing = sorted(required_names.difference(seen))
        if missing:
            raise ContractError(f"Feature manifest omits required H5 files: {missing[:5]}")
    return payload


def feature_source_hash(
    feature_dir: Path,
    manifest: Path | None = None,
    required_stems: Iterable[str] | None = None,
) -> tuple[str, str]:
    if manifest is None:
        raise ContractError("A strong --feature-manifest is mandatory")
    verify_feature_manifest(feature_dir, manifest, required_stems)
    return sha256_file(manifest), FEATURE_MANIFEST_FORMAT


def derive_patient_id(slide_id: str, provided: Any = None) -> tuple[str, bool]:
    if provided is not None and not pd.isna(provided) and str(provided).strip():
        return str(provided).strip(), False
    match = TCGA_PATIENT_RE.match(str(slide_id).strip())
    if match:
        return match.group(1).upper(), False
    return str(slide_id), True


def _slide_stem(row: pd.Series) -> str:
    path_value = row.get("path")
    if path_value is not None and not pd.isna(path_value) and str(path_value).strip():
        return Path(str(path_value)).name.removesuffix(".h5")
    return str(row["slide_id"]).removesuffix(".h5")


def convert_long_split_to_gmmamba(
    split_csv: os.PathLike[str] | str,
    output_csv: os.PathLike[str] | str,
) -> tuple[pd.DataFrame, dict[str, int], bool]:
    source = pd.read_csv(split_csv)
    required = {"split", "slide_id", "label"}
    missing = required.difference(source.columns)
    if missing:
        raise ContractError(f"Split CSV missing columns: {sorted(missing)}")
    observed_splits = set(source["split"].astype(str).str.strip().str.lower().unique())
    if observed_splits != {"train", "val"}:
        raise ContractError("Trainer input must be a pre-redacted CSV containing only train and val rows")
    source = source.copy()
    source["split"] = source["split"].astype(str).str.strip().str.lower()
    source["slide_stem"] = source.apply(_slide_stem, axis=1)
    if source["slide_stem"].duplicated().any():
        duplicates = source.loc[source["slide_stem"].duplicated(), "slide_stem"].tolist()
        raise ContractError(f"Duplicate slide stems in train/val split: {duplicates[:5]}")
    patient_values: list[str] = []
    fallbacks: list[bool] = []
    for _, row in source.iterrows():
        patient_id, fallback = derive_patient_id(row["slide_id"], row.get("patient_id"))
        patient_values.append(patient_id)
        fallbacks.append(fallback)
    source["patient_id_resolved"] = patient_values
    source["patient_id_fallback"] = fallbacks

    subsets = {name: source[source["split"] == name].reset_index(drop=True) for name in ("train", "val")}
    width = max(len(frame) for frame in subsets.values())
    converted = pd.DataFrame(index=range(width))
    for name, frame in subsets.items():
        converted[name] = pd.Series(frame["slide_stem"].values)
        converted[f"{name}_label"] = pd.Series(frame["label"].astype(int).values)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    converted.to_csv(output_csv, index=False)
    counts = {name: len(frame) for name, frame in subsets.items()}
    return source.reset_index(drop=True), counts, bool(any(fallbacks))


def prediction_columns(n_classes: int) -> list[str]:
    return (
        PREDICTION_BASE_COLUMNS
        + [f"logit_{index}" for index in range(n_classes)]
        + [f"prob_{index}" for index in range(n_classes)]
        + ["checkpoint_sha256", "split_sha256", "config_sha256"]
    )


def build_prediction_frame(rows: Sequence[Mapping[str, Any]], n_classes: int) -> pd.DataFrame:
    columns = prediction_columns(n_classes)
    frame = pd.DataFrame(rows)
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ContractError(f"Prediction rows missing columns: {missing}")
    return frame.loc[:, columns]


def calculate_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[0] != labels.shape[0]:
        raise ContractError("Invalid probability matrix")
    if not np.isfinite(probabilities).all():
        raise FloatingPointError("Non-finite validation probabilities")
    probabilities = np.clip(probabilities, 1e-12, 1.0)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    n_classes = probabilities.shape[1]
    predictions = probabilities.argmax(axis=1)
    one_hot = np.eye(n_classes, dtype=float)[labels]
    brier = (
        float(np.mean((probabilities[:, 1] - labels) ** 2))
        if n_classes == 2
        else float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
    )
    metrics = {
        "nll": float(log_loss(labels, probabilities, labels=list(range(n_classes)))),
        "brier": brier,
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
    }
    try:
        if n_classes == 2:
            if len(np.unique(labels)) != 2:
                raise ContractError("AUROC/AUPRC require both binary classes")
            metrics["auroc"] = float(roc_auc_score(labels, probabilities[:, 1]))
            metrics["auprc"] = float(average_precision_score(labels, probabilities[:, 1]))
        else:
            binary = label_binarize(labels, classes=list(range(n_classes)))
            if binary.ndim != 2 or (binary.sum(axis=0) == 0).any():
                raise ContractError("AUROC/AUPRC require every configured class")
            metrics["auroc"] = float(roc_auc_score(binary, probabilities, average="macro", multi_class="ovr"))
            metrics["auprc"] = float(average_precision_score(binary, probabilities, average="macro"))
    except ValueError as error:
        raise ContractError("AUROC/AUPRC are undefined for these labels") from error
    if not all(math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError("Metric computation produced a non-finite value")
    return metrics


def make_candidate_loss(variant: str, threshold: float = 0.95) -> torch.nn.Module:
    if variant == "FOCAL":
        return FocalLoss(alpha=0.25, gamma=2.0)
    values = VARIANTS[variant]
    signature = inspect.signature(CandidateELoss.__init__)
    candidates = {
        **values,
        "max_confidence_threshold": threshold,
        "confidence_threshold": threshold,
        "tau": threshold,
    }
    kwargs = {key: value for key, value in candidates.items() if key in signature.parameters}
    return CandidateELoss(**kwargs)


def extract_total_loss(result: Any) -> tuple[torch.Tensor, dict[str, float]]:
    if torch.is_tensor(result):
        return result, {"total_loss": float(result.detach().cpu())}
    if isinstance(result, Mapping):
        for key in ("total_loss", "loss", "total"):
            value = result.get(key)
            if torch.is_tensor(value):
                scalars = {
                    str(name): float(item.detach().cpu())
                    for name, item in result.items()
                    if torch.is_tensor(item) and item.numel() == 1
                }
                return value, scalars
    if isinstance(result, (tuple, list)) and result and torch.is_tensor(result[0]):
        return result[0], {"total_loss": float(result[0].detach().cpu())}
    raise ContractError("CandidateELoss must return a tensor or a mapping containing total_loss")


def resolve_device(specification: str) -> torch.device:
    device = torch.device(specification)
    if device.type != "cuda":
        raise ContractError("The current create_model implementation requires a CUDA device")
    if not torch.cuda.is_available():
        raise ContractError("CUDA is unavailable")
    if device.index is not None:
        torch.cuda.set_device(device.index)
    return device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def capture_rng_states() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_states(states: Mapping[str, Any]) -> None:
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if torch.cuda.is_available() and states.get("cuda"):
        torch.cuda.set_rng_state_all(states["cuda"])


def validate_resume_contract(
    checkpoint: Mapping[str, Any],
    resolved_config: Mapping[str, Any],
    hashes: Mapping[str, Any],
) -> None:
    if checkpoint.get("resolved_config") != dict(resolved_config):
        raise ContractError("Resume rejected: resolved config mismatch")
    stored_hashes = checkpoint.get("hashes", {})
    for key in (
        "root_commit", "root_sha256", "method_commit", "method_sha256",
        "split_sha256", "source_split_sha256", "config_sha256", "feature_sha256",
        "feature_hash_mode",
    ):
        if stored_hashes.get(key) != hashes.get(key):
            raise ContractError(f"Resume rejected: {key} mismatch")


def _feature_groups(coords: torch.Tensor, data: torch.Tensor, data_path: str, count: int, device: torch.device) -> list[torch.Tensor]:
    cache = Path(f"{data_path}_{count}.pkl")
    if cache.is_file():
        try:
            import joblib
            cached = joblib.load(cache)
            groups = cached.get("features_group", [])
            if groups:
                return [item.to(device) for item in groups]
        except Exception:
            pass
    from datasets.pre_input_data import grouping

    return grouping(count).coords_grouping(coords, data)


def forward_slide(bundle: ModelBundle, coords: torch.Tensor, data: torch.Tensor, data_path: str, num_subbags: int, device: torch.device) -> dict[str, torch.Tensor]:
    coords = coords.to(device)
    data = data.to(device)
    try:
        groups = _feature_groups(coords, data, data_path, num_subbags, device)
        embeddings = [bundle.basedmodel(item, first=True) for item in groups]
        if not embeddings:
            raise ContractError(f"No groups generated for {data_path}")
        joined = torch.cat(embeddings, dim=1)
        for index in range(joined.shape[1]):
            bundle.memory.msg_states.append(joined[:, index:index + 1, :])
        message = torch.stack(bundle.memory.msg_states, dim=1).view(1, -1, 1, 512)
        super_features = bundle.super_token_model.stoken_forward(message)
        return bundle.classifymodel(super_features)
    finally:
        bundle.memory.clear_memory()


def _metadata_by_stem(split_frame: pd.DataFrame, split_name: str) -> dict[str, dict[str, Any]]:
    selected = split_frame[split_frame["split"] == split_name]
    return {
        str(row["slide_stem"]): {
            "slide_id": str(row["slide_id"]),
            "patient_id": str(row["patient_id_resolved"]),
            "label": int(row["label"]),
        }
        for _, row in selected.iterrows()
    }


def infer_loader(
    bundle: ModelBundle,
    loader: DataLoader,
    split_frame: pd.DataFrame,
    split_name: str,
    run_context: Mapping[str, Any],
    hashes: Mapping[str, str],
    device: torch.device,
    checkpoint_sha256: str,
) -> tuple[pd.DataFrame, dict[str, float]]:
    for module in bundle.modules():
        module.eval()
    metadata = _metadata_by_stem(split_frame, split_name)
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for coords, data, label, data_path in loader:
            path_text = str(data_path[0])
            stem = Path(path_text).name
            item = metadata.get(stem)
            if item is None:
                raise ContractError(f"No split metadata for {stem}")
            output = forward_slide(bundle, coords, data, path_text, int(run_context["num_subbags"]), device)
            logits = output["logits"].float()[0].detach().cpu().numpy()
            probabilities = torch.softmax(output["logits"].float(), dim=-1)[0].detach().cpu().numpy()
            prediction = int(np.argmax(probabilities))
            row = {
                "run_id": run_context["run_id"],
                "dataset": run_context["dataset"],
                "protocol_id": run_context["protocol_id"],
                "fold": run_context["fold"],
                "seed": run_context["seed"],
                "variant": run_context["variant"],
                "split": split_name,
                "slide_id": item["slide_id"],
                "patient_id": item["patient_id"],
                "label": int(label.item()),
                "pred": prediction,
                "checkpoint_sha256": checkpoint_sha256,
                "split_sha256": hashes["split_sha256"],
                "config_sha256": hashes["config_sha256"],
            }
            for index, value in enumerate(logits):
                row[f"logit_{index}"] = float(value)
            for index, value in enumerate(probabilities):
                row[f"prob_{index}"] = float(value)
            rows.append(row)
    frame = build_prediction_frame(rows, int(run_context["n_classes"]))
    probabilities = frame[[f"prob_{index}" for index in range(int(run_context["n_classes"]))]].to_numpy()
    metrics = calculate_metrics(frame["label"].to_numpy(), probabilities)
    return frame, metrics


def train_epoch(
    bundle: ModelBundle,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_subbags: int,
) -> dict[str, float]:
    for module in bundle.modules():
        module.train()
    losses: list[float] = []
    labels: list[int] = []
    probabilities: list[np.ndarray] = []
    for coords, data, label, data_path in loader:
        label = label.to(device).long()
        optimizer.zero_grad(set_to_none=True)
        output = forward_slide(bundle, coords, data, str(data_path[0]), num_subbags, device)
        loss, _ = extract_total_loss(criterion(output["logits"].float(), label))
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [parameter for module in bundle.modules() for parameter in module.parameters()],
            max_norm=1.0,
        )
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        labels.append(int(label.item()))
        probabilities.append(torch.softmax(output["logits"].float(), dim=-1)[0].detach().cpu().numpy())
    metrics = calculate_metrics(np.asarray(labels), np.stack(probabilities))
    metrics["loss"] = float(np.mean(losses))
    return metrics


def selection_key(record: Mapping[str, Any]) -> tuple[float, float, float, int]:
    return (
        float(record["val_nll"]),
        float(record["val_brier"]),
        -float(record["val_auroc"]),
        int(record["epoch"]),
    )


def is_feasible(record: Mapping[str, Any], baseline: Mapping[str, float] | None) -> bool:
    if baseline is None:
        return True
    return (
        math.isfinite(float(record["val_auroc"]))
        and math.isfinite(float(record["val_auprc"]))
        and float(record["val_auroc"]) >= float(baseline["auroc"]) - 0.01
        and float(record["val_auprc"]) >= float(baseline["auprc"]) - 0.01
    )


def load_baseline_metrics(path: Path, expected: Mapping[str, Any], hashes: Mapping[str, str]) -> dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    selected = payload.get("selected_metrics", payload.get("metrics", payload))
    baseline_config = payload.get("resolved_config")
    if not isinstance(baseline_config, Mapping):
        raise ContractError("Baseline metrics must include resolved_config")
    allowed_differences = {
        "run_id", "variant", "output_dir", "baseline_metrics", "loss", "feature_manifest",
    }
    relevant_keys = set(expected).difference(allowed_differences)
    for name in sorted(relevant_keys):
        if baseline_config.get(name) != expected.get(name):
            raise ContractError(f"Baseline metrics resolved_config.{name} mismatch")
    baseline_manifest = baseline_config.get("feature_manifest")
    if not isinstance(baseline_manifest, str) or not Path(baseline_manifest).is_file():
        raise ContractError("Baseline feature manifest is missing")
    if sha256_file(baseline_manifest) != hashes["feature_sha256"]:
        raise ContractError("Baseline feature manifest content mismatch")
    if baseline_config.get("variant") != "CE":
        raise ContractError("Baseline metrics must come from variant=CE")
    baseline_loss = baseline_config.get("loss")
    if baseline_loss != {**VARIANTS["CE"], "max_confidence_threshold": 0.95}:
        raise ContractError("Baseline metrics must come from true CE loss settings")
    provenance = payload.get("hashes", {})
    for name in (
        "root_commit", "root_sha256", "method_commit", "method_sha256",
        "split_sha256", "feature_sha256", "feature_hash_mode",
    ):
        if provenance.get(name) != hashes[name]:
            raise ContractError(f"Baseline metrics {name} mismatch")
    try:
        result = {"auroc": float(selected["auroc"]), "auprc": float(selected["auprc"])}
    except (KeyError, TypeError, ValueError) as error:
        raise ContractError("Baseline metrics missing AUROC/AUPRC") from error
    if not all(math.isfinite(value) for value in result.values()):
        raise ContractError("Baseline AUROC/AUPRC must be finite")
    return result


def make_model_args(config: Mapping[str, Any], feature_dim: int, gmmamba_csv: Path) -> AttrArgs:
    return AttrArgs(
        in_chans=feature_dim,
        embed_dim=512,
        num_subbags=config["num_subbags"],
        mask_ratio=config["mask_ratio"],
        n_classes=config["n_classes"],
        num_layers=1,
        mambamil_layer=1,
        mambamil_type="BiMamba",
        drop_out=config["dropout"],
        epoch=config["epochs"],
        seed=config["seed"],
        save_dir=config["output_dir"],
        attn="normal",
        h5=config["feature_dir"],
        csv=str(gmmamba_csv),
        flod=str(config["fold"]),
        arch=config["dataset"],
        cls=True,
        num_msg=1,
        ape=True,
    )


def make_checkpoint(
    bundle: ModelBundle,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    best_record: Mapping[str, Any] | None,
    resolved_config: Mapping[str, Any],
    hashes: Mapping[str, Any],
    selection_status: str,
    dataloader_generator: torch.Generator | None = None,
    history: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    return {
        "format_version": 2,
        "basedmodel": bundle.basedmodel.state_dict(),
        "super_token_model": bundle.super_token_model.state_dict(),
        "classifymodel": bundle.classifymodel.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": int(epoch),
        "best_record": dict(best_record) if best_record is not None else None,
        "selection_status": selection_status,
        "rng_states": capture_rng_states(),
        "dataloader_generator_state": (
            dataloader_generator.get_state() if dataloader_generator is not None else None
        ),
        "history": [dict(record) for record in history],
        "resolved_config": dict(resolved_config),
        "hashes": dict(hashes),
        "saved_at": utc_now(),
    }


def write_history(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    if not records:
        return
    columns = list(records[0].keys())
    temporary = path.with_name(f".{path.name}.tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(records)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_run_inventory(output_dir: Path) -> None:
    excluded = {"checksums.sha256", "manifest.tsv"}
    files = sorted(path for path in output_dir.iterdir() if path.is_file() and path.name not in excluded)
    manifest_lines = ["path\tsize_bytes\tsha256"]
    for path in files:
        manifest_lines.append(f"{path.name}\t{path.stat().st_size}\t{sha256_file(path)}")
    atomic_write_text(output_dir / "manifest.tsv", "\n".join(manifest_lines) + "\n")
    checksum_files = sorted(path for path in output_dir.iterdir() if path.is_file() and path.name != "checksums.sha256")
    atomic_write_text(
        output_dir / "checksums.sha256",
        "".join(f"{sha256_file(path)}  {path.name}\n" for path in checksum_files),
    )


def append_log(path: Path, message: str) -> None:
    line = f"{utc_now()} {message}"
    print(line, flush=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def prepare_output(output_dir: Path, resume: Path | None) -> None:
    if resume is None:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise ContractError("Output directory is nonempty; use explicit --resume with last.ckpt")
        output_dir.mkdir(parents=True, exist_ok=True)
        return
    if not output_dir.is_dir() or not any(output_dir.iterdir()):
        raise ContractError("Resume requires an existing nonempty output directory")
    if resume.resolve() != (output_dir / "last.ckpt").resolve():
        raise ContractError("Resume must point to the run's last.ckpt")


def environment_payload() -> dict[str, Any]:
    return {
        "created_at": utc_now(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "executable": sys.executable,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--protocol-id", required=True)
    parser.add_argument("--dataset", required=True, choices=("TCGA-ESCA", "TCGA-Lung"))
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--variant", required=True, choices=tuple(VARIANTS) + ("FOCAL",))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--stage", required=True, choices=("smoke", "proxy_a", "proxy_replication", "full_confirmatory"))
    parser.add_argument("--split-csv", type=Path, required=True)
    parser.add_argument("--source-split-sha256", required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--feature-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-metrics", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--n-classes", type=int, default=2)
    parser.add_argument("--num-subbags", type=int, default=10)
    parser.add_argument("--mask-ratio", type=float, default=0.3)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.resolve()
    resume_path = args.resume.resolve() if args.resume else None
    args._owns_output = False
    prepare_output(output_dir, resume_path)
    args._owns_output = True
    started = time.time()
    log_path = output_dir / "train.log"
    if resume_path is None:
        atomic_write_json(output_dir / "status.json", {"status": "RUNNING", "started_at": utc_now()})

    if args.fold not in range(5):
        raise ContractError("Fold must be in [0, 4]")
    if args.epochs < 1:
        raise ContractError("Epoch count must be positive")
    if args.variant == "CE" and args.baseline_metrics is not None:
        raise ContractError("CE baseline must not receive --baseline-metrics")
    if args.variant != "CE" and args.variant != "FOCAL" and args.baseline_metrics is None:
        raise ContractError("Candidate arms require --baseline-metrics")

    split_csv = args.split_csv.resolve()
    feature_dir = args.feature_dir.resolve()
    feature_manifest = args.feature_manifest.resolve()
    if not split_csv.is_file() or not feature_dir.is_dir() or not feature_manifest.is_file():
        raise FileNotFoundError("Redacted split CSV, feature directory, or feature manifest does not exist")
    if re.fullmatch(r"[0-9a-fA-F]{64}", args.source_split_sha256) is None:
        raise ContractError("--source-split-sha256 must be a SHA-256 digest")

    resolved_config = {
        "run_id": args.run_id,
        "protocol_id": args.protocol_id,
        "dataset": args.dataset,
        "fold": args.fold,
        "variant": args.variant,
        "seed": args.seed,
        "stage": args.stage,
        "split_csv": str(split_csv),
        "source_split_sha256": args.source_split_sha256.lower(),
        "feature_dir": str(feature_dir),
        "feature_manifest": str(feature_manifest),
        "output_dir": str(output_dir),
        "baseline_metrics": str(args.baseline_metrics.resolve()) if args.baseline_metrics else None,
        "epochs": args.epochs,
        "n_classes": args.n_classes,
        "num_subbags": args.num_subbags,
        "mask_ratio": args.mask_ratio,
        "dropout": args.dropout,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "min_learning_rate": args.min_learning_rate,
        "num_workers": args.num_workers,
        "device": args.device,
        "loss": {**VARIANTS.get(args.variant, {"focal": True}), "max_confidence_threshold": 0.95} if args.variant != "FOCAL" else {"focal_loss": True, "alpha": 0.25, "gamma": 2.0},
        "patient_id_policy": "provided_else_tcga_barcode_else_slide_id",
        "patient_id_fallback_used": False,
    }
    gmmamba_csv = output_dir / "gmmamba_split.csv"
    conversion_csv = output_dir / ".gmmamba_split.resume.tmp" if resume_path is not None else gmmamba_csv
    split_frame, counts, fallback_used = convert_long_split_to_gmmamba(split_csv, conversion_csv)
    resolved_config["patient_id_fallback_used"] = fallback_used
    resolved_config["split_counts"] = counts

    root_git = git_provenance(ROOT)
    method_git = git_provenance(HERE, include_untracked_python=True)
    feature_sha, feature_hash_mode = feature_source_hash(
        feature_dir, feature_manifest, split_frame["slide_stem"].astype(str).tolist()
    )
    hashes = {
        "root_commit": root_git["commit"],
        "root_sha256": root_git["snapshot_sha256"],
        "method_commit": method_git["commit"],
        "method_sha256": method_git["snapshot_sha256"],
        "split_sha256": sha256_file(split_csv),
        "source_split_sha256": args.source_split_sha256.lower(),
        "config_sha256": sha256_json(resolved_config),
        "feature_sha256": feature_sha,
        "feature_hash_mode": feature_hash_mode,
    }

    device = resolve_device(args.device)
    seed_everything(args.seed)
    validation_rows = split_frame[split_frame["split"] == "val"]
    sample_stem = str(split_frame.iloc[0]["slide_stem"])
    sample_path = feature_dir / f"{sample_stem}.h5"
    if not sample_path.is_file():
        raise FileNotFoundError(sample_path)
    with h5py.File(sample_path, "r") as handle:
        feature_dim = int(handle["features"].shape[-1])
    resolved_config["feature_dim"] = feature_dim
    hashes["config_sha256"] = sha256_json(resolved_config)
    if resume_path is not None:
        checkpoint_for_resume = load_checkpoint(resume_path, map_location="cpu")
        validate_resume_contract(checkpoint_for_resume, resolved_config, hashes)
        conversion_csv.replace(gmmamba_csv)
    atomic_write_json(output_dir / "status.json", {"status": "RUNNING", "started_at": utc_now()})
    atomic_write_json(output_dir / "config.yaml", {"resolved_config": resolved_config, "hashes": hashes})
    if not (output_dir / "command.txt").exists():
        atomic_write_text(output_dir / "command.txt", shutil.which(sys.executable) + " " + " ".join(sys.argv) + "\n")
    atomic_write_json(output_dir / "environment.json", environment_payload())
    atomic_write_text(
        output_dir / "git_state.txt",
        f"root_commit={hashes['root_commit']}\nroot_sha256={hashes['root_sha256']}\n"
        f"method_commit={hashes['method_commit']}\nmethod_sha256={hashes['method_sha256']}\n\n"
        f"[root status]\n{_git(ROOT, 'status', '--short')}\n\n[method status]\n{_git(HERE, 'status', '--short')}\n",
    )

    from datasets.toloda_datasets import h5file_Dataset
    from utils.createmode import create_model

    train_set = h5file_Dataset(str(gmmamba_csv), str(feature_dir), "train")
    val_set = h5file_Dataset(str(gmmamba_csv), str(feature_dir), "val")
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_set, batch_size=1, shuffle=True, num_workers=args.num_workers,
        pin_memory=True, generator=generator,
    )
    val_loader = DataLoader(
        val_set, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True,
    )
    if len(validation_rows) != len(val_loader):
        raise ContractError("Validation loader length mismatch")

    model_args = make_model_args(resolved_config, feature_dim, gmmamba_csv)
    basedmodel, classifymodel, memory, super_token_model = create_model(model_args)
    bundle = ModelBundle(
        basedmodel=basedmodel.to(device),
        classifymodel=classifymodel.to(device),
        memory=memory,
        super_token_model=super_token_model.to(device),
    )
    parameters = [parameter for module in bundle.modules() for parameter in module.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.min_learning_rate
    )
    criterion = make_candidate_loss(args.variant).to(device)
    baseline = load_baseline_metrics(args.baseline_metrics.resolve(), resolved_config, hashes) if args.baseline_metrics else None

    history: list[dict[str, Any]] = []
    best_record: dict[str, Any] | None = None
    best_rows: pd.DataFrame | None = None
    start_epoch = 0
    if resume_path is not None:
        checkpoint = load_checkpoint(resume_path, map_location=device)
        validate_resume_contract(checkpoint, resolved_config, hashes)
        for key, module in zip(MODEL_STATE_KEYS, bundle.modules()):
            module.load_state_dict(checkpoint[key])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        restore_rng_states(checkpoint["rng_states"])
        generator_state = checkpoint.get("dataloader_generator_state")
        if generator_state is None:
            raise ContractError("Resume checkpoint lacks DataLoader generator state")
        generator.set_state(generator_state)
        best_record = checkpoint["best_record"]
        start_epoch = int(checkpoint["epoch"]) + 1
        history = [dict(record) for record in checkpoint.get("history", [])]
        history_path = output_dir / "history.tsv"
        if history_path.is_file():
            disk_history = pd.read_csv(history_path, sep="\t").to_dict("records")
            if disk_history != history:
                raise ContractError("Resume history.tsv disagrees with checkpoint history")
        prediction_path = output_dir / "val_predictions.csv"
        if prediction_path.is_file() and best_record is not None:
            best_rows = pd.read_csv(prediction_path)
        if start_epoch < args.epochs:
            append_log(log_path, f"Resumed from epoch {start_epoch}")
        else:
            append_log(log_path, "Resumed after final epoch to recover/finalize artifacts")

    for epoch in range(start_epoch, args.epochs):
        train_metrics = train_epoch(bundle, train_loader, criterion, optimizer, device, args.num_subbags)
        provisional_checkpoint = make_checkpoint(
            bundle, optimizer, scheduler, epoch, best_record, resolved_config, hashes,
            "epoch_complete", generator, history
        )
        provisional_path = output_dir / ".epoch.ckpt"
        atomic_torch_save(provisional_path, provisional_checkpoint)
        provisional_sha = sha256_file(provisional_path)
        val_frame, val_metrics = infer_loader(
            bundle, val_loader, split_frame, "val", resolved_config, hashes, device, provisional_sha
        )
        record = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
            "feasible": is_feasible({
                "epoch": epoch,
                "val_nll": val_metrics["nll"],
                "val_brier": val_metrics["brier"],
                "val_auroc": val_metrics["auroc"],
                "val_auprc": val_metrics["auprc"],
            }, baseline),
        }
        history.append(record)
        candidate_record = dict(record)
        if record["feasible"] and (best_record is None or selection_key(candidate_record) < selection_key(best_record)):
            best_record = candidate_record
            best_rows = val_frame
            best_checkpoint = make_checkpoint(
                bundle, optimizer, scheduler, epoch, best_record, resolved_config, hashes,
                "selected", generator, history
            )
            atomic_torch_save(output_dir / "best.ckpt", best_checkpoint)
            best_sha = sha256_file(output_dir / "best.ckpt")
            best_rows["checkpoint_sha256"] = best_sha
            best_rows.to_csv(output_dir / "val_predictions.csv", index=False)
        scheduler.step()
        write_history(output_dir / "history.tsv", history)
        last_checkpoint = make_checkpoint(
            bundle, optimizer, scheduler, epoch, best_record, resolved_config, hashes,
            "selected" if best_record is not None else "no_feasible_epoch", generator, history,
        )
        atomic_torch_save(output_dir / "last.ckpt", last_checkpoint)
        provisional_path.unlink(missing_ok=True)
        append_log(
            log_path,
            f"epoch={epoch} train_loss={train_metrics['loss']:.6f} val_nll={val_metrics['nll']:.6f} "
            f"val_brier={val_metrics['brier']:.6f} val_auroc={val_metrics['auroc']:.6f} "
            f"val_auprc={val_metrics['auprc']:.6f} feasible={record['feasible']}",
        )

    selection_failed = best_record is None
    if selection_failed:
        fallback_checkpoint = make_checkpoint(
            bundle, optimizer, scheduler, args.epochs - 1, None, resolved_config, hashes,
            "no_feasible_epoch", generator, history
        )
        atomic_torch_save(output_dir / "best.ckpt", fallback_checkpoint)
        fallback_sha = sha256_file(output_dir / "best.ckpt")
        val_frame, val_metrics = infer_loader(
            bundle, val_loader, split_frame, "val", resolved_config, hashes, device, fallback_sha
        )
        val_frame.to_csv(output_dir / "val_predictions.csv", index=False)
        selected_metrics = val_metrics
        run_status = "PROXY_FAIL"
        reason = "no_feasible_epoch"
    else:
        best_checkpoint_path = output_dir / "best.ckpt"
        if not best_checkpoint_path.is_file():
            raise ContractError("Selected best checkpoint is missing and cannot be reconstructed")
        selected_checkpoint = load_checkpoint(best_checkpoint_path, map_location=device)
        if selected_checkpoint.get("selection_status") != "selected" or selected_checkpoint.get("best_record") is None:
            raise ContractError("best.ckpt is not a valid selected checkpoint")
        if best_rows is None:
            for key, module in zip(MODEL_STATE_KEYS, bundle.modules()):
                module.load_state_dict(selected_checkpoint[key])
            best_sha = sha256_file(best_checkpoint_path)
            best_rows, _ = infer_loader(
                bundle, val_loader, split_frame, "val", resolved_config, hashes, device, best_sha
            )
            best_rows.to_csv(output_dir / "val_predictions.csv", index=False)
        selected_metrics = {
            key.removeprefix("val_"): float(value)
            for key, value in best_record.items()
            if key.startswith("val_")
        }
        run_status = "BASELINE_READY" if args.variant == "CE" else "INCONCLUSIVE"
        reason = "selected_pending_proxy_gate"

    metrics_payload = {
        "run_id": args.run_id,
        "dataset": args.dataset,
        "protocol_id": args.protocol_id,
        "fold": args.fold,
        "seed": args.seed,
        "variant": args.variant,
        "selection_status": reason,
        "selected_epoch": None if best_record is None else int(best_record["epoch"]),
        "selected_metrics": selected_metrics,
        "baseline_metrics": baseline,
        "resolved_config": resolved_config,
        "hashes": hashes,
    }
    atomic_write_json(output_dir / "proxy_metrics.json", metrics_payload)
    atomic_write_json(
        output_dir / "status.json",
        {
            "status": run_status,
            "reason": reason,
            "started_at": datetime.fromtimestamp(started, timezone.utc).isoformat(),
            "finished_at": utc_now(),
            "runtime_seconds": time.time() - started,
        },
    )
    write_run_inventory(output_dir)
    return 2 if selection_failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except Exception as error:
        output_dir = getattr(args, "output_dir", None)
        if output_dir is not None and getattr(args, "_owns_output", False):
            output_dir = Path(output_dir)
            status_path = output_dir / "status.json"
            status_is_running = False
            if status_path.is_file():
                try:
                    status_is_running = json.loads(status_path.read_text(encoding="utf-8")).get("status") == "RUNNING"
                except (OSError, ValueError):
                    status_is_running = False
            owns_output = output_dir.exists() and status_is_running
            if owns_output:
                atomic_write_json(
                    output_dir / "status.json",
                    {"status": "PROXY_FAIL", "reason": type(error).__name__, "message": str(error), "finished_at": utc_now()},
                )
                try:
                    write_run_inventory(output_dir)
                except Exception:
                    pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())
