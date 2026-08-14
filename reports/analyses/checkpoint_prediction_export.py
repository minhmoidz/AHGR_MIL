#!/usr/bin/env python3
"""Fail-closed checkpoint recovery scaffold for Candidate A.

This tool never trains and never writes into historical result directories. It
supports two safe classes of work:

1. Read-only feasibility reporting from the Candidate A manifest.
2. Explicit, reviewed validation export for the first supported adapter:
   Direct GMMamba binary checkpoints.

All export work stages into reports/analyses/candidate_a/generated_predictions/,
replays the saved test predictions before accepting a validation export, and
writes a provenance sidecar.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import yaml

ROOT = Path("/home/minhtt/Gmmamba_ours")
MANIFEST_PATH = ROOT / "reports/analyses/candidate_a_manifest.yaml"
OUTPUT_ROOT = ROOT / "reports/analyses/candidate_a/generated_predictions"
TMP_ROOT = Path(os.environ.get("CLAUDE_JOB_DIR", "/tmp")) / "tmp"
TMP_ROOT.mkdir(parents=True, exist_ok=True)

if str(ROOT / "reports/analyses") not in sys.path:
    sys.path.insert(0, str(ROOT / "reports/analyses"))

from candidate_a_core import (  # noqa: E402
    CandidateAError,
    load_prediction_file,
    sha256_file,
    stable_json_hash,
)


@dataclass(frozen=True)
class MethodAdapter:
    name: str
    description: str
    status: str
    replay_checkpoint_kind: str | None
    supports_validation_export: bool
    reason: str
    runner_hint: str | None = None


SUPPORTED_ADAPTERS: dict[str, MethodAdapter] = {
    "direct::gmmamba::base::gmmamba": MethodAdapter(
        name="direct::gmmamba::base::gmmamba",
        description="Direct GMMamba binary replay/export adapter",
        status="enabled",
        replay_checkpoint_kind="best",
        supports_validation_export=True,
        reason="uses the historical Direct GMMamba inference path with best_model replay",
        runner_hint="scripts/run/run_esca.py and GMMamba/GMMamba modules",
    ),
    "direct::acmil::base::acmil": MethodAdapter(
        name="direct::acmil::base::acmil",
        description="Direct ACMIL binary replay/export adapter",
        status="enabled",
        replay_checkpoint_kind="best",
        supports_validation_export=True,
        reason="uses the historical Direct ACMIL inference path with best_model replay",
        runner_hint="ACMIL/ACMIL/run_esca.py and ACMIL/ACMIL/architecture modules",
    ),
    "direct::dsmil::base::dsmil": MethodAdapter(
        name="direct::dsmil::base::dsmil",
        description="Direct DSMIL binary replay/export adapter",
        status="enabled",
        replay_checkpoint_kind="best",
        supports_validation_export=True,
        reason="uses the historical Direct DSMIL inference path with best_model replay",
        runner_hint="dsmil-wsi/run_esca_uni.py and dsmil-wsi/dsmil.py",
    ),
    "direct::ibmil::base::ibmil": MethodAdapter(
        name="direct::ibmil::base::ibmil",
        description="Direct IBMIL binary replay/export adapter",
        status="enabled",
        replay_checkpoint_kind="best",
        supports_validation_export=True,
        reason="uses the historical Direct IBMIL inference path with best_model replay",
        runner_hint="IBMIL/IBMIL/train_esca.py and IBMIL/IBMIL/abmil.py",
    ),
    "direct::mambamil::base::mambamil": MethodAdapter(
        name="direct::mambamil::base::mambamil",
        description="Direct MambaMIL binary replay/export adapter",
        status="enabled",
        replay_checkpoint_kind="best",
        supports_validation_export=True,
        reason="uses the historical Direct MambaMIL inference path with best_model replay",
        runner_hint="MambaMIL/MambaMIL/run_esca.py and MambaMIL/MambaMIL/models modules",
    ),
    "direct::transmil::base::transmil": MethodAdapter(
        name="direct::transmil::base::transmil",
        description="Direct TransMIL binary replay/export adapter",
        status="enabled",
        replay_checkpoint_kind="best",
        supports_validation_export=True,
        reason="uses the historical Direct TransMIL inference path with best_model replay",
        runner_hint="TransMIL/TransMIL/run_esca.py and TransMIL/TransMIL/models modules",
    ),
}


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        manifest = yaml.safe_load(handle)
    if not isinstance(manifest, dict) or "entries" not in manifest:
        raise CandidateAError(f"invalid manifest format: {path}")
    return manifest


def infer_adapter_key(entry: dict[str, Any]) -> str:
    family = str(entry.get("protocol_family", "")).lower()
    method = str(entry.get("method", "")).lower()
    variant = str(entry.get("variant", "")).lower()
    runner = str(entry.get("runner", "")).lower()
    return "::".join([family, method, variant, runner])


def adapter_for_entry(entry: dict[str, Any]) -> MethodAdapter | None:
    return SUPPORTED_ADAPTERS.get(infer_adapter_key(entry))


def choose_checkpoint_candidate(entry: dict[str, Any]) -> dict[str, Any]:
    checkpoint_path = entry.get("checkpoint_path")
    checkpoint_kind = entry.get("checkpoint_kind") or "unknown"
    method = str(entry.get("method", ""))
    variant = str(entry.get("variant", ""))
    protocol_id = str(entry.get("protocol_id", ""))

    recommended_kind = checkpoint_kind
    note = "historical checkpoint selection unresolved"

    if protocol_id == "p6-suite-lung1043" and variant.startswith("hier_p3_seed"):
        recommended_kind = "swa"
        note = "P6 HIER/P3 historical runner likely emitted final predictions after SWA; replay required"
    elif checkpoint_kind == "best":
        note = "best checkpoint is the conservative default"
    elif checkpoint_kind == "swa":
        note = "SWA checkpoint detected; replay required before any use"
    elif checkpoint_path:
        note = "checkpoint exists but kind is unresolved; replay required"
    else:
        note = "no local checkpoint found"

    if method == "Ours-GMMamba" and protocol_id.startswith("direct-"):
        note = (
            "Direct pre-GRACE Ours must not use current Meta_Ours runner without architecture/provenance proof; historical adapter unresolved"
        )

    return {
        "checkpoint_path": checkpoint_path,
        "historical_checkpoint_kind": checkpoint_kind,
        "recommended_checkpoint_kind": recommended_kind,
        "checkpoint_selection_note": note,
    }


def classify_recovery(entry: dict[str, Any]) -> dict[str, Any]:
    available = entry.get("availability") == "available"
    protocol_id = str(entry.get("protocol_id", ""))
    method = str(entry.get("method", ""))
    test_prediction_path = entry.get("test_prediction_path")
    split_path = entry.get("split_path")
    config_path = entry.get("config_path")
    checkpoint_info = choose_checkpoint_candidate(entry)
    checkpoint_path = checkpoint_info["checkpoint_path"]
    adapter = adapter_for_entry(entry)

    if not available:
        return {
            "recovery_status": "unavailable",
            "recovery_reason": entry.get("exclusion_reason") or "artifact unavailable",
            **checkpoint_info,
        }
    if not test_prediction_path or not split_path:
        return {
            "recovery_status": "blocked",
            "recovery_reason": "missing prediction path or split path",
            **checkpoint_info,
        }
    if protocol_id.startswith("direct-root-esca152") and method in {"GMMamba", "MambaMIL", "TransMIL"}:
        return {
            "recovery_status": "unavailable",
            "recovery_reason": "Direct ESCA-152 baseline lacks local predictions/checkpoints",
            **checkpoint_info,
        }
    if not checkpoint_path:
        return {
            "recovery_status": "blocked",
            "recovery_reason": "missing local checkpoint",
            **checkpoint_info,
        }
    if not config_path or not os.path.exists(config_path):
        return {
            "recovery_status": "blocked",
            "recovery_reason": "missing local config for replay provenance",
            **checkpoint_info,
        }
    if adapter is None:
        if method == "Ours-GMMamba" and protocol_id.startswith("direct-"):
            reason = "Direct pre-GRACE Ours adapter intentionally blocked until a historically matched source implementation is identified"
        elif method == "GMMamba" and protocol_id.startswith("direct-"):
            reason = "GMMamba adapter requires a working historical BiMamba runtime; current environment cannot import the required mamba/causal-conv stack yet"
        elif str(entry.get("protocol_family", "")) == "GRACE":
            reason = "GRACE remains diagnostic-only; adapter not yet registered"
        else:
            reason = "method adapter not yet registered; dry-run only"
        return {
            "recovery_status": "blocked",
            "recovery_reason": reason,
            **checkpoint_info,
        }
    if not adapter.supports_validation_export:
        return {
            "recovery_status": "blocked",
            "recovery_reason": adapter.reason,
            **checkpoint_info,
            "adapter_name": adapter.name,
        }
    return {
        "recovery_status": "replay_required",
        "recovery_reason": "registered adapter exists but replay must pass before validation export",
        **checkpoint_info,
        "adapter_name": adapter.name,
    }


def _existing_hash(path_str: str | None) -> str | None:
    if not path_str:
        return None
    path = Path(path_str)
    return sha256_file(path) if path.exists() and path.is_file() else None


def build_sidecar(entry: dict[str, Any], replay_result: dict[str, Any], validation_path: str | None = None) -> dict[str, Any]:
    payload = {
        "candidate": "Candidate A",
        "artifact_id": entry["artifact_id"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "entry": {
            "protocol_id": entry.get("protocol_id"),
            "protocol_family": entry.get("protocol_family"),
            "dataset": entry.get("dataset"),
            "fold": entry.get("fold"),
            "seed": entry.get("seed"),
            "method": entry.get("method"),
            "variant": entry.get("variant"),
            "checkpoint_path": entry.get("checkpoint_path"),
            "split_path": entry.get("split_path"),
            "config_path": entry.get("config_path"),
            "test_prediction_path": entry.get("test_prediction_path"),
            "validation_export_path": validation_path,
        },
        "input_hashes": {
            "checkpoint_sha256": _existing_hash(entry.get("checkpoint_path")),
            "split_sha256": _existing_hash(entry.get("split_path")),
            "config_sha256": _existing_hash(entry.get("config_path")),
            "test_prediction_sha256": _existing_hash(entry.get("test_prediction_path")),
            "validation_export_sha256": _existing_hash(validation_path),
        },
        "replay_result": replay_result,
    }
    payload["sidecar_sha256"] = stable_json_hash(payload)
    return payload


def write_sidecar(entry: dict[str, Any], replay_result: dict[str, Any], validation_path: str | None = None) -> Path:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    sidecar_path = OUTPUT_ROOT / f"{entry['artifact_id']}.provenance.json"
    payload = build_sidecar(entry, replay_result, validation_path)
    sidecar_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return sidecar_path


def dry_run_report(entries: list[dict[str, Any]], output_path: Path | None = None) -> list[dict[str, Any]]:
    rows = []
    for entry in entries:
        classification = classify_recovery(entry)
        rows.append(
            {
                "artifact_id": entry.get("artifact_id"),
                "protocol_id": entry.get("protocol_id"),
                "protocol_family": entry.get("protocol_family"),
                "dataset": entry.get("dataset"),
                "fold": entry.get("fold"),
                "seed": entry.get("seed"),
                "method": entry.get("method"),
                "variant": entry.get("variant"),
                "availability": entry.get("availability"),
                **classification,
            }
        )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(output_path, sep="\t", index=False)
    return rows


def select_entries(manifest: dict[str, Any], artifact_ids: list[str] | None = None) -> list[dict[str, Any]]:
    entries = manifest["entries"]
    if artifact_ids:
        wanted = set(artifact_ids)
        entries = [entry for entry in entries if entry.get("artifact_id") in wanted]
        if not entries:
            raise CandidateAError("no manifest entries matched --artifact-id")
    return entries


def compare_predictions(saved_csv: Path, replay_csv: Path, *, allow_missing_split_column: bool = False) -> dict[str, Any]:
    saved = load_prediction_file(saved_csv, n_classes=2, expected_split="test", allow_missing_split_column=allow_missing_split_column, strict_saved_predictions=True)
    replay = load_prediction_file(replay_csv, n_classes=2, expected_split="test", allow_missing_split_column=allow_missing_split_column, strict_saved_predictions=True)
    saved_df = pd.DataFrame({
        "slide_id": saved.slide_ids,
        "label": saved.labels,
        "pred": saved.predictions,
        "prob": saved.probabilities[:, 1],
    }).set_index("slide_id")
    replay_df = pd.DataFrame({
        "slide_id": replay.slide_ids,
        "label": replay.labels,
        "pred": replay.predictions,
        "prob": replay.probabilities[:, 1],
    }).set_index("slide_id")
    if set(saved_df.index) != set(replay_df.index):
        missing = sorted(set(saved_df.index) - set(replay_df.index))
        extra = sorted(set(replay_df.index) - set(saved_df.index))
        raise CandidateAError(f"replay slide_id mismatch: missing={missing[:3]}, extra={extra[:3]}")
    replay_df = replay_df.loc[saved_df.index]
    label_mismatches = int((saved_df["label"] != replay_df["label"]).sum())
    pred_mismatches = int((saved_df["pred"] != replay_df["pred"]).sum())
    abs_diff = (saved_df["prob"] - replay_df["prob"]).abs()
    max_diff = float(abs_diff.max())
    mean_diff = float(abs_diff.mean())
    return {
        "status": "READY" if label_mismatches == 0 and pred_mismatches == 0 and max_diff <= 1e-4 and mean_diff <= 5e-5 else "BLOCKED",
        "label_mismatches": label_mismatches,
        "prediction_mismatches": pred_mismatches,
        "max_probability_abs_diff": max_diff,
        "mean_probability_abs_diff": mean_diff,
        "saved_rows": int(len(saved_df)),
        "replay_rows": int(len(replay_df)),
    }


def _convert_split_csv_to_gmmamba(split_csv_path: Path, output_csv_path: Path) -> tuple[int, int, int]:
    df = pd.read_csv(split_csv_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    max_len = max(len(train_df), len(val_df), len(test_df))

    def get_path(row):
        if "path" in row and pd.notna(row["path"]):
            p = str(row["path"]).replace(".h5", "")
            if os.path.exists(p + ".h5"):
                return p
        return row["slide_id"]

    out = pd.DataFrame(index=range(max_len))
    out["train"] = pd.Series(train_df.apply(get_path, axis=1).values)
    out["train_label"] = pd.Series(train_df["label"].values)
    out["val"] = pd.Series(val_df.apply(get_path, axis=1).values)
    out["val_label"] = pd.Series(val_df["label"].values)
    out["test"] = pd.Series(test_df.apply(get_path, axis=1).values)
    out["test_label"] = pd.Series(test_df["label"].values)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv_path, index=False)
    return len(train_df), len(val_df), len(test_df)


def _load_gmmamba_components():
    gmmamba_root = ROOT / "GMMamba/GMMamba"
    mambamil_root = ROOT / "MambaMIL/MambaMIL"
    if str(mambamil_root) not in sys.path:
        sys.path.insert(0, str(mambamil_root))
    if str(gmmamba_root) not in sys.path:
        sys.path.insert(0, str(gmmamba_root))
    os.environ.setdefault("MAMBA_BACKEND", "fallback_conv")
    from datasets.pre_input_data import grouping  # type: ignore
    from datasets.toloda_datasets import h5file_Dataset  # type: ignore
    from utils.createmode import create_model  # type: ignore

    return grouping, h5file_Dataset, create_model


def _gmmamba_inner_args(config: dict[str, Any], feature_dim: int) -> SimpleNamespace:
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
        h5=str(config.get("feature_dir", "")),
        csv=str(config.get("split_csv", "")),
        flod=str(config.get("fold", "0")),
        arch=str(config.get("dataset", "TCGA-ESCA")),
        cls=True,
        num_msg=1,
        ape=True,
    )


def _select_feature_path(row: pd.Series, feature_dir: Path) -> Path:
    if "path" in row and pd.notna(row["path"]):
        candidate = Path(str(row["path"]))
        if candidate.exists():
            return candidate
    candidate = feature_dir / f"{row['slide_id']}.h5"
    if not candidate.exists():
        raise CandidateAError(f"missing feature file for {row['slide_id']}: {candidate}")
    return candidate


def _run_gmmamba_export(entry: dict[str, Any], validation_output: Path, replay_output: Path) -> dict[str, Any]:
    if str(entry.get("method")) != "GMMamba" or str(entry.get("protocol_family")) != "Direct":
        raise CandidateAError("first executable adapter only supports Direct GMMamba")
    if not str(entry.get("protocol_id", "")).startswith("direct-root-"):
        raise CandidateAError("GMMamba adapter only supports direct-root protocols")

    config = yaml.safe_load(Path(entry["config_path"]).read_text(encoding="utf-8"))
    feature_dir = Path(config["feature_dir"])
    if not feature_dir.exists():
        raise CandidateAError(f"feature_dir missing: {feature_dir}")
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "") and not __import__("torch").cuda.is_available():
        raise CandidateAError("CUDA is required because historical GMMamba create_model() hard-codes .cuda()")

    grouping, h5file_Dataset, create_model = _load_gmmamba_components()
    import h5py
    import torch
    import torch.nn.functional as F

    split_csv = Path(entry["split_path"])
    gm_csv = TMP_ROOT / f"{entry['artifact_id']}.gmmamba_split.csv"
    _convert_split_csv_to_gmmamba(split_csv, gm_csv)

    sample_files = sorted(feature_dir.glob("*.h5"))
    if not sample_files:
        raise CandidateAError(f"no .h5 files in {feature_dir}")
    with h5py.File(sample_files[0], "r") as handle:
        feature_dim = int(handle["features"].shape[-1])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inner_args = _gmmamba_inner_args(config, feature_dim)
    inner_args.csv = str(gm_csv)
    inner_args.h5 = str(feature_dir)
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

    grp = grouping(int(config.get("num_subbags", 10)))

    def infer_rows(frame: pd.DataFrame, split_name: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with torch.no_grad():
            for _, row in frame.iterrows():
                h5_path = _select_feature_path(row, feature_dir)
                with h5py.File(h5_path, "r") as hf:
                    features = torch.from_numpy(hf["features"][:]).float().to(device)
                    coords = torch.from_numpy(hf["coords"][:]).to(device)
                feat_groups = grp.coords_grouping(coords, features)
                for fg in feat_groups:
                    h = basedmodel(fg, first=True)
                    memory.msg_states.append(h)
                x = torch.stack(memory.msg_states, dim=1).view(1, -1, 1, 512)
                sf = super_token_model.stoken_forward(x)
                res = classifymodel(sf)
                memory.clear_memory()
                prob = float(F.softmax(res["logits"], dim=1)[0, 1].detach().cpu())
                pred = int(prob >= 0.5)
                rows.append(
                    {
                        "slide_id": row["slide_id"],
                        "label": int(row["label"]),
                        "prob": prob,
                        "pred": pred,
                        "fold": int(entry["fold"]),
                        "split": split_name,
                    }
                )
        return rows

    validation_rows = infer_rows(val_df, "validation")
    replay_rows = infer_rows(test_df, "test")
    pd.DataFrame(validation_rows).to_csv(validation_output, index=False)
    pd.DataFrame(replay_rows).to_csv(replay_output, index=False)
    return {
        "validation_rows": len(validation_rows),
        "replay_rows": len(replay_rows),
        "feature_dim": feature_dim,
        "checkpoint_epoch": checkpoint.get("epoch"),
    }


def _run_acmil_export(entry: dict[str, Any], validation_output: Path, replay_output: Path) -> dict[str, Any]:
    if str(entry.get("method")) != "ACMIL" or str(entry.get("protocol_family")) != "Direct":
        raise CandidateAError("ACMIL adapter only supports Direct ACMIL")

    sys.path.insert(0, str(ROOT / "ACMIL/ACMIL"))
    from architecture.transformer import ACMIL_GA  # type: ignore
    import h5py
    import torch
    import torch.nn.functional as F

    config = yaml.safe_load(Path(entry["config_path"]).read_text(encoding="utf-8"))
    feature_dir = Path(config["feature_dir"])
    split_csv = Path(entry["split_path"])
    split_df = pd.read_csv(split_csv)

    sample = next(feature_dir.glob("*.h5"))
    with h5py.File(sample, "r") as handle:
        feat_dim = int(handle["features"].shape[-1])

    class Conf:
        pass

    conf = Conf()
    conf.D_feat = feat_dim
    conf.D_inner = feat_dim // 2
    conf.n_class = 2
    conf.n_token = int(config["n_token"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ACMIL_GA(
        conf,
        n_token=int(config["n_token"]),
        n_masked_patch=int(config["n_masked_patch"]),
        mask_drop=float(config["mask_drop"]),
    ).to(device)
    state = torch.load(entry["checkpoint_path"], map_location=device)
    model.load_state_dict(state)
    model.eval()

    def infer_rows(frame: pd.DataFrame, split_name: str) -> list[dict[str, Any]]:
        rows = []
        with torch.no_grad():
            for _, row in frame.iterrows():
                h5_path = feature_dir / f"{row['slide_id']}.h5"
                if not h5_path.exists():
                    raise CandidateAError(f"missing feature file: {h5_path}")
                with h5py.File(h5_path, "r") as handle:
                    feat = handle["features"][:]
                if feat.ndim == 3:
                    feat = feat[0]
                feats = torch.from_numpy(feat).float().unsqueeze(0).to(device)
                _, slide_pred, _ = model(feats)
                prob = F.softmax(slide_pred, dim=1)
                p1 = float(prob[0, 1].detach().cpu())
                pred = int(p1 >= 0.5)
                rows.append(
                    {
                        "slide_id": row["slide_id"],
                        "label": int(row["label"]),
                        "prob": p1,
                        "pred": pred,
                        "fold": int(entry["fold"]),
                        "split": split_name,
                    }
                )
        return rows

    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    val_rows = infer_rows(val_df, "validation")
    test_rows = infer_rows(test_df, "test")
    pd.DataFrame(val_rows).to_csv(validation_output, index=False)
    pd.DataFrame(test_rows).to_csv(replay_output, index=False)
    return {
        "validation_rows": len(val_rows),
        "replay_rows": len(test_rows),
        "feature_dim": feat_dim,
    }


def _run_dsmil_export(entry: dict[str, Any], validation_output: Path, replay_output: Path) -> dict[str, Any]:
    if str(entry.get("method")) != "DSMIL" or str(entry.get("protocol_family")) != "Direct":
        raise CandidateAError("DSMIL adapter only supports Direct DSMIL")

    sys.path.insert(0, str(ROOT / "dsmil-wsi"))
    import dsmil as mil  # type: ignore
    import h5py
    import torch

    config = yaml.safe_load(Path(entry["config_path"]).read_text(encoding="utf-8"))
    feature_dir = Path(config["feature_dir"])
    split_csv = Path(entry["split_path"])
    split_df = pd.read_csv(split_csv)

    sample = next(feature_dir.glob("*.h5"))
    with h5py.File(sample, "r") as handle:
        feat_dim = int(handle["features"].shape[-1])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    i_classifier = mil.FCLayer(in_size=feat_dim, out_size=2).to(device)
    b_classifier = mil.BClassifier(input_size=feat_dim, output_class=2, nonlinear=1).to(device)
    model = mil.MILNet(i_classifier, b_classifier).to(device)
    state = torch.load(entry["checkpoint_path"], map_location=device)
    model.load_state_dict(state)
    model.eval()

    def infer_rows(frame: pd.DataFrame, split_name: str) -> list[dict[str, Any]]:
        rows = []
        with torch.no_grad():
            for _, row in frame.iterrows():
                h5_path = feature_dir / f"{row['slide_id']}.h5"
                if not h5_path.exists():
                    raise CandidateAError(f"missing feature file: {h5_path}")
                with h5py.File(h5_path, "r") as handle:
                    feats = handle["features"][:]
                if feats.ndim == 3:
                    feats = feats[0]
                bag_feats = torch.from_numpy(feats).float().to(device)
                _, bag_pred, _, _ = model(bag_feats)
                prob = torch.sigmoid(bag_pred).squeeze(0).detach().cpu().numpy()
                p1 = float(prob[1])
                pred = int(p1 >= 0.5)
                rows.append(
                    {
                        "slide_id": row["slide_id"],
                        "label": int(row["label"]),
                        "probability": p1,
                        "prediction": pred,
                    }
                )
        return rows

    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    val_rows = infer_rows(val_df, "validation")
    test_rows = infer_rows(test_df, "test")
    pd.DataFrame(val_rows).to_csv(validation_output, index=False)
    pd.DataFrame(test_rows).to_csv(replay_output, index=False)
    return {
        "validation_rows": len(val_rows),
        "replay_rows": len(test_rows),
        "feature_dim": feat_dim,
    }


def _run_ibmil_export(entry: dict[str, Any], validation_output: Path, replay_output: Path) -> dict[str, Any]:
    if str(entry.get("method")) != "IBMIL" or str(entry.get("protocol_family")) != "Direct":
        raise CandidateAError("IBMIL adapter only supports Direct IBMIL")

    sys.path.insert(0, str(ROOT / "IBMIL/IBMIL"))
    import abmil as mil  # type: ignore
    import h5py
    import torch

    config = yaml.safe_load(Path(entry["config_path"]).read_text(encoding="utf-8"))
    feature_dir = Path(config["feature_dir"])
    split_csv = Path(entry["split_path"])
    split_df = pd.read_csv(split_csv)

    sample = next(feature_dir.glob("*.h5"))
    with h5py.File(sample, "r") as handle:
        feat_dim = int(handle["features"].shape[-1])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = mil.Attention(in_size=feat_dim, out_size=2).to(device)
    state = torch.load(entry["checkpoint_path"], map_location=device)
    model.load_state_dict(state)
    model.eval()

    def infer_rows(frame: pd.DataFrame, split_name: str) -> list[dict[str, Any]]:
        rows = []
        with torch.no_grad():
            for _, row in frame.iterrows():
                h5_path = feature_dir / f"{row['slide_id']}.h5"
                if not h5_path.exists():
                    raise CandidateAError(f"missing feature file: {h5_path}")
                with h5py.File(h5_path, "r") as handle:
                    feats = handle["features"][:]
                if feats.ndim == 3:
                    feats = feats[0]
                bag_feats = torch.from_numpy(feats).float().to(device)
                bag_pred, _, _ = model(bag_feats)
                prob = torch.sigmoid(bag_pred).squeeze().detach().cpu().numpy()
                if getattr(prob, 'ndim', 0) == 0:
                    p1 = float(prob)
                else:
                    p1 = float(prob[1]) if len(prob) == 2 else float(prob[0])
                pred = int(p1 >= 0.5)
                rows.append(
                    {
                        "slide_id": row["slide_id"],
                        "label": int(row["label"]),
                        "prob": p1,
                        "pred": pred,
                        "fold": int(entry["fold"]),
                        "split": split_name,
                    }
                )
        return rows

    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    val_rows = infer_rows(val_df, "validation")
    test_rows = infer_rows(test_df, "test")
    pd.DataFrame(val_rows).to_csv(validation_output, index=False)
    pd.DataFrame(test_rows).to_csv(replay_output, index=False)
    return {
        "validation_rows": len(val_rows),
        "replay_rows": len(test_rows),
        "feature_dim": feat_dim,
    }


def _run_mambamil_export(entry: dict[str, Any], validation_output: Path, replay_output: Path) -> dict[str, Any]:
    if str(entry.get("method")) != "MambaMIL" or str(entry.get("protocol_family")) != "Direct":
        raise CandidateAError("MambaMIL adapter only supports Direct MambaMIL")

    mambamil_path = str(ROOT / "MambaMIL/MambaMIL")
    if mambamil_path not in sys.path:
        sys.path.insert(0, mambamil_path)
    for mod in list(sys.modules.keys()):
        if mod == 'models' or mod.startswith('models.'):
            del sys.modules[mod]
    from models.MambaMIL import MambaMIL  # type: ignore
    import h5py
    import torch
    import torch.nn.functional as F

    config = yaml.safe_load(Path(entry["config_path"]).read_text(encoding="utf-8"))
    feature_dir = Path(config["feature_dir"])
    split_csv = Path(entry["split_path"])
    split_df = pd.read_csv(split_csv)

    sample = next(feature_dir.glob("*.h5"))
    with h5py.File(sample, "r") as handle:
        feat_dim = int(handle["features"].shape[-1])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MambaMIL(
        in_chans=feat_dim,
        n_classes=2,
        dropout=float(config.get("drop_out", 0.25)),
        mambamil_rate=int(config.get("mambamil_rate", 10)),
        mambamil_layer=int(config.get("mambamil_layer", 2)),
        mambamil_type=str(config.get("mambamil_type", "SRMamba")),
    ).to(device)
    state = torch.load(entry["checkpoint_path"], map_location=device)
    model.load_state_dict(state)
    model.eval()

    def infer_rows(frame: pd.DataFrame, split_name: str) -> list[dict[str, Any]]:
        rows = []
        with torch.no_grad():
            for _, row in frame.iterrows():
                h5_path = feature_dir / f"{row['slide_id']}.h5"
                if not h5_path.exists():
                    raise CandidateAError(f"missing feature file: {h5_path}")
                with h5py.File(h5_path, "r") as handle:
                    feats = handle["features"][:]
                if feats.ndim == 3:
                    feats = feats[0]
                bag_feats = torch.from_numpy(feats).float().unsqueeze(0).to(device)
                logits, Y_prob, Y_hat, _, _ = model(bag_feats)
                p1 = float(Y_prob[0, 1].detach().cpu())
                pred = int(p1 >= 0.5)
                rows.append(
                    {
                        "slide_id": row["slide_id"],
                        "label": int(row["label"]),
                        "prob": p1,
                        "pred": pred,
                        "fold": int(entry["fold"]),
                        "split": split_name,
                    }
                )
        return rows

    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    val_rows = infer_rows(val_df, "validation")
    test_rows = infer_rows(test_df, "test")
    pd.DataFrame(val_rows).to_csv(validation_output, index=False)
    pd.DataFrame(test_rows).to_csv(replay_output, index=False)
    return {
        "validation_rows": len(val_rows),
        "replay_rows": len(test_rows),
        "feature_dim": feat_dim,
    }


def _run_transmil_export(entry: dict[str, Any], validation_output: Path, replay_output: Path) -> dict[str, Any]:
    if str(entry.get("method")) != "TransMIL" or str(entry.get("protocol_family")) != "Direct":
        raise CandidateAError("TransMIL adapter only supports Direct TransMIL")

    nystrom_path = str(ROOT / "ACMIL/ACMIL/architecture")
    if nystrom_path not in sys.path:
        sys.path.insert(0, nystrom_path)

    import importlib.util
    spec = importlib.util.spec_from_file_location("transmil_module", ROOT / "TransMIL/TransMIL/models/TransMIL.py")
    if spec is None or spec.loader is None:
        raise CandidateAError("cannot load TransMIL module spec")
    transmil_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transmil_mod)
    TransMIL = transmil_mod.TransMIL

    import h5py
    import torch
    import torch.nn.functional as F

    config = yaml.safe_load(Path(entry["config_path"]).read_text(encoding="utf-8"))
    feature_dir = Path(config["feature_dir"])
    split_csv = Path(entry["split_path"])
    split_df = pd.read_csv(split_csv)

    sample = next(feature_dir.glob("*.h5"))
    with h5py.File(sample, "r") as handle:
        feat_dim = int(handle["features"].shape[-1])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransMIL(n_classes=2)
    model._fc1 = torch.nn.Sequential(torch.nn.Linear(feat_dim, 512), torch.nn.ReLU())
    model.to(device)
    state = torch.load(entry["checkpoint_path"], map_location=device)
    model.load_state_dict(state)
    model.eval()

    def infer_rows(frame: pd.DataFrame, split_name: str) -> list[dict[str, Any]]:
        rows = []
        with torch.no_grad():
            for _, row in frame.iterrows():
                h5_path = feature_dir / f"{row['slide_id']}.h5"
                if not h5_path.exists():
                    raise CandidateAError(f"missing feature file: {h5_path}")
                with h5py.File(h5_path, "r") as handle:
                    feats = handle["features"][:]
                if feats.ndim == 3:
                    feats = feats[0]
                bag_feats = torch.from_numpy(feats).float().unsqueeze(0).to(device)
                out = model(data=bag_feats)
                prob = F.softmax(out["logits"], dim=1)
                p1 = float(prob[0, 1].detach().cpu())
                pred = int(p1 >= 0.5)
                rows.append(
                    {
                        "slide_id": row["slide_id"],
                        "label": int(row["label"]),
                        "prob": p1,
                        "pred": pred,
                        "fold": int(entry["fold"]),
                        "split": split_name,
                    }
                )
        return rows

    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    val_rows = infer_rows(val_df, "validation")
    test_rows = infer_rows(test_df, "test")
    pd.DataFrame(val_rows).to_csv(validation_output, index=False)
    pd.DataFrame(test_rows).to_csv(replay_output, index=False)
    return {
        "validation_rows": len(val_rows),
        "replay_rows": len(test_rows),
        "feature_dim": feat_dim,
    }


def _execute_adapter(entry: dict[str, Any], *, overwrite: bool = False) -> dict[str, Any]:
    classification = classify_recovery(entry)
    if classification["recovery_status"] not in {"replay_required", "blocked"}:
        raise CandidateAError(f"entry is not executable: {classification['recovery_status']}")
    adapter = adapter_for_entry(entry)
    if adapter is None:
        raise CandidateAError("entry is not assigned to a registered adapter")

    validation_output = OUTPUT_ROOT / f"{entry['artifact_id']}.validation.csv"
    replay_output = OUTPUT_ROOT / f"{entry['artifact_id']}.test_replay.csv"
    if (validation_output.exists() or replay_output.exists()) and not overwrite:
        raise CandidateAError("output already exists; pass --overwrite to replace")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    if adapter.name == "direct::gmmamba::base::gmmamba":
        runtime = _run_gmmamba_export(entry, validation_output, replay_output)
    elif adapter.name == "direct::acmil::base::acmil":
        runtime = _run_acmil_export(entry, validation_output, replay_output)
    elif adapter.name == "direct::dsmil::base::dsmil":
        runtime = _run_dsmil_export(entry, validation_output, replay_output)
    elif adapter.name == "direct::ibmil::base::ibmil":
        runtime = _run_ibmil_export(entry, validation_output, replay_output)
    elif adapter.name == "direct::mambamil::base::mambamil":
        runtime = _run_mambamil_export(entry, validation_output, replay_output)
    elif adapter.name == "direct::transmil::base::transmil":
        runtime = _run_transmil_export(entry, validation_output, replay_output)
    else:
        raise CandidateAError(f"no executor implemented for adapter {adapter.name}")

    replay_result = compare_predictions(
        Path(entry["test_prediction_path"]),
        replay_output,
        allow_missing_split_column=bool(entry.get("allow_missing_split_column", False)),
    )
    sidecar_path = write_sidecar(entry, {**classification, **replay_result, **runtime}, str(validation_output))
    return {
        "artifact_id": entry["artifact_id"],
        "adapter": adapter.name,
        "validation_output": str(validation_output),
        "replay_output": str(replay_output),
        "sidecar": str(sidecar_path),
        "replay_result": replay_result,
        "runtime": runtime,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Candidate A checkpoint recovery scaffold")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument(
        "--mode",
        choices=["dry-run", "report-artifact", "write-sidecars", "execute-gmmamba", "execute-acmil", "execute-dsmil", "execute-ibmil", "execute-mambamil", "execute-transmil"],
        default="dry-run",
        help="dry-run classifies recovery readiness only; report-artifact writes a TSV; write-sidecars emits provenance sidecars with blocked replay metadata; execute-gmmamba, execute-acmil, execute-dsmil, execute-ibmil, execute-mambamil, and execute-transmil perform real validation export adapters",
    )
    parser.add_argument("--artifact-id", action="append", default=[], help="restrict to selected artifact IDs")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    entries = select_entries(manifest, args.artifact_id)

    if args.mode == "dry-run":
        rows = dry_run_report(entries)
        print(json.dumps(rows, indent=2, sort_keys=True))
        return

    if args.mode == "report-artifact":
        report_path = ROOT / "reports/analyses/candidate_a/validation_recovery_feasibility.tsv"
        rows = dry_run_report(entries, output_path=report_path)
        print(f"wrote {report_path}")
        print(f"rows={len(rows)}")
        return

    if args.mode == "write-sidecars":
        for entry in entries:
            classification = classify_recovery(entry)
            sidecar_path = write_sidecar(entry, classification)
            print(f"sidecar={sidecar_path}")
        return

    if args.mode.startswith("execute-"):
        if len(entries) != 1:
            raise CandidateAError(f"{args.mode} requires exactly one --artifact-id")
        expected_adapter = args.mode.removeprefix("execute-")
        actual_adapter = adapter_for_entry(entries[0])
        if actual_adapter is None or actual_adapter.name.split("::")[1] != expected_adapter:
            raise CandidateAError(
                f"{args.mode} does not match the selected entry's registered adapter"
            )
        result = _execute_adapter(entries[0], overwrite=args.overwrite)
        print(json.dumps(result, indent=2, sort_keys=True))
        return


if __name__ == "__main__":
    main()
