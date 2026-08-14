#!/usr/bin/env python3
"""Manifest-driven exploratory Candidate A pipeline.

This pipeline is read-mostly and operates only on the locked manifest plus frozen
historical prediction artifacts. It never writes below results/, Meta_Ours/,
splits/, dsmil-wsi/, or research_os/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path("/home/minhtt/Gmmamba_ours")
if str(ROOT / "reports/analyses") not in sys.path:
    sys.path.insert(0, str(ROOT / "reports/analyses"))

from candidate_a_core import (
    PREDECLARED_COVERAGES,
    PredictionData,
    align_predictions,
    aurc,
    base_metrics,
    concatenate_predictions,
    load_prediction_file,
    metric_accessor,
    paired_bootstrap_delta,
    selective_metrics,
    sha256_file,
    stable_json_hash,
    validate_against_split,
    validate_patient_separation,
    write_tsv,
)

MANIFEST_PATH = ROOT / "reports/analyses/candidate_a_manifest.yaml"
OUTPUT_DIR = ROOT / "reports/analyses/candidate_a"

PAIRWISE_BASELINES = {
    "TCGA-ESCA": ["GMMamba", "ACMIL", "MambaMIL", "DSMIL", "TransMIL", "IBMIL"],
    "TCGA-ESCA-152": ["DSMIL", "ACMIL", "IBMIL"],
    "TCGA-Lung": ["GMMamba", "ACMIL", "MambaMIL", "DSMIL", "TransMIL", "IBMIL"],
}
PROTOCOL_TO_DATASET = {
    "direct-root-esca156": "TCGA-ESCA",
    "direct-root-esca152": "TCGA-ESCA-152",
    "direct-root-lung647": "TCGA-Lung",
}


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        manifest = yaml.safe_load(handle)
    if not isinstance(manifest, dict) or "entries" not in manifest:
        raise ValueError(f"invalid manifest format: {path}")
    return manifest


def _read_split_frame(split_path: str | None):
    import pandas as pd

    if not split_path:
        return None
    path = Path(split_path)
    if not path.exists():
        return None
    return pd.read_csv(path)


def _entry_key(entry: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(entry["protocol_family"]),
        str(entry["protocol_id"]),
        str(entry["method"]),
        str(entry["variant"]),
    )


def _safe_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def resolve_validation_prediction_path(entry: dict[str, Any]) -> str | None:
    path_str = entry.get("validation_prediction_path")
    if path_str and Path(path_str).exists():
        return path_str
    gen_path = OUTPUT_DIR / "generated_predictions" / f"{entry['artifact_id']}.validation.csv"
    provenance_path = OUTPUT_DIR / "generated_predictions" / f"{entry['artifact_id']}.provenance.json"
    if gen_path.exists() and provenance_path.exists():
        try:
            prov = json.loads(provenance_path.read_text(encoding="utf-8"))
            if prov.get("replay_result", {}).get("status") == "READY":
                return str(gen_path)
        except Exception:
            pass
    return None


def audit_manifest_entries(
    manifest: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, PredictionData]]:
    audit_rows: list[dict[str, Any]] = []
    available_entries: list[dict[str, Any]] = []
    loaded_predictions: dict[str, PredictionData] = {}

    for entry in manifest["entries"]:
        val_path = resolve_validation_prediction_path(entry)
        row = {
            "artifact_id": entry["artifact_id"],
            "protocol_family": entry["protocol_family"],
            "protocol_id": entry["protocol_id"],
            "dataset": entry["dataset"],
            "fold": entry["fold"],
            "seed": entry["seed"],
            "method": entry["method"],
            "variant": entry["variant"],
            "availability": entry["availability"],
            "evidence_class": entry["evidence_class"],
            "split_path": entry.get("split_path"),
            "config_path": entry.get("config_path"),
            "checkpoint_path": entry.get("checkpoint_path"),
            "test_prediction_path": entry.get("test_prediction_path"),
            "validation_prediction_path": val_path,
            "expected_test_rows": entry.get("expected_test_rows"),
            "expected_val_rows": entry.get("expected_val_rows"),
            "status": "BLOCKED",
            "blocker": "",
            "saved_prediction_disagreements": "",
            "n_rows": "",
            "split_hash": "",
            "prediction_hash": "",
        }
        try:
            if entry["availability"] != "available":
                raise ValueError(entry.get("exclusion_reason") or "artifact unavailable")
            prediction_path = Path(entry["test_prediction_path"])
            data = load_prediction_file(
                prediction_path,
                n_classes=int(entry["n_classes"]),
                expected_split="test",
                allow_missing_split_column=bool(entry.get("allow_missing_split_column", False)),
                strict_saved_predictions=True,
            )
            split_frame = _read_split_frame(entry.get("split_path"))
            if split_frame is None:
                raise ValueError("missing split file for audit")
            membership = validate_against_split(data, split_frame, expected_split="test")
            separation = validate_patient_separation(split_frame)
            expected_rows = _safe_int(entry.get("expected_test_rows"))
            if expected_rows is not None and expected_rows != membership["observed_rows"]:
                raise ValueError(
                    f"expected_test_rows={expected_rows} but observed_rows={membership['observed_rows']}"
                )
            row.update(
                {
                    "status": "READY",
                    "n_rows": membership["observed_rows"],
                    "saved_prediction_disagreements": data.saved_prediction_disagreements,
                    "split_hash": sha256_file(Path(entry["split_path"])),
                    "prediction_hash": sha256_file(prediction_path),
                    "patient_column_present": separation["patient_column_present"],
                    "val_test_patient_overlap": separation["val_test_patient_overlap"],
                }
            )
            available_entries.append(entry)
            loaded_predictions[entry["artifact_id"]] = data
        except Exception as exc:  # deliberate broad catch for audit reporting
            row["blocker"] = str(exc)
        audit_rows.append(row)
    return audit_rows, available_entries, loaded_predictions


def protocol_matrix_rows(manifest: dict[str, Any], audit_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    audit_by_id = {row["artifact_id"]: row for row in audit_rows}
    rows = []
    for entry in manifest["entries"]:
        audit = audit_by_id[entry["artifact_id"]]
        rows.append(
            {
                "artifact_id": entry["artifact_id"],
                "protocol_family": entry["protocol_family"],
                "protocol_id": entry["protocol_id"],
                "dataset": entry["dataset"],
                "cohort_size": entry["cohort_size"],
                "split_universe": entry["split_universe"],
                "fold": entry["fold"],
                "seed": entry["seed"],
                "method": entry["method"],
                "variant": entry["variant"],
                "evidence_class": entry["evidence_class"],
                "availability": entry["availability"],
                "status": audit["status"],
                "split_path": entry.get("split_path"),
                "config_path": entry.get("config_path"),
                "checkpoint_path": entry.get("checkpoint_path"),
                "checkpoint_kind": entry.get("checkpoint_kind"),
                "test_prediction_path": entry.get("test_prediction_path"),
                "validation_prediction_path": entry.get("validation_prediction_path"),
                "expected_test_rows": entry.get("expected_test_rows"),
                "expected_val_rows": entry.get("expected_val_rows"),
                "runner": entry.get("runner"),
                "evaluator": entry.get("evaluator"),
                "exclusion_reason": entry.get("exclusion_reason"),
                "notes": entry.get("notes"),
            }
        )
    return rows


def exclusions_rows(manifest: dict[str, Any], audit_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    audit_by_id = {row["artifact_id"]: row for row in audit_rows}
    rows = []
    for entry in manifest["entries"]:
        audit = audit_by_id[entry["artifact_id"]]
        if entry["availability"] != "available" or audit["status"] != "READY":
            rows.append(
                {
                    "artifact_id": entry["artifact_id"],
                    "protocol_id": entry["protocol_id"],
                    "dataset": entry["dataset"],
                    "fold": entry["fold"],
                    "method": entry["method"],
                    "variant": entry["variant"],
                    "availability": entry["availability"],
                    "audit_status": audit["status"],
                    "reason": entry.get("exclusion_reason") or audit.get("blocker") or "blocked",
                }
            )
    return rows


def fold_metric_rows(
    available_entries: list[dict[str, Any]],
    loaded_predictions: dict[str, PredictionData],
) -> list[dict[str, Any]]:
    rows = []
    for entry in sorted(
        available_entries,
        key=lambda item: (item["protocol_family"], item["protocol_id"], item["method"], item["variant"], str(item["fold"])),
    ):
        data = loaded_predictions[entry["artifact_id"]]
        metrics = base_metrics(data.labels, data.probabilities)
        rows.append(
            {
                "artifact_id": entry["artifact_id"],
                "protocol_family": entry["protocol_family"],
                "protocol_id": entry["protocol_id"],
                "dataset": entry["dataset"],
                "fold": entry["fold"],
                "seed": entry["seed"],
                "method": entry["method"],
                "variant": entry["variant"],
                **metrics,
            }
        )
    return rows


def _group_complete(entries: list[dict[str, Any]]) -> bool:
    folds = {_safe_int(entry.get("fold")) for entry in entries}
    return folds == {0, 1, 2, 3, 4}


def pooled_metric_rows(
    available_entries: list[dict[str, Any]],
    loaded_predictions: dict[str, PredictionData],
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, str, str], PredictionData]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for entry in available_entries:
        grouped.setdefault(_entry_key(entry), []).append(entry)

    rows = []
    pooled_predictions: dict[tuple[str, str, str, str], PredictionData] = {}
    for key, entries in sorted(grouped.items()):
        protocol_family, protocol_id, method, variant = key
        entries = sorted(
            entries,
            key=lambda item: _safe_int(item.get("fold")) if _safe_int(item.get("fold")) is not None else 999,
        )
        if not _group_complete(entries):
            continue
        combined = concatenate_predictions(
            [loaded_predictions[entry["artifact_id"]] for entry in entries],
            synthetic_path=Path(f"{protocol_id}-{method}-{variant}-pooled"),
        )
        pooled_predictions[key] = combined
        metrics = base_metrics(combined.labels, combined.probabilities)
        rows.append(
            {
                "protocol_family": protocol_family,
                "protocol_id": protocol_id,
                "dataset": entries[0]["dataset"],
                "method": method,
                "variant": variant,
                "n_folds": len(entries),
                "folds": ",".join(str(entry["fold"]) for entry in entries),
                **metrics,
            }
        )
    return rows, pooled_predictions


def selective_rows(
    available_entries: list[dict[str, Any]],
    loaded_predictions: dict[str, PredictionData],
) -> list[dict[str, Any]]:
    rows = []
    for entry in sorted(
        available_entries,
        key=lambda item: (item["protocol_family"], item["protocol_id"], item["method"], item["variant"], str(item["fold"])),
    ):
        data = loaded_predictions[entry["artifact_id"]]
        for row in selective_metrics(data, coverages=PREDECLARED_COVERAGES):
            rows.append(
                {
                    "artifact_id": entry["artifact_id"],
                    "protocol_family": entry["protocol_family"],
                    "protocol_id": entry["protocol_id"],
                    "dataset": entry["dataset"],
                    "fold": entry["fold"],
                    "seed": entry["seed"],
                    "method": entry["method"],
                    "variant": entry["variant"],
                    **row,
                }
            )
    return rows


def paired_comparison_rows(
    pooled_predictions: dict[tuple[str, str, str, str], PredictionData],
    *,
    n_boot: int,
) -> list[dict[str, Any]]:
    rows = []
    for protocol_id, dataset_name in PROTOCOL_TO_DATASET.items():
        ours_key = ("Direct", protocol_id, "Ours-GMMamba", "v_temp2_cga_ls_cls")
        if ours_key not in pooled_predictions:
            continue
        ours_data = pooled_predictions[ours_key]
        for baseline in PAIRWISE_BASELINES[dataset_name]:
            baseline_key = ("Direct", protocol_id, baseline, "base")
            if baseline_key not in pooled_predictions:
                continue
            baseline_data = pooled_predictions[baseline_key]
            aligned_ours, aligned_base = align_predictions(ours_data, baseline_data)
            for metric_name, coverage in [
                ("aurc", None),
                ("risk", 0.70),
                ("risk", 0.80),
                ("risk", 0.90),
                ("risk", 0.95),
                ("nll", None),
                ("ece10_toplabel", None),
                ("brier", None),
            ]:
                accessor = metric_accessor(metric_name, coverage=coverage)
                result = paired_bootstrap_delta(
                    aligned_ours,
                    aligned_base,
                    accessor,
                    n_boot=n_boot,
                    seed=42,
                )
                rows.append(
                    {
                        "dataset": dataset_name,
                        "protocol_id": protocol_id,
                        "method_a": "Ours-GMMamba/v_temp2_cga_ls_cls",
                        "method_b": baseline,
                        "metric": metric_name,
                        "coverage": coverage if coverage is not None else "",
                        "observed_delta_a_minus_b": result.observed_delta,
                        "ci_low": result.ci_low,
                        "ci_high": result.ci_high,
                        "valid_replicates": result.valid_replicates,
                    }
                )
    return rows


def metric_contract_payload(manifest: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "candidate": "Candidate A",
        "status": "exploratory",
        "manifest_path": str(MANIFEST_PATH),
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "probability_contract": {
            "binary": "canonicalize to [1-p, p] from prob/probability/prob_1 aliases; aliases must agree",
            "multiclass": "require contiguous prob_0..prob_C-1 without silent renormalization",
            "prediction_rule": "binary p1>=0.5; multiclass argmax with lowest-index ties",
        },
        "metrics": {
            "auroc": "binary positive-class probability; multiclass macro OVR",
            "auprc": "binary positive-class probability; multiclass macro OVR",
            "ece10_toplabel": "top-label confidence vs correctness with 10 equal-width bins",
            "binary_brier": "mean((p1-y)^2)",
            "multiclass_brier": "mean(sum_c (p_c-y_c)^2)",
            "nll": "log loss with clipping only for logarithms at 1e-15",
            "aurc": "mean cumulative empirical risk over retained counts 1..n",
        },
        "selectors": {
            "primary": "msp",
            "secondary": ["margin", "neg_entropy"],
            "binary_selector_equivalence": "reported diagnostically; not treated as independent baselines",
        },
        "coverages": list(PREDECLARED_COVERAGES),
        "aggregate": "primary pooled 5-fold OOF, secondary fold mean + population std",
        "analysis_class": "EXPLORATORY / DIAGNOSTIC ONLY",
    }
    payload["payload_sha256"] = stable_json_hash(payload)
    return payload


def gate_status_payload(
    manifest: dict[str, Any],
    audit_rows: list[dict[str, Any]],
    pooled_rows: list[dict[str, Any]],
    exclusions: list[dict[str, Any]],
) -> dict[str, Any]:
    recovered_val_count = sum(
        1 for entry in manifest["entries"] if resolve_validation_prediction_path(entry) is not None
    )
    blocked_validation = recovered_val_count == 0
    val_reason = (
        f"{recovered_val_count} validation prediction sidecars recovered via replay-verified checkpoint export"
        if not blocked_validation
        else "no saved validation_prediction_path entries in manifest; checkpoint-only recovery required"
    )
    next_action = (
        "fit per-fold validation temperature scaling and produce confirmatory Candidate A report"
        if not blocked_validation
        else "run checkpoint_prediction_export.py in report-artifact mode, then implement replay-verified validation export adapters"
    )
    direct_esca_row = next(
        (
            row
            for row in pooled_rows
            if row["protocol_id"] == "direct-root-esca156"
            and row["method"] == "Ours-GMMamba"
            and row["variant"] == "v_temp2_cga_ls_cls"
        ),
        None,
    )
    direct_lung_row = next(
        (
            row
            for row in pooled_rows
            if row["protocol_id"] == "direct-root-lung647"
            and row["method"] == "Ours-GMMamba"
            and row["variant"] == "v_temp2_cga_ls_cls"
        ),
        None,
    )
    return {
        "candidate": "Candidate A",
        "status": "EXPLORATORY",
        "validation_recovery_blocked": blocked_validation,
        "validation_recovery_reason": val_reason,
        "recovered_validation_count": recovered_val_count,
        "available_rows": sum(1 for row in audit_rows if row["status"] == "READY"),
        "blocked_rows": sum(1 for row in audit_rows if row["status"] != "READY"),
        "exclusion_count": len(exclusions),
        "esca_primary_row": direct_esca_row,
        "lung_stress_row": direct_lung_row,
        "next_required_action": next_action,
    }


def write_gate_report(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# Candidate A Exploratory Gate Status",
        "",
        "Status: EXPLORATORY / DIAGNOSTIC ONLY",
        "",
        f"- Available audited rows: {payload['available_rows']}",
        f"- Blocked rows: {payload['blocked_rows']}",
        f"- Exclusions/unavailable rows: {payload['exclusion_count']}",
        f"- Validation recovery blocked: {payload['validation_recovery_blocked']}",
        f"- Reason: {payload['validation_recovery_reason']}",
        "",
        "This gate report does not permit confirmatory claims. It only summarizes whether the locked exploratory Candidate A pipeline can proceed to checkpoint-only validation recovery.",
        "",
        f"Next required action: {payload['next_required_action']}",
        "",
    ]
    if payload.get("esca_primary_row"):
        row = payload["esca_primary_row"]
        lines.extend(
            [
                "## Direct ESCA pooled row for Ours",
                "",
                f"- AUROC: {row['auroc']}",
                f"- AUPRC: {row['auprc']}",
                f"- ECE10: {row['ece10_toplabel']}",
                f"- Brier: {row['brier']}",
                f"- NLL: {row['nll']}",
                "",
            ]
        )
    if payload.get("lung_stress_row"):
        row = payload["lung_stress_row"]
        lines.extend(
            [
                "## Direct Lung pooled row for Ours",
                "",
                f"- AUROC: {row['auroc']}",
                f"- AUPRC: {row['auprc']}",
                f"- ECE10: {row['ece10_toplabel']}",
                f"- Brier: {row['brier']}",
                f"- NLL: {row['nll']}",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def run_pipeline(*, n_boot: int = 2000) -> dict[str, Any]:
    manifest = load_manifest(MANIFEST_PATH)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    audit_rows, available_entries, loaded_predictions = audit_manifest_entries(manifest)
    protocol_rows = protocol_matrix_rows(manifest, audit_rows)
    exclusion_rows = exclusions_rows(manifest, audit_rows)
    fold_rows = fold_metric_rows(available_entries, loaded_predictions)
    pooled_rows, pooled_predictions = pooled_metric_rows(available_entries, loaded_predictions)
    selective_metric_rows = selective_rows(available_entries, loaded_predictions)
    pairwise_rows = paired_comparison_rows(pooled_predictions, n_boot=n_boot)
    metric_contract = metric_contract_payload(manifest)
    gate_payload = gate_status_payload(manifest, audit_rows, pooled_rows, exclusion_rows)

    write_tsv(OUTPUT_DIR / "artifact_audit.tsv", audit_rows)
    write_tsv(OUTPUT_DIR / "protocol_matrix.tsv", protocol_rows)
    write_tsv(OUTPUT_DIR / "exclusions.tsv", exclusion_rows)
    write_tsv(OUTPUT_DIR / "fold_metrics.tsv", fold_rows)
    write_tsv(OUTPUT_DIR / "pooled_oof_metrics.tsv", pooled_rows)
    write_tsv(OUTPUT_DIR / "risk_coverage.tsv", selective_metric_rows)
    write_tsv(OUTPUT_DIR / "paired_bootstrap.tsv", pairwise_rows)
    (OUTPUT_DIR / "metric_contract.json").write_text(
        json.dumps(metric_contract, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (OUTPUT_DIR / "gate_status.json").write_text(
        json.dumps(gate_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_gate_report(gate_payload, OUTPUT_DIR / "candidate_a_gate_report.md")

    output_hashes = {}
    for filename in [
        "artifact_audit.tsv",
        "protocol_matrix.tsv",
        "exclusions.tsv",
        "fold_metrics.tsv",
        "pooled_oof_metrics.tsv",
        "risk_coverage.tsv",
        "paired_bootstrap.tsv",
        "metric_contract.json",
        "gate_status.json",
        "candidate_a_gate_report.md",
    ]:
        output_hashes[filename] = sha256_file(OUTPUT_DIR / filename)

    summary = {
        "manifest_sha256": sha256_file(MANIFEST_PATH),
        "available_entries": len(available_entries),
        "blocked_entries": sum(1 for row in audit_rows if row["status"] != "READY"),
        "pooled_rows": len(pooled_rows),
        "risk_rows": len(selective_metric_rows),
        "paired_rows": len(pairwise_rows),
        "paired_bootstrap_replicates": n_boot,
        "output_hashes": output_hashes,
    }
    (OUTPUT_DIR / "run_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the exploratory Candidate A pipeline")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--n-boot", type=int, default=2000, help="paired bootstrap replicates (default: 2000)")
    args = parser.parse_args()
    if args.manifest != MANIFEST_PATH:
        raise CandidateAError("custom manifests are not implemented in this pipeline entrypoint")
    if args.n_boot < 10:
        raise CandidateAError("--n-boot must be at least 10")
    summary = run_pipeline(n_boot=args.n_boot)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
