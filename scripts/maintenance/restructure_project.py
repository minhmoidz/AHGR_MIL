#!/usr/bin/env python3
"""Safe project restructuring helper for Gmmamba_ours.

Default mode is DRY RUN. It prints the exact moves/symlinks/cache removals it would perform.
Use --apply only after reviewing the plan and confirming the current archive manifest exists.

This script intentionally does not delete data/, results/, data_cache/, logs/, checkpoints,
Meta_Ours/, or dsmil-wsi.
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RESEARCH_OS_FILES = [
    "project_state.md",
    "results.tsv",
    "evidence_ledger.md",
    "experiment_matrix.md",
    "experiment_notes.md",
    "failed_runs.md",
    "best_result.md",
    "experiment-plan.md",
]

AUDIT_REPORTS = [
    "GRACE_MIL_Q1_READINESS_AUDIT_V2.md",
    "GRACE_MIL_RESEARCH_DIRECTION_V1.md",
    "OFFICIAL_PRE_GRACE_RESULTS.md",
    "DAY1_EVIDENCE_AUDIT_REPORT.md",
    "DAY1_5_SPLIT_CALIBRATION_AUDIT_REPORT.md",
    "SNAPSHOT_2026-07-08.md",
    "CAMELYON16_UNI_READINESS_REPORT.md",
    "RESNET18_VS_UNI_FAILURE_ANALYSIS.md",
    "comprehensive_benchmark_report.md",
]

AUDIT_TABLES = [
    "DAY1_EVIDENCE_AUDIT.csv",
    "DAY1_EVIDENCE_SUMMARY.csv",
    "DAY1_CORE_DELTAS.csv",
    "DAY1_PHASE_SUMMARY.csv",
    "DAY1_LUNG_PHASE_SUMMARY.csv",
    "DAY1_5_SPLIT_LEAKAGE_AUDIT.csv",
    "DAY1_5_CALIBRATION_AUDIT.csv",
    "DAY1_5_CALIBRATION_SUMMARY.csv",
    "CAMELYON16_UNI_HF_FILE_AUDIT.csv",
    "official_prediction_inventory.tsv",
]

ANALYSIS_ARTIFACTS = [
    "selective_prediction_analysis.py",
    "selective_prediction_report.md",
    "selective_prediction_summary.tsv",
    "selective_prediction_aggregate.tsv",
    "risk_coverage_summary.tsv",
    "high_confidence_wrong_summary.tsv",
    "calibration_after_abstention.tsv",
    "temperature_scaling_analysis.py",
    "temperature_scaling_report.md",
    "temperature_scaling_summary.tsv",
]

MANUSCRIPT_ARTIFACTS = [
    "conference_101719.tex",
    "conference_101719.pdf",
    "PAPER_WRITING_AGENT_PROMPT.md",
]

RUN_SCRIPTS = [
    "run_one_baseline_esca.sh",
    "run_one_baseline_lung.sh",
    "run_ours_after_gmmamba.sh",
    "run_ours_gmmamba_dataset.sh",
    "run_gmmamba_dataset.sh",
    "run_er_cls_controlled.sh",
    "run_cga_cls_lung_parallel.sh",
    "run_cga_cls_ablation.sh",
    "run_cga_cls_parallel.sh",
    "run_cga_cls_controlled.sh",
    "run_esca_156_retrain.sh",
    "run_parallel_esca.sh",
]

COLLECT_SCRIPTS = [
    "collect_er_cls_results.sh",
    "collect_cga_cls_results.sh",
]

MAINTENANCE_FILES = [
    "resume_download.sh",
    "precache_groupings.py",
]

AUDIT_CODE = [
    "common_evaluator.py",
    "audit_metrics.py",
]

OPTIONAL_RUN_CODE = [
    "run_esca.py",
]

DIRECTORIES = [
    "research_os",
    "reports/audits/tables",
    "reports/analyses",
    "reports/manuscript",
    "scripts/run/deprecated",
    "scripts/collect",
    "scripts/audit",
    "scripts/maintenance",
    "experiments/registry",
    "experiments/manifests",
    "experiments/runbooks",
    "archive/deprecated",
]


def build_moves() -> list[tuple[str, str]]:
    moves: list[tuple[str, str]] = []
    moves += [(name, f"research_os/{name}") for name in RESEARCH_OS_FILES]
    moves += [(name, f"reports/audits/{name}") for name in AUDIT_REPORTS]
    moves += [(name, f"reports/audits/tables/{name}") for name in AUDIT_TABLES]
    moves += [(name, f"reports/analyses/{name}") for name in ANALYSIS_ARTIFACTS]
    moves += [(name, f"reports/manuscript/{name}") for name in MANUSCRIPT_ARTIFACTS]
    moves += [(name, f"scripts/run/{name}") for name in RUN_SCRIPTS]
    moves += [(name, f"scripts/collect/{name}") for name in COLLECT_SCRIPTS]
    moves += [(name, f"scripts/maintenance/{name}") for name in MAINTENANCE_FILES]
    moves += [(name, f"scripts/audit/{name}") for name in AUDIT_CODE]
    moves += [(name, f"scripts/run/{name}") for name in OPTIONAL_RUN_CODE]
    moves += [("run_m4_tournament.sh", "scripts/run/deprecated/run_m4_tournament.sh")]
    return moves


def latest_cleanup_archive() -> Path | None:
    archive_dir = ROOT / "archive"
    if not archive_dir.exists():
        return None
    candidates = sorted(p for p in archive_dir.glob("cleanup_*") if p.is_dir())
    return candidates[-1] if candidates else None


def ensure_freeze_exists() -> None:
    latest = latest_cleanup_archive()
    required = [
        "MANIFEST.tsv",
        "CHECKSUMS.sha256",
        "git_status_root.txt",
        "git_status_Meta_Ours.txt",
        "git_status_dsmil-wsi.txt",
        "ignored_artifact_inventory.tsv",
        "result_evidence_inventory.tsv",
    ]
    if latest is None:
        raise SystemExit("No archive/cleanup_* freeze directory found. Run Phase 1 freeze first.")
    missing = [name for name in required if not (latest / name).exists()]
    if missing:
        raise SystemExit(f"Latest freeze directory {latest} is missing: {', '.join(missing)}")


def print_action(kind: str, source: Path, target: Path | None = None) -> None:
    if target is None:
        print(f"{kind}: {source.relative_to(ROOT)}")
    else:
        print(f"{kind}: {source.relative_to(ROOT)} -> {target.relative_to(ROOT)}")


def move_or_report(src_rel: str, dst_rel: str, apply: bool) -> None:
    src = ROOT / src_rel
    dst = ROOT / dst_rel
    if not src.exists() and not src.is_symlink():
        print(f"SKIP missing: {src_rel}")
        return
    if dst.exists() or dst.is_symlink():
        print(f"SKIP destination exists: {src_rel} -> {dst_rel}")
        return
    print_action("MOVE", src, dst)
    if apply:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))


def create_compat_symlink(name: str, apply: bool) -> None:
    link = ROOT / name
    target = Path("research_os") / name
    target_abs = ROOT / target
    if not target_abs.exists():
        print(f"SKIP compat symlink target missing: {target}")
        return
    if link.exists() or link.is_symlink():
        print(f"SKIP compat symlink exists: {name}")
        return
    print(f"SYMLINK: {name} -> {target}")
    if apply:
        link.symlink_to(target)


def remove_cache_or_report(path: Path, apply: bool) -> None:
    if not path.exists():
        return
    print_action("REMOVE_CACHE", path)
    if apply:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="actually perform moves/symlinks/cache cleanup")
    parser.add_argument("--remove-caches", action="store_true", help="remove only generated caches and accidental tilde dir")
    args = parser.parse_args()

    ensure_freeze_exists()

    print(f"ROOT: {ROOT}")
    print(f"MODE: {'APPLY' if args.apply else 'DRY RUN'}")

    for rel in DIRECTORIES:
        path = ROOT / rel
        print_action("ENSURE_DIR", path)
        if args.apply:
            path.mkdir(parents=True, exist_ok=True)

    for src_rel, dst_rel in build_moves():
        move_or_report(src_rel, dst_rel, args.apply)

    for name in RESEARCH_OS_FILES:
        create_compat_symlink(name, args.apply)

    if args.remove_caches:
        for path in ROOT.rglob("__pycache__"):
            if path.is_dir():
                remove_cache_or_report(path, args.apply)
        for rel in ["Meta_Ours/.pytest_cache", "~"]:
            remove_cache_or_report(ROOT / rel, args.apply)

    print("Done.")


if __name__ == "__main__":
    main()
