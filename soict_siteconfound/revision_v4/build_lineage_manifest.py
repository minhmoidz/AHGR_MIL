"""Lineage manifest builder (H3 item 7, round 4).

Chains: input hashes -> config/code hashes -> result hashes -> table hashes -> manuscript/PDF,
so a reviewer can verify which exact inputs and code produced which exact numbers in the paper,
without re-running anything.

Usage: python3 soict_siteconfound/revision_v4/build_lineage_manifest.py --results-dir <dir>
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def hash_dir(paths: list[Path]) -> dict:
    out = {}
    for p in paths:
        if p.exists() and p.is_file():
            out[str(p)] = sha256_of(p)
        else:
            out[str(p)] = "MISSING"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    repo_root = Path(__file__).resolve().parents[2]

    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        git_commit = "UNKNOWN_NOT_A_GIT_REPO_OR_GIT_UNAVAILABLE"
    try:
        git_dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_root, text=True, stderr=subprocess.DEVNULL
        ).strip() != ""
    except Exception:
        git_dirty = "UNKNOWN"

    input_files = [
        repo_root / "soict_siteconfound/cache/pathorob_camelyon/train-00000-of-00001.parquet",
        repo_root / "soict_siteconfound/cache/pathorob_camelyon/resnet50_features.npz",
    ]
    code_files = [
        repo_root / "soict_siteconfound/revision_v4/e6_camelyon_protocol.py",
        repo_root / "soict_siteconfound/revision_v4/e7_simulation_calibration.py",
        repo_root / "soict_siteconfound/revision_v4/run_e8_experiment.py",
        repo_root / "soict_siteconfound/revision_v4/budgeted_audit.py",
        repo_root / "soict_siteconfound/revision_v4/finite_reference_weights.py",
        repo_root / "soict_siteconfound/revision_v4/confidence_set_engine.py",
        repo_root / "soict_siteconfound/revision_v4/build_provenance_manifest.py",
        repo_root / "soict_siteconfound/build_tables.py",
    ]
    result_files = sorted(results_dir.glob("*.csv")) + sorted(results_dir.glob("*.parquet")) + sorted(results_dir.glob("*.json"))
    table_files = sorted((repo_root / "soict_siteconfound/manuscript/tables").glob("tab_e6*.tex"))
    pdf_file = repo_root / "soict_siteconfound/manuscript/paper.pdf"

    manifest = {
        "built_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "git_commit": git_commit,
        "git_working_tree_dirty": git_dirty,
        "results_dir": str(results_dir),
        "1_input_hashes": hash_dir(input_files),
        "2_code_hashes": hash_dir(code_files),
        "3_result_hashes": hash_dir(result_files),
        "4_table_hashes": hash_dir(table_files),
        "5_manuscript_pdf": hash_dir([pdf_file]),
        "note": (
            "result_hashes are the artifacts this specific run wrote to results_dir; "
            "table_hashes/manuscript_pdf are only meaningful AFTER build_tables.py and tectonic "
            "have been re-run against this results_dir -- if this manifest is built immediately "
            "after the E6/E7/E8 stage and before `tables`, those two sections reflect whatever "
            "PDF/tables existed on disk at manifest-build time, not necessarily generated from "
            "this run's results. Re-run this script after `tables`+PDF compile for a fully "
            "closed-loop lineage record."
        ),
    }

    out_path = Path(args.out) if args.out else results_dir / "lineage_manifest.json"
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote lineage manifest to {out_path}")
    print(f"git_commit={git_commit} dirty={git_dirty}")


if __name__ == "__main__":
    main()
