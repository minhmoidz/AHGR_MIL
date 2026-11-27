"""Audit whether Patho-Bench tasks disclose source-domain metadata for CABV."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd
import yaml


DOMAIN_TERMS = ("medical_center", "center", "centre", "institution", "scanner",
                "acquisition_site", "source_domain", "hospital")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--out-dir", default="soict_siteconfound/results/pathobench_readiness")
    args = ap.parse_args()
    root = Path(args.repo_root); rows = []
    for path in sorted(root.glob("*/*/k=all.tsv")):
        config_path = path.parent / "config.yaml"
        frame = pd.read_csv(path, sep="\t", nrows=5)
        config = yaml.safe_load(config_path.read_text())
        columns = list(frame.columns)
        domain_columns = [column for column in columns
                          if str(column).lower() in DOMAIN_TERMS]
        misleading = [column for column in columns
                      if "site" in str(column).lower() and column not in domain_columns]
        rows.append({
            "dataset": path.parent.parent.name, "task": path.parent.name,
            "n_rows": sum(1 for _ in open(path, "rb")) - 1,
            "sample_col": config.get("sample_col"),
            "task_col": config.get("task_col"),
            "domain_columns": ";".join(domain_columns),
            "excluded_site_like_columns": ";".join(misleading),
            "cabv_ready": bool(domain_columns),
            "reason": ("SOURCE-DOMAIN-METADATA-PRESENT" if domain_columns else
                       "SOURCE-DOMAIN-METADATA-NOT-DISCLOSED"),
            "split_sha256": sha256(path),
        })
    tasks = pd.DataFrame(rows)
    output = Path(args.out_dir); output.mkdir(parents=True, exist_ok=True)
    tasks.to_csv(output / "task_readiness.csv", index=False)
    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    summary = {
        "source": "https://huggingface.co/datasets/MahmoodLab/Patho-Bench",
        "commit": commit,
        "n_datasets": int(tasks.dataset.nunique()),
        "n_tasks": int(len(tasks)),
        "n_cabv_ready_tasks": int(tasks.cabv_ready.sum()),
        "n_tasks_without_source_domain_metadata": int((~tasks.cabv_ready).sum()),
        "excluded_anatomic_site_fields": sorted(set(
            value for cell in tasks.excluded_site_like_columns for value in cell.split(";")
            if value
        )),
        "interpretation": (
            "Split labels alone cannot support a site-label audit. This is a "
            "metadata-disclosure finding, not evidence that the datasets are confounded."
        ),
    }
    with open(output / "summary.json", "w") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
