"""Write v5 lineage hashes without mutating any experimental input."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    paths = [
        "soict_siteconfound/revision_v5/e8_multimask_config.json",
        "soict_siteconfound/revision_v5/run_e8_multimask.py",
        "soict_siteconfound/revision_v5/aggregate_e8_chunks.py",
        "soict_siteconfound/revision_v5/phikon_config.json",
        "soict_siteconfound/revision_v5/extract_phikon_features.py",
        "soict_siteconfound/revision_v5/run_phikon_external.py",
        "soict_siteconfound/results/revision_v5/e8_final_verified/aggregate_manifest.json",
        "soict_siteconfound/results/revision_v5/w2_phikon/final_verified/run_manifest.json",
        "soict_siteconfound/results/revision_v5/w2_phikon/final_repro_20260911/run_manifest.json",
        "soict_siteconfound/revision_v5/paper.tex",
        "soict_siteconfound/revision_v5/paper.pdf",
    ]
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    out = {
        "schema_version": "cabv-v5-lineage-1.0",
        "git_commit": git_commit,
        "worktree_dirty": dirty,
        "sha256": {p: sha256(ROOT / p) for p in paths},
        "note": "Dirty state is recorded because this shared workspace contains unrelated work; the listed paths are the v5 lineage inputs and outputs.",
    }
    target = ROOT / "soict_siteconfound/revision_v5/LINEAGE_MANIFEST.json"
    target.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
