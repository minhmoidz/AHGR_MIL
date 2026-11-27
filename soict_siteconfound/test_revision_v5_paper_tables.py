"""End-to-end regression test for the v5 manuscript table CLI."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_v5_table_cli_reads_frozen_artifacts_and_emits_expected_values(tmp_path: Path) -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "soict_siteconfound.revision_v5.build_paper_tables_v5",
            "--output-dir",
            str(tmp_path),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    encoders = (tmp_path / "tab_v5_encoders.tex").read_text()
    audit = (tmp_path / "tab_v5_audit.tex").read_text()
    manifest = json.loads((tmp_path / "tab_v5_manifest.json").read_text())
    assert "ImageNet ResNet-50 & 0.948 & 0.911 & 0.932" in encoders
    assert "Phikon & 0.965 & 0.964 & 0.962" in encoders
    assert "5 & 252 & 0.2847 & 0.2898 & 0.3110 & 0.3192" in audit
    assert len(manifest["inputs"]) == 4 and len(manifest["outputs"]) == 2
