"""H3 item 8 regression tests: clean reproduction must not fall back to a stale round's
artifacts, and the generated table must match the data actually present in the target round dir.
"""
import importlib
from pathlib import Path

import pandas as pd
import pytest

import soict_siteconfound.build_tables as build_tables


REP_ROWS = [
    "M_00pct_full_support", "M_10pct_seed42", "M_20pct_seed42",
    "M_30pct_seed42", "M_50pct_seed42", "M_mixed_2miss_subsample1slide",
]


def _write_minimal_results_csv(path: Path, cabv_lower=0.1, cabv_upper=0.9):
    rows = []
    for mid in REP_ROWS:
        rows.append({
            "mask_id": mid, "pooled_acc": 0.5, "restricted_target_acc_primary": 0.5,
            "cabv_lower_primary": cabv_lower, "cabv_upper_primary": cabv_upper,
            "cabv_width_primary": cabv_upper - cabv_lower, "cabv_contains_primary": True,
        })
    pd.DataFrame(rows).to_csv(path, index=False)


def test_missing_required_e6_artifact_fails_loudly(tmp_path, monkeypatch):
    """No results/<round>/external_masking_results.csv anywhere under tmp_path -> must raise,
    never silently render an empty or stale table."""
    monkeypatch.setenv("SOICT_E6_RESULTS_DIR", "revision_v4_round_does_not_exist")
    with pytest.raises(FileNotFoundError, match="required E6 artifact not found"):
        build_tables.table_e6_masking(tmp_path)


def test_stale_round3_artifact_does_not_rescue_a_round4_run(tmp_path, monkeypatch):
    """A round-3 artifact sitting on disk must NOT be picked up when the run is asking for
    round-4 output -- this is exactly the round-3 build_tables.py fallback bug (H3 item 3)."""
    round3_dir = tmp_path / "revision_v4_round3"
    round3_dir.mkdir()
    _write_minimal_results_csv(round3_dir / "external_masking_results.csv", cabv_lower=0.111, cabv_upper=0.999)

    monkeypatch.setenv("SOICT_E6_RESULTS_DIR", "revision_v4_round4")
    with pytest.raises(FileNotFoundError):
        build_tables.table_e6_masking(tmp_path)


def test_table_reflects_exactly_the_round_directory_data(tmp_path, monkeypatch):
    """The generated LaTeX rows must match the numbers actually written to the requested round
    directory, not any other round's numbers that might also exist on disk."""
    round3_dir = tmp_path / "revision_v4_round3"
    round4_dir = tmp_path / "revision_v4_round4"
    round3_dir.mkdir()
    round4_dir.mkdir()
    _write_minimal_results_csv(round3_dir / "external_masking_results.csv", cabv_lower=0.111, cabv_upper=0.999)
    _write_minimal_results_csv(round4_dir / "external_masking_results.csv", cabv_lower=0.322, cabv_upper=0.998)

    monkeypatch.setenv("SOICT_E6_RESULTS_DIR", "revision_v4_round4")
    body = build_tables.table_e6_masking(tmp_path)
    assert "0.322" in body and "0.998" in body
    assert "0.111" not in body and "0.999" not in body
