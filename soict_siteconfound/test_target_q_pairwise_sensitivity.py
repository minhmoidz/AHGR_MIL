import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "soict_siteconfound" / "results" / "revision_target_q"


def test_target_family_and_fixed_frozen_results():
    summary = pd.read_csv(OUT / "target_summary.csv").set_index("target_name")
    pairs = pd.read_csv(OUT / "pairwise_target_sensitivity.csv")

    assert np.isclose(summary.loc["Q_obs_raw", "registry_missing_mass"], 0.0)
    assert np.isclose(summary.loc["Q_uniform_raw", "registry_missing_mass"], 0.5)
    for alpha in (0.25, 0.50, 0.75):
        row = summary.loc[f"Q_alpha_{alpha:.2f}_raw"]
        assert np.isclose(row.registry_missing_mass, alpha * 0.5)

    assert np.isclose(
        summary.loc["Q_uniform_institution", "registry_missing_mass"],
        0.1707317073170732,
    )
    assert (summary.resolved_pairs == 0).all()
    assert (summary.total_pairs == 3).all()
    assert pairs.lower.le(pairs.upper).all()
    assert pairs.observed_contribution.between(pairs.lower, pairs.upper).all()


def test_bounded_brier_utility_and_manifest():
    utility = pd.read_csv(OUT / "bounded_utility_sensitivity.csv")
    assert set(utility.metric) == {"brier_utility_1_minus_squared_error"}
    assert utility.observed_contribution.between(-1.0, 1.0).all()
    assert utility.lower.le(utility.observed_contribution).all()
    assert utility.upper.ge(utility.observed_contribution).all()
    assert set(utility.support_decision) == {"UNRESOLVED"}

    manifest = json.loads((OUT / "manifest.json").read_text())
    assert manifest["status"].startswith("post-hoc sensitivity")
    assert manifest["margin"] == 0.01
    assert manifest["fold_weighting"] == "patient_count"
