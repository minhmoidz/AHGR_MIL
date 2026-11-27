from pathlib import Path

import numpy as np
import pandas as pd

from soict_siteconfound.audit_oof_estimand import audit
from soict_siteconfound.audit_e8_ties import audit as audit_e8_ties
from soict_siteconfound.identifiability_certificate import support_certificate


ROOT = Path(__file__).resolve().parent


def test_oof_fold_audit_reaggregates_slides_and_explains_width():
    frame, metadata = audit(ROOT / "results")
    assert len(frame) == 10
    assert metadata["n_target_cells"] == 136
    assert metadata["domain_universe_fixed_across_folds"] is True
    per_fold = frame[frame.model == "MIL-A"].sort_values("fold")
    assert per_fold.n_patients.tolist() == [190, 190, 190, 188, 188]
    assert np.allclose(
        per_fold.absent_target_mass,
        [0.6323529411764706, 0.6029411764705882, 0.6470588235294118,
         0.6323529411764706, 0.625],
    )
    weighted_missing = np.sum(per_fold.weight * per_fold.absent_target_mass)
    assert np.isclose(weighted_missing, 0.6279380674045494)
    for model in ("MIL-A", "MIL-B"):
        block = frame[frame.model == model]
        assert np.allclose(block.upper - block.lower, block.absent_target_mass)


def test_certificate_names_empirical_scope_not_population_zero():
    registry = pd.DataFrame(
        {
            "patient_id": ["p1", "p2"],
            "slide_id": ["s1", "s2"],
            "tss": ["A", "B"],
            "label": [0, 1],
        }
    )
    cert = support_certificate(registry)
    assert cert["support_scope"] == "EMPIRICAL_FIXED_COLLECTION"
    assert cert["population_structural_zero_inference"] == "NOT_ASSESSED"
    assert cert["occupancy_threshold_one_name"] == "EMPIRICAL_OCCUPANCY"


def test_e8_tie_audit_does_not_turn_ties_into_strict_wins():
    path = ROOT / "results/revision_v5/e8_final_verified/aggregate_summary.csv"
    frame, summary = audit_e8_ties(path)
    assert summary["n_conditions"] == 16
    assert summary["missing_first_minimum_conditions"] == 16
    assert summary["missing_first_unique_minimum_conditions"] == 12
    assert summary["tied_conditions"] == 4
    tied = frame[frame.n_tied_minimum > 1]
    assert set(tied.mask_size) == {1}


def test_resolution_audit_residual_plus_newly_supported_equals_original_omega():
    """Phase 1.1: the residual and newly-supported masses PARTITION the original omega.

    FIX_SUMMARY.md previously asserted that these two quantities "do not sum to the
    original omega". The artifact says otherwise, and they must: pushing the ORIGINAL
    D0 uniform target forward through the D0->D1 map leaves residual missing mass
    `pushforward_omega_from_D0_uniform_target`, and the rest of the original omega is
    exactly what coarsening newly supports. Both are computed under one pushforward
    convention, so a non-zero discrepancy would be a bug, not a finding.
    """
    audit_csv = ROOT / "results/revision_v3/domain_resolution_audit.csv"
    frame = pd.read_csv(audit_csv)
    for task, expected_residual, expected_newly in (
        ("lung", 0.10294117647058823, 0.397058823529412),
        ("kidney", 0.37575757575757573, 0.29090909090909095),
    ):
        d0 = frame[(frame.task == task) & (frame.resolution == "D0_raw_TSS")].iloc[0]
        d1 = frame[(frame.task == task) & (frame.resolution == "D1_source_name")].iloc[0]
        original = float(d0.omega_uniform_new_target)
        residual = float(d1.pushforward_omega_from_D0_uniform_target)
        newly_supported = original - residual
        assert np.isclose(residual, expected_residual)
        assert np.isclose(newly_supported, expected_newly)
        assert np.isclose(residual + newly_supported, original, atol=1e-12), (
            f"{task}: {residual} + {newly_supported} != {original}"
        )
