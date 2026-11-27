import numpy as np
import pandas as pd
import h5py

from soict_siteconfound.analyze_oof_predictions import bootstrap_difference
from soict_siteconfound.extract_mean_features import mean_h5
from soict_siteconfound.identifiability_certificate import certify, support_certificate
from soict_siteconfound.probe_site_features import patient_permutation
from soict_siteconfound.simulate_protocol_bias import generate, wilson_interval
from soict_siteconfound.validate_protocol import validate_fold


def _frame(rows):
    return pd.DataFrame(
        rows, columns=["slide_id", "patient_id", "split", "label", "tss"]
    )


def test_validator_flags_patient_leakage_and_nonidentifiability():
    data = _frame([
        ("s1", "p1", "train", 0, "A"),
        ("s2", "p2", "train", 1, "B"),
        ("s3", "p1", "test", 0, "A"),
        ("s4", "p3", "test", 1, "B"),
        ("s5", "p4", "val", 0, "A"),
    ])
    report = validate_fold(data, 0)
    assert report["patient_overlap"]["train_test"] == 1
    assert "PATIENT-LEAKAGE" in report["verdicts"]
    assert "SITE-SHORTCUT-PRONE" in report["verdicts"]
    assert "EMPIRICAL-TARGET-SUPPORT-VIOLATION" in report["verdicts"]


def test_validator_accepts_cross_class_disjoint_design():
    data = _frame([
        ("s1", "p1", "train", 0, "A"),
        ("s2", "p2", "train", 1, "A"),
        ("s3", "p3", "val", 0, "B"),
        ("s4", "p4", "val", 1, "B"),
        ("s5", "p5", "test", 0, "C"),
        ("s6", "p6", "test", 1, "C"),
    ])
    report = validate_fold(data, 0)
    assert report["verdicts"] == ["VALID"]
    assert report["cross_class_tss"] == 3
    assert report["degenerate_test_tss"] == 0


def test_cluster_bootstrap_preserves_slide_weighting():
    data = pd.DataFrame({
        "patient_id": ["p1", "p1", "p2", "p3", "p4"],
        "seen_tss": [True, True, True, False, False],
        "correct": [1.0, 1.0, 1.0, 0.0, 0.0],
    })
    ci = bootstrap_difference(
        data, "correct", "seen_tss", 500, np.random.default_rng(7)
    )
    assert ci == [1.0, 1.0]


def test_cluster_bootstrap_rejects_patient_group_changes():
    data = pd.DataFrame({
        "patient_id": ["p1", "p1", "p2"],
        "seen_tss": [True, False, False],
        "correct": [1.0, 0.0, 0.0],
    })
    try:
        bootstrap_difference(
            data, "correct", "seen_tss", 10, np.random.default_rng(7)
        )
    except ValueError as exc:
        assert "constant within each patient" in str(exc)
    else:
        raise AssertionError("inconsistent patient grouping was accepted")


def test_streamed_h5_mean_supports_repository_shape(tmp_path):
    path = tmp_path / "bag.h5"
    values = np.arange(30, dtype=np.float32).reshape(1, 5, 6)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("features", data=values)
    np.testing.assert_allclose(mean_h5(path, chunk_patches=2), values.mean((0, 1)))


def test_patient_permutation_keeps_multislide_patient_together():
    labels = np.array(["A", "A", "B", "C", "C"])
    patients = np.array(["p1", "p1", "p2", "p3", "p3"])
    result = patient_permutation(labels, patients, np.random.default_rng(3))
    assert result[0] == result[1]
    assert result[3] == result[4]
    assert sorted(result[[0, 2, 3]]) == ["A", "B", "C"]


def test_certificate_detects_deterministic_site_label_mapping():
    data = _frame([
        ("s1", "p1", "train", 0, "A"),
        ("s2", "p2", "train", 0, "A"),
        ("s3", "p3", "test", 1, "B"),
        ("s4", "p4", "test", 1, "B"),
    ])
    report = support_certificate(data)
    assert report["positivity_coverage"] == 0.5
    assert report["normalized_site_label_information"] == 1.0
    assert report["site_only_bayes_accuracy"] == 1.0
    assert not report["any_within_site_contrast_identifiable"]
    assert not report["full_site_label_target_support_complete"]


def test_certificate_recognizes_full_site_label_support():
    data = _frame([
        ("s1", "p1", "train", 0, "A"),
        ("s2", "p2", "train", 1, "A"),
        ("s3", "p3", "test", 0, "B"),
        ("s4", "p4", "test", 1, "B"),
    ])
    report = support_certificate(data)
    assert report["positivity_coverage"] == 1.0
    assert report["normalized_site_label_information"] == 0.0
    assert report["site_only_bayes_accuracy"] == 0.5
    assert report["any_within_site_contrast_identifiable"]
    assert report["full_site_label_target_support_complete"]


def test_cabv_v2_never_claims_causal_identifiability():
    data = _frame([
        ("s1", "p1", "train", 0, "A"),
        ("s2", "p2", "train", 1, "A"),
        ("s3", "p3", "test", 0, "B"),
        ("s4", "p4", "test", 1, "B"),
    ])
    report = certify(data, "synthetic")
    assert report["schema_version"] == "cabv-2.0"
    assert report["status"] == "EMPIRICAL-SUPPORT-COMPLETE"
    assert report["estimand"]["causal_interpretation"] == "NOT-ASSESSED"
    assert "CAUSAL-IDENTIFIABILITY-NOT-ASSESSED" in report["findings"]


def test_cabv_v2_reports_target_positivity_violation():
    data = _frame([
        ("s1", "p1", "train", 0, "A"),
        ("s2", "p2", "test", 1, "B"),
    ])
    report = certify(data, "synthetic")
    assert report["status"] == "EMPIRICAL-TARGET-SUPPORT-VIOLATION"
    assert "LOCAL-CONTRAST-UNSUPPORTED" in report["findings"]


# --- certify() must actually apply a declared target, not always its own internal default -----

def test_certify_with_declared_target_flags_violation_default_would_miss():
    # Registry has FULL support at the default resolution (both sites A,B have both labels), so
    # certify(data, task) with no target reports EMPIRICAL-SUPPORT-COMPLETE. But a caller can
    # declare a target that ALSO puts mass on a domain "C" absent from the registry entirely --
    # the metadata certificate must reflect THAT target's violation, not silently keep reporting
    # complete support because its own internal default target never looked at domain C.
    data = _frame([
        ("s1", "p1", "train", 0, "A"),
        ("s2", "p2", "train", 1, "A"),
        ("s3", "p3", "test", 0, "B"),
        ("s4", "p4", "test", 1, "B"),
    ])
    default_report = certify(data, "synthetic")
    assert default_report["status"] == "EMPIRICAL-SUPPORT-COMPLETE"
    assert default_report["estimand"]["declared_target_applied"] is False

    declared_target = {("A", 0): 0.25, ("A", 1): 0.25, ("B", 0): 0.25, ("C", 0): 0.25}
    declared_report = certify(data, "synthetic", target=declared_target)
    assert declared_report["status"] == "EMPIRICAL-TARGET-SUPPORT-VIOLATION"
    assert declared_report["estimand"]["declared_target_applied"] is True
    assert declared_report["estimand"]["declared_target_unsupported_mass"] == 0.25  # cell (C,0)


def test_certify_with_declared_target_can_report_complete_where_default_would_not():
    # Inverse counterexample: default resolution has a positivity violation (site B never shows
    # label 0), but a narrower, legitimately declared target that never puts mass on that missing
    # cell is fully supported -- certify() must reflect the DECLARED target's actual coverage,
    # not the internal default's broader (and here, irrelevant) violation.
    data = _frame([
        ("s1", "p1", "train", 0, "A"),
        ("s2", "p2", "train", 1, "A"),
        ("s3", "p3", "test", 1, "B"),
    ])
    default_report = certify(data, "synthetic")
    assert default_report["status"] == "EMPIRICAL-TARGET-SUPPORT-VIOLATION"

    narrow_target = {("A", 0): 0.5, ("A", 1): 0.5}
    narrow_report = certify(data, "synthetic", target=narrow_target)
    assert narrow_report["status"] == "EMPIRICAL-SUPPORT-COMPLETE"
    assert narrow_report["estimand"]["declared_target_unsupported_mass"] == 0.0


def test_certify_reports_patient_overlap_and_train_test_site_overlap():
    data = _frame([
        ("s1", "p1", "train", 0, "A"),
        ("s2", "p2", "train", 1, "B"),
        ("s3", "p1", "test", 0, "A"),  # p1 is patient overlap; A is train-test site overlap
    ])
    report = certify(data, "synthetic")
    assert "PATIENT-OVERLAP" in report["findings"]
    assert "TRAIN-TEST-SITE-OVERLAP" in report["findings"]
    assert report["split_audit"]["status"] == "ASSESSED"
    assert report["split_audit"]["train_test_patient_overlap"] == 1
    assert report["split_audit"]["train_test_site_overlap_count"] == 1
    assert report["split_audit"]["train_test_site_overlap_sites"] == ["A"]


def test_certify_reports_split_not_assessed_when_no_split_column():
    data = pd.DataFrame([
        {"slide_id": "s1", "patient_id": "p1", "label": 0, "tss": "A"},
        {"slide_id": "s2", "patient_id": "p2", "label": 1, "tss": "A"},
    ])
    report = certify(data, "synthetic")
    assert report["split_audit"]["status"] == "NOT_ASSESSED"
    assert "PATIENT-OVERLAP" not in report["findings"]
    assert "TRAIN-TEST-SITE-OVERLAP" not in report["findings"]



def test_simulation_support_extremes():
    rng = np.random.default_rng(1)
    _, independent = generate(rng, 4, 100, 0.0, 1.0, 1.0)
    _, nested = generate(rng, 4, 100, 1.0, 1.0, 1.0)
    assert support_certificate(independent)["full_site_label_target_support_complete"]
    assert not support_certificate(nested)["full_site_label_target_support_complete"]


def test_wilson_interval_contains_observed_fraction():
    low, high = wilson_interval(80, 100)
    assert low < 0.8 < high


# --- Corollary 3 (identified interval) and the reporting supplement ---------

from soict_siteconfound.inference_supplement import holm
from soict_siteconfound.partial_identification import (
    model_bound,
    registry_bound,
    uniform_target,
)


def test_uniform_target_is_a_probability_distribution():
    target = uniform_target(["A", "B", "C"], [0, 1])
    assert len(target) == 6
    assert abs(sum(target.values()) - 1.0) < 1e-12


def test_registry_bound_width_is_one_over_n_labels_when_sites_are_pure():
    # Every site carries a single label, so exactly 1/|Y| of the target cells
    # are observed and the interval width is 1 - 1/|Y|.
    frame = _frame([
        ("s1", "p1", "train", 0, "A"),
        ("s2", "p2", "train", 1, "B"),
        ("s3", "p3", "test", 2, "C"),
    ])
    bound = registry_bound(frame)
    assert bound["n_observed_cells"] == 3
    assert bound["n_target_cells"] == 9
    assert abs(bound["identified_interval_width"] - 2 / 3) < 1e-12


def test_registry_bound_is_zero_width_on_a_balanced_design():
    frame = _frame([
        ("s1", "p1", "train", 0, "A"),
        ("s2", "p2", "train", 1, "A"),
        ("s3", "p3", "test", 0, "B"),
        ("s4", "p4", "test", 1, "B"),
    ])
    assert registry_bound(frame)["identified_interval_width"] == 0.0


def test_model_bound_brackets_a_perfect_and_a_useless_predictor():
    # Two pure sites, two labels: half the target cells are unobserved, so the
    # interval always has width 0.5 whatever the predictor scores.
    perfect = pd.DataFrame({
        "tss": ["A", "A", "B", "B"],
        "label": [0, 0, 1, 1],
        "correct": [1.0, 1.0, 1.0, 1.0],
    })
    useless = perfect.assign(correct=0.0)
    high, low = model_bound(perfect), model_bound(useless)
    assert high["identified_interval_width"] == 0.5
    assert abs(high["site_standardized_lower_bound"] - 0.5) < 1e-12
    assert abs(high["site_standardized_upper_bound"] - 1.0) < 1e-12
    assert abs(low["site_standardized_lower_bound"] - 0.0) < 1e-12
    assert abs(low["site_standardized_upper_bound"] - 0.5) < 1e-12


def test_model_bound_collapses_to_a_point_under_full_support():
    frame = pd.DataFrame({
        "tss": ["A", "A", "B", "B"],
        "label": [0, 1, 0, 1],
        "correct": [1.0, 0.0, 1.0, 1.0],
    })
    bound = model_bound(frame)
    assert bound["identified_interval_width"] == 0.0
    assert abs(bound["site_standardized_lower_bound"] - 0.75) < 1e-12


def test_holm_is_monotone_and_never_below_bonferroni_on_the_smallest_p():
    raw = {"a": 0.001, "b": 0.02, "c": 0.5}
    adjusted = holm(raw)
    assert abs(adjusted["a"] - 0.003) < 1e-12
    assert adjusted["a"] <= adjusted["b"] <= adjusted["c"]
    assert all(adjusted[k] >= raw[k] for k in raw)


def test_holm_clips_at_one():
    assert holm({"a": 0.6, "b": 0.7})["b"] == 1.0


def test_interval_overlap_is_symmetric_and_bounded():
    from soict_siteconfound.partial_identification import overlap
    a = {"site_standardized_lower_bound": 0.4, "site_standardized_upper_bound": 0.9,
         "identified_interval_width": 0.5}
    b = {"site_standardized_lower_bound": 0.5, "site_standardized_upper_bound": 1.0,
         "identified_interval_width": 0.5}
    ab, ba = overlap(a, b), overlap(b, a)
    assert abs(ab["length"] - 0.4) < 1e-12
    assert ab == ba
    assert 0.0 <= ab["fraction_of_wider_interval"] <= 1.0


def test_interval_overlap_is_zero_for_disjoint_intervals():
    from soict_siteconfound.partial_identification import overlap
    a = {"site_standardized_lower_bound": 0.0, "site_standardized_upper_bound": 0.2,
         "identified_interval_width": 0.2}
    b = {"site_standardized_lower_bound": 0.6, "site_standardized_upper_bound": 0.8,
         "identified_interval_width": 0.2}
    assert overlap(a, b)["length"] == 0.0
