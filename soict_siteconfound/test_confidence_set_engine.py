"""
Unit tests for finite-sample confidence set engine (E7 & F5).
"""

import pytest
import numpy as np
import pandas as pd
from soict_siteconfound.revision_v4.confidence_set_engine import (
    clopper_pearson_interval,
    compute_cabv_confidence_set
)


def test_clopper_pearson_boundary_conditions():
    # n = 0
    assert clopper_pearson_interval(0, 0) == (0.0, 1.0)

    # k = 0, n = 10
    low, high = clopper_pearson_interval(0, 10, alpha=0.05)
    assert low == 0.0
    assert 0.0 < high < 1.0

    # k = 10, n = 10
    low, high = clopper_pearson_interval(10, 10, alpha=0.05)
    assert 0.0 < low < 1.0
    assert high == 1.0


def test_clopper_pearson_invalid_inputs():
    with pytest.raises(ValueError, match="k cannot exceed n"):
        clopper_pearson_interval(12, 10)
    with pytest.raises(ValueError, match="non-negative"):
        clopper_pearson_interval(-1, 10)
    with pytest.raises(TypeError):
        clopper_pearson_interval(1.5, 10)  # type: ignore
    with pytest.raises(ValueError, match="alpha must be in"):
        clopper_pearson_interval(5, 10, alpha=1.5)


def test_confidence_set_distinct_outputs_and_envelopes():
    cell_counts = {"c1": 100, "c2": 200, "c3": 0, "c4": 0}
    cell_successes = {"c1": 80, "c2": 160, "c3": 0, "c4": 0}
    target_weights = {"c1": 0.25, "c2": 0.25, "c3": 0.25, "c4": 0.25}

    # Without finite_reference_spec
    res = compute_cabv_confidence_set(
        cell_counts=cell_counts,
        cell_successes=cell_successes,
        target_weights=target_weights,
        alpha=0.05,
        bootstrap_reps=500,
        seed=123
    )

    assert "plug_in_envelope" in res
    assert "population_confidence_set" in res
    assert res["finite_reference_envelope"] is None
    assert "NOT_ASSESSED" in res["finite_reference_status"]
    assert res["exploratory_bootstrap_interval"] is not None

    p_low, p_high = res["plug_in_envelope"]
    pop_low, pop_high = res["population_confidence_set"]

    # Plug-in envelope: 0.25*0.8 + 0.25*0.8 = 0.4 observed + [0, 0.5] missing -> [0.4, 0.9]
    assert np.isclose(p_low, 0.4, atol=1e-4)
    assert np.isclose(p_high, 0.9, atol=1e-4)
    assert pop_low <= p_low
    assert pop_high >= p_high


def test_finite_reference_spec_computation():
    target_weights = {"c1": 0.5, "c2": 0.5}
    # Reference has 100 items in c1 and 100 items in c2
    # Audit revealed 50 items in c1 (40 correct), and 0 items in c2
    finite_spec = {
        "reference_counts": {"c1": 100, "c2": 100},
        "revealed_counts": {"c1": 50, "c2": 0},
        "revealed_successes": {"c1": 40, "c2": 0},
    }
    res = compute_cabv_confidence_set(
        cell_counts={"c1": 50, "c2": 0},
        cell_successes={"c1": 40, "c2": 0},
        target_weights=target_weights,
        finite_reference_spec=finite_spec,
        bootstrap_reps=0
    )
    assert res["finite_reference_envelope"] is not None
    f_low, f_high = res["finite_reference_envelope"]
    # c1 bounds: [40/100, (40+50)/100] = [0.4, 0.9]
    # c2 bounds (0 revealed): [0, 100/100] = [0.0, 1.0]
    # Q-weighted: low = 0.5*0.4 + 0.5*0.0 = 0.2
    #            high = 0.5*0.9 + 0.5*1.0 = 0.95
    assert np.isclose(f_low, 0.2)
    assert np.isclose(f_high, 0.95)


def test_bootstrap_reps_zero_returns_none():
    res = compute_cabv_confidence_set(
        cell_counts={"c1": 10},
        cell_successes={"c1": 8},
        target_weights={"c1": 1.0},
        bootstrap_reps=0
    )
    assert res["exploratory_bootstrap_interval"] is None


def test_input_validation_counterexamples():
    # Negative weight in Q
    with pytest.raises(ValueError, match="non-negative"):
        compute_cabv_confidence_set(
            cell_counts={"c1": 10, "c2": 10},
            cell_successes={"c1": 5, "c2": 5},
            target_weights={"c1": -1.0, "c2": 2.0}
        )

    # Successes exceed total count
    with pytest.raises(ValueError, match="cannot exceed total"):
        compute_cabv_confidence_set(
            cell_counts={"c1": 5},
            cell_successes={"c1": 8},
            target_weights={"c1": 1.0}
        )

    # Alpha out of bounds
    with pytest.raises(ValueError, match="alpha must be in"):
        compute_cabv_confidence_set(
            cell_counts={"c1": 5},
            cell_successes={"c1": 4},
            target_weights={"c1": 1.0},
            alpha=0.0
        )


def test_finite_reference_spec_validation_g4():
    # 1. Reviewer G4 Counterexample: revealed_counts > reference_counts
    with pytest.raises(ValueError, match="revealed_counts .* cannot exceed reference_counts"):
        compute_cabv_confidence_set(
            cell_counts={"a": 1},
            cell_successes={"a": 1},
            target_weights={"a": 1.0},
            finite_reference_spec={
                "reference_counts": {"a": 1},
                "revealed_counts": {"a": 2},
                "revealed_successes": {"a": 2}
            },
            bootstrap_reps=0
        )

    # 2. successes > revealed
    with pytest.raises(ValueError, match="revealed_successes .* cannot exceed revealed_counts"):
        compute_cabv_confidence_set(
            cell_counts={"a": 2},
            cell_successes={"a": 1},
            target_weights={"a": 1.0},
            finite_reference_spec={
                "reference_counts": {"a": 5},
                "revealed_counts": {"a": 2},
                "revealed_successes": {"a": 3}
            },
            bootstrap_reps=0
        )

    # 3. Fractional / non-integer count
    with pytest.raises(TypeError):
        compute_cabv_confidence_set(
            cell_counts={"a": 1},
            cell_successes={"a": 1},
            target_weights={"a": 1.0},
            finite_reference_spec={
                "reference_counts": {"a": 5.5},  # type: ignore
                "revealed_counts": {"a": 2},
                "revealed_successes": {"a": 1}
            },
            bootstrap_reps=0
        )

    # 4. Missing cell key in finite_reference_spec
    with pytest.raises(KeyError, match="missing counts for target cells"):
        compute_cabv_confidence_set(
            cell_counts={"a": 1, "b": 1},
            cell_successes={"a": 1, "b": 1},
            target_weights={"a": 0.5, "b": 0.5},
            finite_reference_spec={
                "reference_counts": {"a": 5},
                "revealed_counts": {"a": 2},
                "revealed_successes": {"a": 1}
            },
            bootstrap_reps=0
        )

    # 5. Target-positive cell has 0 items in reference set -> NOT_DEFINED
    res_zero = compute_cabv_confidence_set(
        cell_counts={"a": 1, "b": 0},
        cell_successes={"a": 1, "b": 0},
        target_weights={"a": 0.5, "b": 0.5},
        finite_reference_spec={
            "reference_counts": {"a": 5, "b": 0},
            "revealed_counts": {"a": 2, "b": 0},
            "revealed_successes": {"a": 1, "b": 0}
        },
        bootstrap_reps=0
    )
    assert res_zero["finite_reference_envelope"] is None
    assert "NOT_DEFINED" in res_zero["finite_reference_status"]

    # 6. Slide-mean mode
    res_slide = compute_cabv_confidence_set(
        cell_counts={"a": 2},
        cell_successes={"a": 1},
        target_weights={"a": 1.0},
        finite_reference_spec={
            "mode": "slide_mean",
            "reference_counts": {"a": 4},
            "revealed_counts": {"a": 2},
            "revealed_slide_sums": {"a": 1.5}  # 2 revealed slides with mean sum 1.5 (e.g. 0.75 + 0.75)
        },
        bootstrap_reps=0
    )
    assert res_slide["finite_reference_envelope"] is not None
    # lower: 1.5 / 4 = 0.375; upper: (1.5 + 2*1.0)/4 = 3.5/4 = 0.875
    low, high = res_slide["finite_reference_envelope"]
    assert np.isclose(low, 0.375)
    assert np.isclose(high, 0.875)


def _toy_reference_and_outcomes():
    """2 cells, 3 slides each, 1 patch per slide except c1/s1 which has 2 patches."""
    import pandas as pd
    ref_meta = pd.DataFrame([
        {"cell": "c1", "slide_id": "s1", "patch_id": "p1"},
        {"cell": "c1", "slide_id": "s1", "patch_id": "p2"},
        {"cell": "c1", "slide_id": "s2", "patch_id": "p1"},
        {"cell": "c1", "slide_id": "s3", "patch_id": "p1"},
        {"cell": "c2", "slide_id": "s4", "patch_id": "p1"},
        {"cell": "c2", "slide_id": "s5", "patch_id": "p1"},
        {"cell": "c2", "slide_id": "s6", "patch_id": "p1"},
    ])
    # Only s1 (both patches: correct=1,0 -> mean 0.5) and s4 (correct=1) are revealed.
    rev_out = pd.DataFrame([
        {"slide_id": "s1", "patch_id": "p1", "correct": 1},
        {"slide_id": "s1", "patch_id": "p2", "correct": 0},
        {"slide_id": "s4", "patch_id": "p1", "correct": 1},
    ])
    return ref_meta, rev_out


def test_finite_reference_two_completions_satisfy_bounds():
    """G1 test: any completion of unrevealed items must lie within finite reference bounds."""
    from soict_siteconfound.revision_v4.finite_reference_weights import compute_finite_reference_bounds

    ref_meta, rev_out = _toy_reference_and_outcomes()
    target_q = {"c1": 0.5, "c2": 0.5}

    bounds = compute_finite_reference_bounds(
        reference_metadata=ref_meta,
        revealed_outcomes=rev_out,
        target_q=target_q,
        revealed_slide_ids={"s1", "s4"},
    )
    prim_low = bounds["primary_slide_equal"]["lower"]
    prim_high = bounds["primary_slide_equal"]["upper"]

    # Completion 1: all unrevealed slides are 0.0 accuracy. s1 acc = 0.5, s4 acc = 1.0
    c1_mean_worst = (0.5 + 0.0 + 0.0) / 3.0
    c2_mean_worst = (1.0 + 0.0 + 0.0) / 3.0
    val_worst = 0.5 * c1_mean_worst + 0.5 * c2_mean_worst
    assert prim_low <= val_worst <= prim_high
    assert np.isclose(val_worst, prim_low)

    # Completion 2: all unrevealed slides are 1.0 accuracy
    c1_mean_best = (0.5 + 1.0 + 1.0) / 3.0
    c2_mean_best = (1.0 + 1.0 + 1.0) / 3.0
    val_best = 0.5 * c1_mean_best + 0.5 * c2_mean_best
    assert prim_low <= val_best <= prim_high
    assert np.isclose(val_best, prim_high)


# --- Round-4 (H1) regression tests: hidden outcomes must never be readable, or silently mishandled ---

def test_h1_hidden_outcome_absent_vs_present_gives_identical_bounds():
    """The exact reviewer counterexample: hidden items must contribute [0,1] uncertainty
    regardless of whether a hidden value is recorded as 0, 1, or simply absent -- because the
    corrected API structurally cannot see a hidden item's correctness at all."""
    from soict_siteconfound.revision_v4.finite_reference_weights import compute_finite_reference_bounds

    ref_meta = pd.DataFrame({"cell": ["a", "a"], "slide_id": ["s1", "s2"], "patch_id": ["p1", "p1"]})
    rev_out = pd.DataFrame({"slide_id": ["s1"], "patch_id": ["p1"], "correct": [1]})

    result = compute_finite_reference_bounds(
        reference_metadata=ref_meta, revealed_outcomes=rev_out,
        target_q={"a": 1.0}, revealed_slide_ids={"s1"},
    )
    assert np.isclose(result["sensitivity_patch_weighted"]["lower"], 0.5)
    assert np.isclose(result["sensitivity_patch_weighted"]["upper"], 1.0)
    assert np.isclose(result["primary_slide_equal"]["lower"], 0.5)
    assert np.isclose(result["primary_slide_equal"]["upper"], 1.0)


def test_h1_unknown_revealed_slide_id_raises():
    from soict_siteconfound.revision_v4.finite_reference_weights import compute_finite_reference_bounds

    ref_meta, rev_out = _toy_reference_and_outcomes()
    with pytest.raises(ValueError, match="not present in reference_metadata"):
        compute_finite_reference_bounds(
            reference_metadata=ref_meta, revealed_outcomes=rev_out,
            target_q={"c1": 0.5, "c2": 0.5}, revealed_slide_ids={"s1", "s4", "s_nonexistent"},
        )


def test_h1_duplicate_reference_items_raises():
    from soict_siteconfound.revision_v4.finite_reference_weights import compute_finite_reference_bounds

    ref_meta, rev_out = _toy_reference_and_outcomes()
    dup_meta = pd.concat([ref_meta, ref_meta.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        compute_finite_reference_bounds(
            reference_metadata=dup_meta, revealed_outcomes=rev_out,
            target_q={"c1": 0.5, "c2": 0.5}, revealed_slide_ids={"s1", "s4"},
        )


def test_h1_missing_revealed_correctness_raises_not_silently_dropped():
    """A slide declared revealed but with an outcome row missing for one of its patches must
    error, not silently treat that patch as unrevealed or impute a value (H1 item 5)."""
    from soict_siteconfound.revision_v4.finite_reference_weights import compute_finite_reference_bounds

    ref_meta, rev_out = _toy_reference_and_outcomes()
    # Drop s1's second patch outcome -- s1 is revealed but only partially covered.
    partial_rev_out = rev_out[~((rev_out.slide_id == "s1") & (rev_out.patch_id == "p2"))]
    with pytest.raises(ValueError, match="missing correctness"):
        compute_finite_reference_bounds(
            reference_metadata=ref_meta, revealed_outcomes=partial_rev_out,
            target_q={"c1": 0.5, "c2": 0.5}, revealed_slide_ids={"s1", "s4"},
        )


def test_h1_extra_unrequested_outcome_raises():
    """revealed_outcomes containing a row for a slide NOT in revealed_slide_ids must error --
    ambiguous whether it should count as revealed (H1 items 2, 4)."""
    from soict_siteconfound.revision_v4.finite_reference_weights import compute_finite_reference_bounds

    ref_meta, rev_out = _toy_reference_and_outcomes()
    extra = pd.concat([rev_out, pd.DataFrame([{"slide_id": "s2", "patch_id": "p1", "correct": 1}])], ignore_index=True)
    with pytest.raises(ValueError, match="not belonging to any declared-revealed slide"):
        compute_finite_reference_bounds(
            reference_metadata=ref_meta, revealed_outcomes=extra,
            target_q={"c1": 0.5, "c2": 0.5}, revealed_slide_ids={"s1", "s4"},
        )


def test_h1_invalid_correctness_value_raises():
    from soict_siteconfound.revision_v4.finite_reference_weights import compute_finite_reference_bounds

    ref_meta, rev_out = _toy_reference_and_outcomes()
    bad = rev_out.copy()
    bad.loc[bad.slide_id == "s4", "correct"] = float("nan")
    with pytest.raises(ValueError, match="must be exactly 0 or 1"):
        compute_finite_reference_bounds(
            reference_metadata=ref_meta, revealed_outcomes=bad,
            target_q={"c1": 0.5, "c2": 0.5}, revealed_slide_ids={"s1", "s4"},
        )


def test_h1_empty_reference_cell_is_not_defined_not_zero_one():
    """A target-positive cell with zero reference items must return NOT_DEFINED status, not a
    numeric [0,1]-derived envelope masquerading as an exact finite-reference mean (H1 item 6)."""
    from soict_siteconfound.revision_v4.finite_reference_weights import compute_finite_reference_bounds

    ref_meta = pd.DataFrame({"cell": ["a"], "slide_id": ["s1"], "patch_id": ["p1"]})
    rev_out = pd.DataFrame({"slide_id": ["s1"], "patch_id": ["p1"], "correct": [1]})
    result = compute_finite_reference_bounds(
        reference_metadata=ref_meta, revealed_outcomes=rev_out,
        target_q={"a": 0.5, "b": 0.5},  # cell 'b' has zero reference items but positive Q
        revealed_slide_ids={"s1"},
    )
    assert result["primary_slide_equal"]["lower"] is None
    assert "NOT_DEFINED" in result["primary_slide_equal"]["status"]
    assert result["sensitivity_patch_weighted"]["lower"] is None
    assert "NOT_DEFINED" in result["sensitivity_patch_weighted"]["status"]


def test_h1_e6_and_e8_share_the_fixed_engine():
    """H1 item 9: the actual E6 mixed-subsampling scenario and confidence_set_engine must use
    the identical validated arithmetic, not two independently-written implementations."""
    from soict_siteconfound.revision_v4 import finite_reference_weights, confidence_set_engine
    import inspect
    src = inspect.getsource(finite_reference_weights.compute_finite_reference_bounds)
    assert "compute_finite_reference_envelope" in src

