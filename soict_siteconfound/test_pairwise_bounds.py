"""Unit tests for pairwise_bounds_engine."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from soict_siteconfound.pairwise_bounds_engine import (
    compute_paired_differences,
    compute_pairwise_bounds,
    decide_pairwise,
    naive_pooled_difference,
    naive_standardized_difference,
    build_dominance_graph,
    fold_aggregated_pairwise_bounds,
)


@pytest.fixture
def synthetic_pair():
    # 4 cells: C1, C2, C3, C4
    # Models A and B evaluated on C1, C2
    data_a = pd.DataFrame({
        "patient_id": ["p1", "p2", "p3", "p4", "p5", "p6"],
        "cell": ["C1", "C1", "C2", "C2", "C2", "C2"],
        "label": [1, 1, 0, 0, 1, 1],
        "prediction": [1, 1, 0, 1, 1, 0], # Correct: 1, 1, 1, 0, 1, 0 (4/6)
    })
    data_b = pd.DataFrame({
        "patient_id": ["p1", "p2", "p3", "p4", "p5", "p6"],
        "cell": ["C1", "C1", "C2", "C2", "C2", "C2"],
        "label": [1, 1, 0, 0, 1, 1],
        "prediction": [0, 1, 0, 0, 1, 1], # Correct: 0, 1, 1, 1, 1, 1 (5/6)
    })
    # Target distribution across 4 cells (each 0.25)
    target_q = {"C1": 0.25, "C2": 0.25, "C3": 0.25, "C4": 0.25}
    return data_a, data_b, target_q


def test_compute_paired_differences(synthetic_pair):
    df_a, df_b, _ = synthetic_pair
    paired = compute_paired_differences(df_a, df_b)
    assert len(paired) == 6
    assert set(paired.columns).issuperset({"diff", "correct_A", "correct_B", "concordant"})
    # p1: A=1, B=0 => diff = 1
    p1 = paired[paired.patient_id == "p1"].iloc[0]
    assert p1["diff"] == 1
    assert p1["concordant"] == 0
    # p4: A=0 (pred 1 != label 0), B=1 (pred 0 == label 0) => diff = -1
    p4 = paired[paired.patient_id == "p4"].iloc[0]
    assert p4["diff"] == -1
    assert p4["concordant"] == 0


def test_compute_pairwise_bounds_partial_support(synthetic_pair):
    df_a, df_b, target_q = synthetic_pair
    paired = compute_paired_differences(df_a, df_b)
    bounds = compute_pairwise_bounds(paired, target_q)
    
    # Missing mass: C3 (0.25) + C4 (0.25) = 0.50
    assert np.isclose(bounds["missing_mass"], 0.50)
    assert np.isclose(bounds["observed_mass"], 0.50)
    assert bounds["n_missing_cells"] == 2
    assert bounds["n_observed_cells"] == 2
    
    # C1 diff: p1 (1), p2 (0) => mean 0.50
    # C2 diff: p3 (0), p4 (-1), p5 (0), p6 (-1) => mean -0.50
    # Observed target-weighted diff: 0.25 * 0.50 + 0.25 * (-0.50) = 0.0
    assert np.isclose(bounds["observed_diff"], 0.0)
    
    # Lower bound = 0.0 - 0.50 = -0.50
    # Upper bound = 0.0 + 0.50 = +0.50
    assert np.isclose(bounds["lower_bound"], -0.50)
    assert np.isclose(bounds["upper_bound"], 0.50)
    assert np.isclose(bounds["width"], 1.0)


def test_pairwise_bounds_zero_missing_mass():
    # When all target cells are observed, width collapses to 0
    df_a = pd.DataFrame({
        "patient_id": ["p1", "p2"],
        "cell": ["C1", "C2"],
        "label": [1, 0],
        "prediction": [1, 0], # 100%
    })
    df_b = pd.DataFrame({
        "patient_id": ["p1", "p2"],
        "cell": ["C1", "C2"],
        "label": [1, 0],
        "prediction": [0, 0], # 50%
    })
    target_q = {"C1": 0.5, "C2": 0.5}
    paired = compute_paired_differences(df_a, df_b)
    bounds = compute_pairwise_bounds(paired, target_q)
    
    assert np.isclose(bounds["missing_mass"], 0.0)
    assert np.isclose(bounds["width"], 0.0)
    assert np.isclose(bounds["lower_bound"], 0.50)
    assert np.isclose(bounds["upper_bound"], 0.50)
    assert decide_pairwise(bounds, margin=0.0) == "A_BEATS_B"


def test_decide_pairwise_margin():
    bounds_clear_win = {"lower_bound": 0.05, "upper_bound": 0.35}
    bounds_unresolved = {"lower_bound": -0.10, "upper_bound": 0.20}
    bounds_loss = {"lower_bound": -0.40, "upper_bound": -0.05}
    
    assert decide_pairwise(bounds_clear_win, margin=0.0) == "A_BEATS_B"
    assert decide_pairwise(bounds_clear_win, margin=0.10) == "UNRESOLVED" # lower < 0.10
    assert decide_pairwise(bounds_unresolved, margin=0.0) == "UNRESOLVED"
    assert decide_pairwise(bounds_loss, margin=0.0) == "B_BEATS_A"
    assert decide_pairwise(bounds_loss, margin=0.10) == "UNRESOLVED"


def test_build_dominance_graph_three_models():
    # 3 models: M1 (strong), M2 (medium), M3 (weak)
    # Fully observed target
    target_q = {"C1": 0.5, "C2": 0.5}
    m1 = pd.DataFrame({"patient_id": ["p1", "p2"], "cell": ["C1", "C2"], "label": [1, 1], "prediction": [1, 1]})
    m2 = pd.DataFrame({"patient_id": ["p1", "p2"], "cell": ["C1", "C2"], "label": [1, 1], "prediction": [1, 0]})
    m3 = pd.DataFrame({"patient_id": ["p1", "p2"], "cell": ["C1", "C2"], "label": [1, 1], "prediction": [0, 0]})
    
    models = {"M1": m1, "M2": m2, "M3": m3}
    res = build_dominance_graph(models, target_q, margin=0.0)
    
    assert res["resolution_rate"] == 1.0
    assert res["candidate_set"] == ["M1"]
    assert res["unique_winner"] == "M1"
    assert ("M1", "M2") in res["edges"]
    assert ("M2", "M3") in res["edges"]
    assert ("M1", "M3") in res["edges"]


# ---------------------------------------------------------------------------
# Phase-1 regression tests (see FIX_TRACKER.md). These pin the DATA/PROTOCOL
# contracts whose violation produced the pre-revision numbers. They constrain
# the engine; they do not certify the upstream training pipeline.
# ---------------------------------------------------------------------------

from pathlib import Path
import json
import pytest

SC_ROOT = Path(__file__).resolve().parent


def _frame(ids, slides, cells, labels, preds):
    return pd.DataFrame({
        "patch_id": ids, "slide_id": slides, "cell": cells,
        "label": labels, "prediction": preds,
    })


def test_duplicate_key_fails_closed():
    """F1: a non-unique join key must raise, not silently drop_duplicates.

    patch_id 'p1' occurs on two different slides, exactly the Camelyon situation.
    """
    a = _frame(["p1", "p1"], ["s1", "s2"], ["C1", "C1"], [1, 0], [1, 0])
    b = _frame(["p1", "p1"], ["s1", "s2"], ["C1", "C1"], [1, 0], [1, 1])
    with pytest.raises(ValueError, match="not unique"):
        compute_paired_differences(a, b, id_col="patch_id")


def test_composite_key_pairs_all_units():
    """F1: the composite key recovers every unit and pairs them correctly."""
    a = _frame(["p1", "p1"], ["s1", "s2"], ["C1", "C1"], [1, 0], [1, 0])
    b = _frame(["p1", "p1"], ["s1", "s2"], ["C1", "C1"], [1, 0], [1, 1])
    paired = compute_paired_differences(a, b, id_col=["slide_id", "patch_id"])
    assert len(paired) == 2
    # unit (s1,p1): both correct -> 0. unit (s2,p1): A correct, B wrong -> +1.
    assert sorted(paired["diff"].tolist()) == [0, 1]
    assert paired.attrs["n_unmatched_A"] == 0


def test_metadata_mismatch_fails_closed():
    """F1: same key carrying different labels means two different splits."""
    a = _frame(["p1"], ["s1"], ["C1"], [1], [1])
    b = _frame(["p1"], ["s1"], ["C1"], [0], [1])
    with pytest.raises(ValueError, match="disagrees between models"):
        compute_paired_differences(a, b, id_col=["slide_id", "patch_id"])


def test_unmatched_records_are_not_silent():
    """F1: an incomplete join must raise under the default contract."""
    a = _frame(["p1", "p2"], ["s1", "s1"], ["C1", "C1"], [1, 1], [1, 1])
    b = _frame(["p1"], ["s1"], ["C1"], [1], [1])
    with pytest.raises(ValueError, match="Incomplete pairing"):
        compute_paired_differences(a, b, id_col=["slide_id", "patch_id"])
    paired = compute_paired_differences(a, b, id_col=["slide_id", "patch_id"],
                                        require_full_match=False)
    assert paired.attrs["n_unmatched_A"] == 1


def test_target_weights_must_be_valid():
    a = _frame(["p1"], ["s1"], ["C1"], [1], [1])
    b = _frame(["p1"], ["s1"], ["C1"], [1], [0])
    paired = compute_paired_differences(a, b, id_col=["slide_id", "patch_id"])
    with pytest.raises(ValueError, match="sum to 1.0"):
        compute_pairwise_bounds(paired, {"C1": 0.4, "C2": 0.4})
    with pytest.raises(ValueError, match="negative mass"):
        compute_pairwise_bounds(paired, {"C1": 1.2, "C2": -0.2})
    with pytest.raises(ValueError, match="empty"):
        compute_pairwise_bounds(paired, {})


def test_support_universe_counts_target_cells_not_observed_cells():
    """omega is target mass on cells absent from data; observed-but-untargeted
    cells contribute nothing."""
    a = _frame(["p1", "p2"], ["s1", "s1"], ["C1", "CX"], [1, 1], [1, 1])
    b = _frame(["p1", "p2"], ["s1", "s1"], ["C1", "CX"], [1, 1], [0, 0])
    paired = compute_paired_differences(a, b, id_col=["slide_id", "patch_id"])
    bounds = compute_pairwise_bounds(paired, {"C1": 0.25, "C2": 0.25, "C3": 0.5})
    assert np.isclose(bounds["missing_mass"], 0.75)      # C2 and C3 absent
    assert bounds["n_observed_cells"] == 1                # CX is not in the target
    assert np.isclose(bounds["observed_diff"], 0.25)      # 0.25 * (+1)


def test_outer_envelope_is_not_sharp_when_predictors_agree():
    """F3: A == B implies Delta_Q == 0 identically, yet the generic envelope is
    [-omega, +omega]. The engine is allowed to be conservative here, but the
    manuscript must not call this interval sharp for every fixed pair."""
    a = _frame(["p1"], ["s1"], ["C1"], [1], [1])
    b = _frame(["p1"], ["s1"], ["C1"], [1], [1])
    paired = compute_paired_differences(a, b, id_col=["slide_id", "patch_id"])
    bounds = compute_pairwise_bounds(paired, {"C1": 0.5, "C2": 0.5})
    assert np.isclose(bounds["observed_diff"], 0.0)
    assert np.isclose(bounds["width"], 1.0)     # conservative outer bound
    assert decide_pairwise(bounds, margin=0.0) == "UNRESOLVED"


def test_fold_aggregated_bounds_combine_per_fold_envelopes():
    """P11: the engine must build the envelope fold by fold and combine with pi_k.

    Two folds, target {C1, C2, C3} uniform. Fold 0 observes only C1, fold 1 only C2,
    so EACH fold is missing 2/3 of the target mass even though pooling the records
    would leave only C3 missing (1/3). Pooling first is a different estimand and the
    test pins the gap rather than asserting the two agree.
    """
    a = _frame(["p1", "p2", "p3", "p4"], ["s1", "s1", "s1", "s1"],
               ["C1", "C1", "C2", "C2"], [1, 1, 1, 1], [1, 1, 1, 1])
    b = _frame(["p1", "p2", "p3", "p4"], ["s1", "s1", "s1", "s1"],
               ["C1", "C1", "C2", "C2"], [1, 1, 1, 1], [0, 0, 1, 1])
    a["fold"] = [0, 0, 1, 1]
    b["fold"] = [0, 0, 1, 1]
    target = {"C1": 1 / 3, "C2": 1 / 3, "C3": 1 / 3}
    paired = compute_paired_differences(a, b, id_col=["slide_id", "patch_id"],
                                        meta_cols=("fold",))

    agg = fold_aggregated_pairwise_bounds(paired, target, fold_col="fold")
    assert [r["fold"] for r in agg["per_fold"]] == [0, 1]
    assert np.isclose(agg["fold_weights"][0], 0.5)
    # fold 0: observes C1 only, diff +1 there -> obs 1/3, omega 2/3
    assert np.isclose(agg["per_fold"][0]["missing_mass"], 2 / 3)
    assert np.isclose(agg["per_fold"][0]["observed_diff"], 1 / 3)
    # fold 1: observes C2 only, diff 0 there -> obs 0, omega 2/3
    assert np.isclose(agg["per_fold"][1]["observed_diff"], 0.0)
    assert np.isclose(agg["missing_mass"], 2 / 3)
    assert np.isclose(agg["observed_diff"], 1 / 6)
    assert np.isclose(agg["lower_bound"], 1 / 6 - 2 / 3)
    assert np.isclose(agg["upper_bound"], 1 / 6 + 2 / 3)
    # C3 is absent from every fold; C1 and C2 are each observed by one fold.
    assert agg["missing_cells"] == ["C3"]
    assert agg["observed_cells"] == ["C1", "C2"]

    pooled = compute_pairwise_bounds(paired, target)
    assert np.isclose(pooled["missing_mass"], 1 / 3)
    assert pooled["missing_mass"] < agg["missing_mass"], \
        "pooling the folds understates the missing mass of the fold-specific estimand"


def test_fold_aggregated_bounds_require_a_fold_column():
    """A pooled record set cannot silently stand in for the fold-specific estimand."""
    a = _frame(["p1"], ["s1"], ["C1"], [1], [1])
    b = _frame(["p1"], ["s1"], ["C1"], [1], [0])
    paired = compute_paired_differences(a, b, id_col=["slide_id", "patch_id"])
    with pytest.raises(ValueError, match="fold"):
        fold_aggregated_pairwise_bounds(paired, {"C1": 0.5, "C2": 0.5}, fold_col="fold")


def test_fold_assignment_disagreement_fails_closed():
    """Two artifacts that assign a unit to different folds describe different
    protocols; pairing them would silently mix estimands."""
    a = _frame(["p1"], ["s1"], ["C1"], [1], [1])
    b = _frame(["p1"], ["s1"], ["C1"], [1], [0])
    a["fold"], b["fold"] = [0], [3]
    with pytest.raises(ValueError, match="fold"):
        compute_paired_differences(a, b, id_col=["slide_id", "patch_id"],
                                   meta_cols=("fold",))


def test_pairwise_envelope_width_is_twice_the_missing_mass():
    """P14: the manuscript said "width omega". The pairwise width is 2*omega --
    each model can move by omega off support, in opposite directions."""
    a = _frame(["p1"], ["s1"], ["C1"], [1], [1])
    b = _frame(["p1"], ["s1"], ["C1"], [1], [1])
    paired = compute_paired_differences(a, b, id_col=["slide_id", "patch_id"])
    for q_missing in (0.25, 0.5, 0.75):
        target = {"C1": 1 - q_missing, "C2": q_missing}
        bounds = compute_pairwise_bounds(paired, target)
        assert np.isclose(bounds["missing_mass"], q_missing)
        assert np.isclose(bounds["width"], 2 * q_missing)
        assert np.isclose(bounds["upper_bound"] - bounds["observed_diff"], q_missing)
        assert np.isclose(bounds["observed_diff"] - bounds["lower_bound"], q_missing)


def test_diagonal_achievable_set_already_attains_both_endpoints():
    """P13: Theorem 2 said the envelope is sharp "exactly when" the achievable set
    of missing-cell contrasts is ALL of [-1,1]^m. That is too strong. The
    one-dimensional diagonal {t*1} attains both endpoints, so it is a
    counterexample to the "only if" half; the corrected statement asks only that
    the achievable set contain the +1 and -1 vertices on Q-charged missing cells."""
    q = {"C1": 0.5, "C2": 0.5}          # both missing; omega = 1
    diagonal = [np.array([t, t]) for t in np.linspace(-1.0, 1.0, 201)]
    contributions = [sum(q[c] * d for c, d in zip(("C1", "C2"), delta))
                     for delta in diagonal]
    assert np.isclose(max(contributions), 1.0)   # = +omega
    assert np.isclose(min(contributions), -1.0)  # = -omega
    # ... yet the diagonal is a measure-zero subset of the hypercube.
    assert not any(np.allclose(d, [1.0, -1.0]) for d in diagonal)


def test_two_point_achievable_set_attains_endpoints_but_not_interior():
    """P20: endpoint sharpness is not interval identification. With the achievable
    set restricted to the two antipodal vertices {+1, -1}, both endpoints of the
    envelope are attained -- the Theorem 2 condition holds -- yet the identified
    set is those two points, and nothing in between. The upgrade to the whole
    interval needs the achievable set to be connected as well."""
    q = {"C1": 0.5, "C2": 0.5}          # both missing; omega = 1
    two_point = [np.array([1.0, 1.0]), np.array([-1.0, -1.0])]
    contributions = sorted(sum(q[c] * d for c, d in zip(("C1", "C2"), delta))
                           for delta in two_point)
    assert np.isclose(contributions[0], -1.0)   # -omega attained
    assert np.isclose(contributions[-1], 1.0)   # +omega attained
    assert len(contributions) == 2              # ... and the interior is empty
    assert not any(abs(v) < 0.99 for v in contributions)
    # The connected diagonal, by contrast, fills the interval.
    diagonal = [sum(q[c] * t for c in q) for t in np.linspace(-1.0, 1.0, 201)]
    assert any(abs(v) < 0.01 for v in diagonal)


def test_connectedness_is_sufficient_not_necessary_for_interval_identification():
    """P22: connectedness of the achievable set is a SUFFICIENT condition for the
    identified set to be the whole interval, not a necessary one. Two disjoint
    segments can still sweep every intermediate value, so "only if connected"
    would be as over-strong as the hypercube claim P13 removed."""
    q = {"C1": 0.5, "C2": 0.5}
    ts = np.linspace(-1.0, 1.0, 401)
    # Disconnected: one segment with delta_2 = +1, one with delta_2 = -1.
    disconnected = ([np.array([t, 1.0]) for t in ts]
                    + [np.array([t, -1.0]) for t in ts])
    image = sorted(q["C1"] * d[0] + q["C2"] * d[1] for d in disconnected)
    assert np.isclose(image[0], -1.0) and np.isclose(image[-1], 1.0)
    # ... and the interior is swept, despite the set being disconnected.
    gaps = np.diff(image)
    assert gaps.max() < 0.01


def test_support_aware_equals_standardized_with_an_inflated_threshold():
    """P21 (Phase-2A design premise): with the standardized estimate
    Delta_std = Delta_O / (1 - omega), the support-aware rule "declare iff the
    whole envelope clears delta" is ALGEBRAICALLY the standardized rule at the
    inflated threshold (delta + omega) / (1 - omega). Any Phase-2A claim of an
    advantage over standardization must therefore be stated against a
    threshold-matched standardized baseline, not against standardized-at-delta."""
    rng = np.random.default_rng(20260913)
    cells = [f"C{i}" for i in range(10)]
    target = {c: 0.1 for c in cells}
    margin = 0.01
    for _ in range(100):
        n_observed = int(rng.integers(5, 10))          # 0 < omega < 1
        observed = cells[:n_observed]
        n_units = 200
        paired = pd.DataFrame({
            "patient_id": [f"p{i}" for i in range(n_units)],
            "cell": rng.choice(observed, size=n_units),
            "diff": rng.choice([-1, 0, 1], size=n_units, p=[0.3, 0.4, 0.3]),
        })
        bounds = compute_pairwise_bounds(paired, target)
        omega = bounds["missing_mass"]
        standardized = naive_standardized_difference(paired, target)
        assert np.isclose(standardized * (1 - omega), bounds["observed_diff"])
        threshold = (margin + omega) / (1 - omega)
        matched = ("A_BEATS_B" if standardized > threshold else
                   "B_BEATS_A" if standardized < -threshold else "UNRESOLVED")
        assert decide_pairwise(bounds, margin=margin) == matched


def test_per_cell_disagreement_need_not_break_identification():
    """P12: the discarded converse said two completions disagreeing on a missing
    cell make the target risk unidentified. Contributions can cancel: with two
    equally weighted missing cells, completions realising cell risks (0,1) and
    (1,0) disagree on EVERY missing cell yet give the same total target risk."""
    q_missing = 0.5
    k1 = np.array([0.0, 1.0])
    k2 = np.array([1.0, 0.0])
    assert not np.allclose(k1, k2)                     # disagree cell by cell
    assert np.isclose((q_missing * k1).sum(), (q_missing * k2).sum())
    # What non-identification actually requires is that the AGGREGATE differ.
    k3 = np.array([1.0, 1.0])
    assert not np.isclose((q_missing * k1).sum(), (q_missing * k3).sum())


def test_site_only_lookup_exact_value_under_uniform_labels():
    """prop:site-only -- a FIXED site-only rule has an exact target accuracy of
    1/K under label-uniform Q, with zero width, whatever the lookup says."""
    sites, labels = ["s1", "s2", "s3"], [0, 1]
    target = {f"{s}_{l}": 1.0 / (len(sites) * len(labels)) for s in sites for l in labels}
    for g in ({"s1": 0, "s2": 0, "s3": 0}, {"s1": 1, "s2": 0, "s3": 1}):
        acc = sum(w for c, w in target.items()
                  if g[c.rsplit("_", 1)[0]] == int(c.rsplit("_", 1)[1]))
        assert np.isclose(acc, 0.5)


@pytest.mark.skipif(not (SC_ROOT / "results/pilot_study_results.json").exists(),
                    reason="pilot artifact not built")
def test_paper_headline_numbers_match_pilot_artifact():
    """The manuscript's headline comparative numbers must come from the artifact."""
    res = json.loads((SC_ROOT / "results/pilot_study_results.json").read_text())
    cam = res["pathorob_camelyon"]

    # F1: correct artifacts, composite key, complete pairing.
    assert cam["join_key"] == ["slide_id", "patch_id"]
    assert cam["resnet_artifact"] == "results/revision_v4_round4/external_predictions.parquet"
    assert cam["n_patches_paired"] == 5459
    assert cam["n_slides"] == 28
    assert cam["n_unmatched_resnet"] == 0 and cam["n_unmatched_phikon"] == 0
    assert np.isclose(cam["reference_truth_phikon_minus_resnet"], 0.053373, atol=1e-5)

    # The gap is under one cell's target mass, so the rule abstains everywhere.
    for k in ("mask_size_1", "mask_size_2", "mask_size_3", "mask_size_5"):
        assert cam["mask_size_summaries"][k]["sa_resolution_rate"] == 0.0
        assert cam["mask_size_summaries"][k]["sa_false_superiority_rate"] == 0.0
        assert cam["mask_size_summaries"][k]["sa_coverage"] == 1.0

    # F2: the graph entrant is the OOF lookup (0.883), not the registry oracle (1.000).
    lung = res["tcga_lung"]
    assert np.isclose(lung["tss_only_oof_accuracy"], 0.8827, atol=1e-3)
    assert "TSS-Only (OOF)" in lung["candidate_set"]
    oracle = lung["tss_lookup_oracle_diagnostic"]
    assert np.isclose(oracle["accuracy"], 1.0)
    assert oracle["n_label_pure_tss"] == oracle["n_tss"] == 68
    assert lung["resolution_rate"] == 0.0

    # P11: the pairwise audit must report the SAME estimand as the single-model
    # fixed-collection envelope in the same section, i.e. omega = 0.627938, not the
    # pooled-record 0.500 it used before.
    assert lung["estimand"] == "fold_aggregated"
    assert lung["fold_weight_scheme"] == "patient_count"
    assert np.isclose(lung["missing_mass"], 0.6279380674045494)
    assert np.isclose(lung["pooled_estimand_reference"]["missing_mass"], 0.5)
    for pair, det in lung["pairwise_details"].items():
        assert det["support_aware_verdict"] == "UNRESOLVED"
        assert np.isclose(det["missing_mass"], 0.6279380674045494), pair
        assert np.isclose(det["width"], 2 * det["missing_mass"]), pair
        # the aggregate is exactly the pi-weighted mixture of the five fold envelopes
        assert len(det["per_fold"]) == 5
        assert np.isclose(sum(f["weight"] for f in det["per_fold"]), 1.0)
        assert np.isclose(sum(f["weight"] * f["lower_bound"] for f in det["per_fold"]),
                          det["bounds"][0]), pair
        assert np.isclose(sum(f["weight"] * f["upper_bound"] for f in det["per_fold"]),
                          det["bounds"][1]), pair


@pytest.mark.skipif(not (SC_ROOT / "results/revision_v6/pairwise_fold_audit.csv").exists(),
                    reason="pairwise fold audit not built")
def test_pairwise_fold_audit_artifact_is_self_consistent():
    """The exported per-fold audit must let a reader rebuild the aggregate by hand."""
    frame = pd.read_csv(SC_ROOT / "results/revision_v6/pairwise_fold_audit.csv")
    assert len(frame) == 6 * 5                       # six pairs x five folds
    assert sorted(frame.fold.unique().tolist()) == [0, 1, 2, 3, 4]
    for (m_a, m_b), block in frame.groupby(["model_A", "model_B"]):
        assert np.isclose(block.weight.sum(), 1.0), (m_a, m_b)
        assert np.isclose((block.weight * block.missing_mass).sum(),
                          0.6279380674045494), (m_a, m_b)
        # every fold envelope is itself 2*omega_k wide
        assert np.allclose(block.width, 2 * block.missing_mass)
    # fold sizes are the declared 190/190/190/188/188 patient split
    sizes = frame.groupby("fold").n_units.first().tolist()
    assert sizes == [190, 190, 190, 188, 188]


@pytest.mark.skipif(not (SC_ROOT / "results/hier_patient_oof.csv").exists(),
                    reason="OOF artifacts not present")
def test_all_four_graph_entrants_share_one_evaluation_registry():
    """P11/BUOC 2.2: verified on the real artifacts, not on a hand-built array.

    Every predictor in the dominance graph must be scored on the same patients, in
    the same folds, with the same labels and the same TSS codes -- otherwise the
    fold-aggregated contrast mixes evaluation registries.
    """
    import sys
    if str(SC_ROOT) not in sys.path:
        sys.path.insert(0, str(SC_ROOT))
    from soict_siteconfound.run_pilot_study import build_oof_tss_lookup, LUNG_SPLITS

    results = SC_ROOT / "results"
    frames = {
        "MIL-A": pd.read_csv(results / "hier_patient_oof.csv"),
        "MIL-B": pd.read_csv(results / "ier_patient_oof.csv"),
        "Mean-Logistic": pd.read_csv(
            results / "revision_v3/models/mean_logistic/patient_oof.csv"),
        "TSS-Only (OOF)": build_oof_tss_lookup(str(SC_ROOT.parent / LUNG_SPLITS)),
    }
    ref = frames["MIL-A"].set_index("patient_id").sort_index()
    assert len(ref) == 946
    for name, frame in frames.items():
        assert len(frame) == 946, name
        assert not frame.patient_id.duplicated().any(), name
        other = frame.set_index("patient_id").sort_index()
        assert other.index.equals(ref.index), f"{name}: different patients"
        assert other.fold.equals(ref.fold), f"{name}: different fold assignment"
        assert other.label.equals(ref.label), f"{name}: different labels"
        assert other.tss.astype(str).equals(ref.tss.astype(str)), f"{name}: different TSS"
    assert ref.groupby("fold").size().tolist() == [190, 190, 190, 188, 188]


@pytest.mark.skipif(not (SC_ROOT / "results/extended_experiments_results.json").exists(),
                    reason="extended artifact not built")
def test_simulation_protocol_and_coarsening_are_as_declared():
    res = json.loads((SC_ROOT / "results/extended_experiments_results.json").read_text())
    grid = res["simulation_grid"]

    # F4: the sweep has complete support, so SA cannot differ from standardized.
    for v in grid.values():
        assert v["n_seeds"] == 50
        assert np.isclose(v["sa_false_superiority_rate"],
                          v["std_false_superiority_rate"]), \
            "omega ~ 0 here, so the envelope must coincide with standardization"

    assert np.isclose(grid["rho_0.9"]["pooled_false_superiority_rate"], 1.0)
    assert grid["rho_0.0"]["frac_effectively_tied"] == 1.0

    # F5: coarsening uses the documented GDC map (41 lung source sites), not hash()%14.
    coarse = res["domain_coarsening"]
    assert coarse["D1_coarse"]["n_domains"] == 41

    # P11: the coarsening comparison reads the same OOF records as the Sect. 7
    # dominance audit, so it must use the same fold-aggregated estimand.
    assert coarse["estimand"] == "fold_aggregated"
    for res_key in ("D0_fine", "D1_coarse"):
        block = coarse[res_key]
        assert len(block["per_fold"]) == 5
        agg = sum(f["weight"] * f["missing_mass"] for f in block["per_fold"])
        assert np.isclose(agg, block["missing_mass"])
        assert np.isclose(block["width"], 2 * block["missing_mass"]), \
            "pairwise width is 2*omega, not omega"
    assert np.isclose(coarse["D0_fine"]["missing_mass"], 0.627938, atol=1e-5), \
        "must equal the single-model fold-aggregated omega reported in Sect. 7.1"
    assert np.isclose(coarse["D1_coarse"]["missing_mass"], 0.382922, atol=1e-5)
    assert coarse["D1_coarse"]["verdict"] == "UNRESOLVED", \
        "coarsening narrows the envelope but must not manufacture a winner"

    # The superseded pooled estimand is retained for auditability, not reported.
    pooled = coarse["pooled_reference"]
    assert np.isclose(pooled["D0_fine"]["missing_mass"], 0.5)
    assert np.isclose(pooled["D1_coarse"]["missing_mass"], 0.170732, atol=1e-5)
    assert pooled["D1_coarse"]["verdict"] == "UNRESOLVED"
