"""Counterexample and correctness tests for bounds_engine.py (W2, R01/R02/R09/R10/R19).

Run with: python3 -m pytest soict_siteconfound/test_bounds_engine.py -q
"""
import pandas as pd
import pytest

from soict_siteconfound.bounds_engine import (
    CABVValidationError,
    PredictorType,
    cell_accuracy_from_predictions,
    fixed_collection_accuracy_bounds,
    predictor_aware_accuracy_bounds,
    pushforward_target,
    q_alpha,
    q_obs,
    q_restricted,
    q_siteweighted,
    q_uniform,
    site_only_lookup,
    support_levels,
    unsupported_mass,
    validate_cell_accuracy,
    validate_interval,
    validate_target,
)


def _registry(rows):
    return pd.DataFrame(rows, columns=["patient_id", "domain", "label"])


# --- Proposition 2: site-only predictor is EXACT, not an interval (fixes R02) --------------

def test_site_only_uniform_target_gives_exactly_one_over_k_regardless_of_domain_weights():
    # Two domains, both single-label in training (so g is fully determined), K=2 classes.
    train = _registry([
        ("p1", "A", 0), ("p2", "A", 0), ("p3", "B", 1), ("p4", "B", 1),
    ])
    g = site_only_lookup(train)
    assert g == {"A": 0, "B": 1}
    # Uniform-in-label-per-site target with ARBITRARY, unequal site weights.
    target = {("A", 0): 0.1, ("A", 1): 0.1, ("B", 0): 0.4, ("B", 1): 0.4}
    bounds = predictor_aware_accuracy_bounds(
        target, observed_cell_accuracy={}, predictor_type=PredictorType.SITE_ONLY,
        site_only_lookup_table=g,
    )
    assert bounds.is_exact
    assert abs(bounds.lower - 0.5) < 1e-12
    assert abs(bounds.upper - 0.5) < 1e-12
    assert bounds.missing_cell_bound_rule == "EXACT_site_only_lookup_no_positivity_needed"


def test_site_only_predictor_on_nonuniform_target_is_exact_but_not_one_over_k():
    train = _registry([("p1", "A", 0), ("p2", "B", 1)])
    g = site_only_lookup(train)
    # All target mass on the cell where g is correct.
    target = {("A", 0): 1.0}
    bounds = predictor_aware_accuracy_bounds(
        target, {}, PredictorType.SITE_ONLY, site_only_lookup_table=g,
    )
    assert bounds.lower == bounds.upper == 1.0
    target_wrong = {("A", 1): 1.0}
    bounds_wrong = predictor_aware_accuracy_bounds(
        target_wrong, {}, PredictorType.SITE_ONLY, site_only_lookup_table=g,
    )
    assert bounds_wrong.lower == bounds_wrong.upper == 0.0


def test_site_only_predictor_requires_default_for_unseen_domain():
    g = {"A": 0}
    target = {("Z", 0): 1.0}
    with pytest.raises(ValueError):
        predictor_aware_accuracy_bounds(target, {}, PredictorType.SITE_ONLY, site_only_lookup_table=g)
    bounds = predictor_aware_accuracy_bounds(
        target, {}, PredictorType.SITE_ONLY, site_only_lookup_table=g, default_label=0,
    )
    assert bounds.lower == 1.0


# --- Constant predictor: also exact (Proposition 1' counterexample to the old iff) ----------

def test_constant_predictor_is_exact_even_with_missing_cells():
    # Constant predictor c=0 is correct at every observed (s,0) cell and wrong at every (s,1).
    observed = {("A", 0): 1.0, ("B", 0): 1.0}
    target = {("A", 0): 0.5, ("A", 1): 0.5}  # (A,1) is missing from observed_cell_accuracy
    bounds = predictor_aware_accuracy_bounds(
        target, observed, PredictorType.CONSTANT, default_label=0,
    )
    # Constant predictor always predicts 0: correct on (A,0) [weight .5], wrong on (A,1) [weight .5]
    assert bounds.is_exact
    assert abs(bounds.lower - 0.5) < 1e-12
    assert abs(bounds.upper - 0.5) < 1e-12


def test_constant_predictor_rejects_inconsistent_observed_accuracies():
    observed = {("A", 0): 1.0, ("B", 0): 0.3}  # not actually constant behavior for c=0
    with pytest.raises(ValueError):
        predictor_aware_accuracy_bounds(
            {("A", 0): 1.0}, observed, PredictorType.CONSTANT, default_label=0,
        )


# --- Generic predictor: full support collapses to a point; missing support gives an interval -

def test_generic_predictor_collapses_to_point_under_full_support():
    observed = {("A", 0): 1.0, ("A", 1): 0.0, ("B", 0): 1.0, ("B", 1): 1.0}
    target = q_uniform(_registry([
        ("p1", "A", 0), ("p2", "A", 1), ("p3", "B", 0), ("p4", "B", 1),
    ]))
    bounds = predictor_aware_accuracy_bounds(target, observed, PredictorType.GENERIC)
    assert bounds.is_exact
    assert abs(bounds.lower - 0.75) < 1e-12
    assert bounds.lower == bounds.upper


def test_generic_predictor_missing_cell_widens_interval_using_0_1_default():
    observed = {("A", 0): 1.0, ("A", 1): 1.0}  # (B, *) entirely missing
    registry = _registry([("p1", "A", 0), ("p2", "A", 1), ("p3", "B", 0), ("p4", "B", 1)])
    target = q_uniform(registry)
    bounds = predictor_aware_accuracy_bounds(target, observed, PredictorType.GENERIC)
    assert not bounds.is_exact
    assert abs(bounds.lower - 0.5) < 1e-12
    assert abs(bounds.upper - 1.0) < 1e-12
    assert bounds.missing_cell_bound_rule == "GENERIC_[0,1]_worst_case"


def test_generic_predictor_never_silently_fills_missing_test_cells_from_train():
    # Regression guard: a GENERIC predictor bound must only ever use observed_cell_accuracy
    # entries the caller explicitly passed (e.g. from a TEST split), never invent a value for
    # a cell absent from that mapping, even if it happens to exist in some other split.
    observed_test_only = {("A", 0): 1.0}  # simulate: (B, *) exists in train but not in this dict
    target = {("A", 0): 0.5, ("B", 0): 0.5}
    bounds = predictor_aware_accuracy_bounds(target, observed_test_only, PredictorType.GENERIC)
    assert bounds.n_missing_cells == 1
    assert not bounds.is_exact


# --- Q construction: multi-class, arbitrary weights, restricted/empty (R09, R10, R19) -------

def test_q_uniform_and_q_obs_are_probability_distributions():
    registry = _registry([
        ("p1", "A", 0), ("p2", "A", 1), ("p3", "B", 0), ("p4", "C", 2),
    ])
    for target in (q_uniform(registry), q_obs(registry)):
        assert abs(sum(target.values()) - 1.0) < 1e-9


def test_q_siteweighted_handles_multilabel_sites_correctly_not_assuming_purity():
    # Site A has BOTH labels present (2 patients), site B is pure (1 patient). The old code
    # assumed every site is single-label and set observed mass to 1/n_labels universally --
    # that formula is wrong here because site A's true patient share is 2/3, not implicitly 1/2.
    registry = _registry([
        ("p1", "A", 0), ("p2", "A", 1), ("p3", "B", 0),
    ])
    target = q_siteweighted(registry, label_universe=[0, 1])
    # domain A: patient share 2/3, split uniformly over 2 labels -> 1/3 each
    # domain B: patient share 1/3, split uniformly over 2 labels -> 1/6 each
    assert abs(target[("A", 0)] - 1 / 3) < 1e-9
    assert abs(target[("A", 1)] - 1 / 3) < 1e-9
    assert abs(target[("B", 0)] - 1 / 6) < 1e-9
    assert abs(target[("B", 1)] - 1 / 6) < 1e-9
    assert abs(sum(target.values()) - 1.0) < 1e-9


def test_support_levels_separates_pair_specific_any_pair_all_label_for_three_classes():
    # Kidney-like: 3 labels. Site X has labels {0,1} only (2 of 3) -- any-pair yes, all-label no.
    registry = _registry([
        ("p1", "X", 0), ("p2", "X", 1), ("p3", "Y", 0), ("p4", "Y", 1), ("p5", "Y", 2),
    ])
    levels = support_levels(registry, label_universe=[0, 1, 2])
    assert levels["all_label_domains"] == {"Y"}
    assert levels["any_pair_domains"] == {"X", "Y"}
    assert levels["pair_specific_supported_domains"]["0|1"] == {"X", "Y"}
    assert levels["pair_specific_supported_domains"]["0|2"] == {"Y"}
    assert levels["pair_specific_supported_domains"]["1|2"] == {"Y"}


def test_q_restricted_is_not_defined_when_no_domain_has_all_labels():
    registry = _registry([("p1", "A", 0), ("p2", "B", 1)])  # both sites single-label
    target, diag = q_restricted(registry, label_universe=[0, 1])
    assert target is None
    assert diag["status"] == "NOT_DEFINED"


def test_q_restricted_computes_real_retained_mass_not_hardcoded_one():
    # Old code hard-coded mass_restr=1.0 whenever ANY site qualified. Here only site Y (2 of 3
    # patients) qualifies for all 2 labels, so retained mass must be 2/3, not 1.0.
    registry = _registry([("p1", "A", 0), ("p2", "Y", 0), ("p3", "Y", 1)])
    target, diag = q_restricted(registry, label_universe=[0, 1])
    assert diag["status"] == "DEFINED"
    assert abs(diag["retained_patient_mass_fraction"] - 2 / 3) < 1e-12
    assert diag["qualifying_domains"] == ["Y"]
    assert abs(sum(target.values()) - 1.0) < 1e-9  # target itself still normalizes to 1


def test_q_alpha_identity_omega_scales_linearly_with_alpha():
    registry = _registry([("p1", "A", 0), ("p2", "B", 1)])  # single-label sites, K=2
    observed = {("A", 0), ("B", 1)}
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        target = q_alpha(registry, alpha, label_universe=[0, 1])
        omega = sum(w for c, w in target.items() if c not in observed)
        # omega_uniform for this registry (2 sites x 2 labels, 2 observed) is 0.5
        assert abs(omega - alpha * 0.5) < 1e-9


# --- Pushforward / coarsening (R04 fix): must use the FULL target grid, not just observed cells,
# and must NOT always collapse omega to 0 --------------------------------------------------

def test_pushforward_does_not_always_resolve_missing_cells_counterexample():
    # Domains A and B are BOTH label-0-only. Merging them into one coarse domain "AB" still
    # never observes label 1 anywhere -- the old (buggy) implementation, which only pushed
    # forward already-OBSERVED D0 cells, could not distinguish this from a case that does
    # resolve, and always reported omega=0 after coarsening. This is the required counterexample
    # showing coarsening does not always drive omega to 0.
    registry = _registry([("p1", "A", 0), ("p2", "B", 0)])
    target = q_uniform(registry, label_universe=[0, 1])  # 4 cells, weight .25 each
    domain_map = {"A": "AB", "B": "AB"}
    pushed = pushforward_target(target, domain_map)
    assert set(pushed) == {("AB", 0), ("AB", 1)}
    assert abs(pushed[("AB", 0)] - 0.5) < 1e-12
    assert abs(pushed[("AB", 1)] - 0.5) < 1e-12
    observed_d1 = {("AB", 0)}  # label 1 still never observed after merging
    assert abs(unsupported_mass(pushed, observed_d1) - 0.5) < 1e-12  # NOT zero


def test_pushforward_can_resolve_missing_cells_when_labels_complement():
    # Domain A is label-0-only, domain B is label-1-only. Merging them DOES make both labels
    # observed at the coarse domain -- this is the genuine resolution case, contrasted with the
    # counterexample above so the two are not conflated.
    registry = _registry([("p1", "A", 0), ("p2", "B", 1)])
    target = q_uniform(registry, label_universe=[0, 1])
    domain_map = {"A": "AB", "B": "AB"}
    pushed = pushforward_target(target, domain_map)
    observed_d1 = {("AB", 0), ("AB", 1)}
    assert unsupported_mass(pushed, observed_d1) == 0.0


def test_pushforward_must_use_full_grid_not_only_observed_cells():
    # Regression guard for the original R04 bug: pushing forward only the OBSERVED d0 cells
    # (instead of the full target grid) trivially always finds omega=0, because it never
    # includes a cell that could fail to be observed after remapping.
    registry = _registry([("p1", "A", 0), ("p2", "B", 0)])
    target = q_uniform(registry, label_universe=[0, 1])
    observed_d0_only_target = {c: w for c, w in target.items() if c in {("A", 0), ("B", 0)}}
    domain_map = {"A": "AB", "B": "AB"}
    buggy = pushforward_target(observed_d0_only_target, domain_map)
    assert unsupported_mass(buggy, {("AB", 0)}) == 0.0  # the bug: looks fully resolved
    correct = pushforward_target(target, domain_map)  # full grid
    assert unsupported_mass(correct, {("AB", 0)}) > 0.0  # the truth: label 1 still missing


def test_domain_coarsening_counterexample_raw_target_not_identified_by_renaming():
    """Worked counterexample (10-day plan Section 4.3):
    Two raw sites a, b; only (a, 0) and (b, 1) are observed, both with accuracy 0.9.
    Q_raw is uniform on 4 cells {(a,0), (a,1), (b,0), (b,1)}, weight 0.25 each.
    Observed mass is 0.50, missing mass is 0.50.
    Generic identified region on raw target is [0.45, 0.95] (width 0.50).

    Coarsen a, b into single source z.
    Q_push(z, 0) = 0.5, Q_push(z, 1) = 0.5.
    At coarse resolution, z is observed for both label 0 (from a) and label 1 (from b),
    each with observed accuracy 0.9.
    Coarse plug-in target accuracy is 0.90 (width 0.0).

    However, renaming does NOT identify the raw estimand!
    Consider two compatible completions of the unobserved population cell risks:
      Completion 1: r_f(a, 1) = 0.1, r_f(b, 0) = 0.1 -> R_{Q_raw}(f) = 0.25*(0.9+0.1+0.1+0.9) = 0.50
      Completion 2: r_f(a, 1) = 0.9, r_f(b, 0) = 0.9 -> R_{Q_raw}(f) = 0.25*(0.9+0.9+0.9+0.9) = 0.90
    Both completions produce the exact same observed coarse conditional accuracies (0.9, 0.9)
    and coarse target risk 0.90, but raw target risks differ by 0.40.
    Hence, domain coarsening changes the estimand (D0 vs D1 sensitivity); it does NOT
    tighten or identify the raw estimand without mixture-matching or risk-homogeneity assumptions.
    """
    observed_raw = {("a", 0): 0.9, ("b", 1): 0.9}
    raw_registry = _registry([("p1", "a", 0), ("p2", "b", 1)])
    q_raw = q_uniform(raw_registry, label_universe=[0, 1])
    assert q_raw == {("a", 0): 0.25, ("a", 1): 0.25, ("b", 0): 0.25, ("b", 1): 0.25}

    raw_bounds = predictor_aware_accuracy_bounds(q_raw, observed_raw, PredictorType.GENERIC)
    assert abs(raw_bounds.lower - 0.45) < 1e-12
    assert abs(raw_bounds.upper - 0.95) < 1e-12
    assert abs(raw_bounds.n_missing_target_mass - 0.50) < 1e-12

    # Coarsening map: a -> z, b -> z
    domain_map = {"a": "z", "b": "z"}
    q_push = pushforward_target(q_raw, domain_map)
    assert q_push == {("z", 0): 0.5, ("z", 1): 0.5}

    # Coarse observed data pools (a, 0) and (b, 1) under z
    observed_coarse = {("z", 0): 0.9, ("z", 1): 0.9}
    coarse_bounds = predictor_aware_accuracy_bounds(q_push, observed_coarse, PredictorType.GENERIC)
    assert coarse_bounds.is_exact
    assert abs(coarse_bounds.lower - 0.90) < 1e-12
    assert abs(coarse_bounds.upper - 0.90) < 1e-12

    # Compatible completions on raw target
    raw_risk_1 = 0.25 * 0.9 + 0.25 * 0.1 + 0.25 * 0.1 + 0.25 * 0.9
    raw_risk_2 = 0.25 * 0.9 + 0.25 * 0.9 + 0.25 * 0.9 + 0.25 * 0.9
    assert abs(raw_risk_1 - 0.50) < 1e-12
    assert abs(raw_risk_2 - 0.90) < 1e-12
    assert raw_bounds.lower <= raw_risk_1 <= raw_bounds.upper
    assert raw_bounds.lower <= raw_risk_2 <= raw_bounds.upper
    assert abs(raw_risk_2 - raw_risk_1) == 0.40



# --- R05: fixed-collection (per-fold) OOF bounds must be at least as wide as the pooled bound --

def test_fixed_collection_bounds_are_at_least_as_wide_as_pooled():
    # Two folds. Fold 0 only ever sees domain A; fold 1 only ever sees domain B. Pooling both
    # folds' predictions covers both domains (full support), but each INDIVIDUAL fold's own
    # predictor only ever observed one of them -- R05's point is that this is a materially
    # different, wider object than the pooled one.
    predictions = pd.DataFrame({
        "fold": [0, 0, 1, 1],
        "domain": ["A", "A", "B", "B"],
        "label": [0, 1, 0, 1],
        "correct": [1.0, 1.0, 0.0, 0.0],
    })
    target = {("A", 0): 0.25, ("A", 1): 0.25, ("B", 0): 0.25, ("B", 1): 0.25}
    fixed = fixed_collection_accuracy_bounds(predictions, target, weight_scheme="uniform")
    # Fold 0 alone: observes A fully (both cells), B entirely missing -> lower=.5*1+.5*0=.5, upper=.5*1+.5*1=1.0
    # Fold 1 alone: observes B fully (both cells, acc 0), A entirely missing -> lower=0, upper=.5
    # Combined at pi=.5 each: lower = .5*.5 + .5*0 = .25 ; upper = .5*1.0 + .5*.5 = .75
    assert abs(fixed.lower - 0.25) < 1e-12
    assert abs(fixed.upper - 0.75) < 1e-12
    # Pooled (single GENERIC predictor over the union of both folds' predictions) sees full
    # support (all 4 cells observed) and collapses to an exact point:
    pooled_cell_acc = cell_accuracy_from_predictions(predictions)
    pooled = predictor_aware_accuracy_bounds(target, pooled_cell_acc, PredictorType.GENERIC)
    assert pooled.is_exact
    assert abs(pooled.lower - 0.5) < 1e-12
    # The fixed-collection interval [.25,.75] properly contains the pooled point .5, and is
    # strictly wider than the (zero-width) pooled result -- pooling across folds understates
    # uncertainty relative to treating each fold's model as its own fixed predictor.
    assert fixed.lower < pooled.lower <= fixed.upper
    assert (fixed.upper - fixed.lower) > 0.0


def test_fixed_collection_weight_schemes_are_declared_not_defaulted():
    predictions = pd.DataFrame({
        "fold": [0, 0, 0, 1],
        "domain": ["A", "A", "A", "B"],
        "label": [0, 0, 0, 0],
        "correct": [1.0, 1.0, 1.0, 1.0],
    })
    target = {("A", 0): 0.5, ("B", 0): 0.5}
    uniform = fixed_collection_accuracy_bounds(predictions, target, weight_scheme="uniform")
    by_count = fixed_collection_accuracy_bounds(predictions, target, weight_scheme="patient_count")
    assert abs(uniform.fold_weights[0] - 0.5) < 1e-12
    assert abs(by_count.fold_weights[0] - 0.75) < 1e-12  # fold 0 has 3 of 4 patients
    with pytest.raises(ValueError):
        fixed_collection_accuracy_bounds(predictions, target, weight_scheme="bogus")


# --- W3 input validation: reject malformed Q/accuracy/interval/predictor-declaration inputs ---

def test_validate_target_rejects_negative_weight():
    with pytest.raises(CABVValidationError):
        validate_target({("A", 0): -0.5, ("A", 1): 1.5})


def test_validate_target_rejects_nan_weight():
    with pytest.raises(CABVValidationError):
        validate_target({("A", 0): float("nan"), ("A", 1): 1.0})


def test_validate_target_rejects_weights_not_summing_to_one():
    with pytest.raises(CABVValidationError):
        validate_target({("A", 0): 0.3, ("A", 1): 0.3})  # sums to 0.6


def test_validate_target_accepts_a_valid_distribution():
    validate_target({("A", 0): 0.5, ("A", 1): 0.5})  # must not raise


def test_validate_cell_accuracy_rejects_out_of_range_values():
    with pytest.raises(CABVValidationError):
        validate_cell_accuracy({("A", 0): 1.5})
    with pytest.raises(CABVValidationError):
        validate_cell_accuracy({("A", 0): -0.1})
    with pytest.raises(CABVValidationError):
        validate_cell_accuracy({("A", 0): float("nan")})


def test_validate_interval_rejects_reversed_bounds():
    with pytest.raises(CABVValidationError):
        validate_interval(0.8, 0.2)
    validate_interval(0.2, 0.8)  # must not raise


def test_predictor_aware_bounds_rejects_bad_target_before_computing():
    bad_target = {("A", 0): -1.0, ("A", 1): 2.0}
    with pytest.raises(CABVValidationError):
        predictor_aware_accuracy_bounds(bad_target, {("A", 0): 0.5}, PredictorType.GENERIC)


def test_predictor_aware_bounds_rejects_out_of_range_observed_accuracy():
    target = {("A", 0): 0.5, ("A", 1): 0.5}
    with pytest.raises(CABVValidationError):
        predictor_aware_accuracy_bounds(target, {("A", 0): 1.7}, PredictorType.GENERIC)


def test_predictor_aware_bounds_rejects_inconsistent_site_only_declaration():
    # Declares g(A)=0, but the supplied observed data shows (A,0) was actually WRONG (acc=0.0)
    # -- a genuine site-only predictor could never produce that, so the declaration is rejected.
    target = {("A", 0): 1.0}
    g = {"A": 0}
    with pytest.raises(CABVValidationError):
        predictor_aware_accuracy_bounds(
            target, {("A", 0): 0.0}, PredictorType.SITE_ONLY, site_only_lookup_table=g,
        )


def test_predictor_aware_bounds_rejects_reversed_declared_missing_cell_interval():
    target = {("A", 0): 0.5, ("A", 1): 0.5}
    with pytest.raises(CABVValidationError):
        predictor_aware_accuracy_bounds(
            target, {}, PredictorType.GENERIC,
            missing_cell_interval={("A", 0): (0.8, 0.2), ("A", 1): (0.0, 1.0)},
        )


def test_cell_accuracy_from_predictions_is_patient_level_groupby():
    predictions = pd.DataFrame({
        "domain": ["A", "A", "B"], "label": [0, 0, 1], "correct": [1.0, 0.0, 1.0],
    })
    acc = cell_accuracy_from_predictions(predictions)
    assert abs(acc[("A", 0)] - 0.5) < 1e-12
    assert acc[("B", 1)] == 1.0


def test_certify_within_fold_audit_prevents_cv_false_positives():
    from soict_siteconfound.identifiability_certificate import certify

    # CV role swapping across folds: p1 train/p2 test in fold 0; p2 train/p1 test in fold 1
    # Both folds are strictly patient-disjoint within fold
    df_clean_cv = pd.DataFrame([
        {"patient_id": "p1", "tss": "01", "label": 0, "slide_id": "s1", "split": "train", "fold": 0},
        {"patient_id": "p2", "tss": "01", "label": 1, "slide_id": "s2", "split": "test", "fold": 0},
        {"patient_id": "p2", "tss": "01", "label": 1, "slide_id": "s2", "split": "train", "fold": 1},
        {"patient_id": "p1", "tss": "01", "label": 0, "slide_id": "s1", "split": "test", "fold": 1},
    ])
    cert = certify(df_clean_cv, "task_cv", split_col="split", fold_col="fold")
    assert "PATIENT-OVERLAP" not in cert["findings"]
    assert cert["split_audit"]["status"] == "ASSESSED"
    assert cert["split_audit"]["num_folds"] == 2
    assert cert["split_audit"]["folds_with_patient_overlap"] == 0
    assert cert["split_audit"]["total_within_fold_patient_overlap"] == 0

    # Genuine within-fold overlap: p1 in both train and test of fold 0
    df_leak = pd.DataFrame([
        {"patient_id": "p1", "tss": "01", "label": 0, "slide_id": "s1", "split": "train", "fold": 0},
        {"patient_id": "p1", "tss": "01", "label": 1, "slide_id": "s2", "split": "test", "fold": 0},
    ])
    cert_leak = certify(df_leak, "task_leak", split_col="split", fold_col="fold")
    assert "PATIENT-OVERLAP" in cert_leak["findings"]
    assert cert_leak["split_audit"]["folds_with_patient_overlap"] == 1
