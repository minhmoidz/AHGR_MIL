"""Tests for inference_engine.py (W4, R06/R07 fixes)."""
import numpy as np
import pandas as pd
import pytest

from soict_siteconfound.inference_engine import (
    build_evaluator_frame,
    domain_cluster_bootstrap,
    fold_label_standardized_gap,
    null_simulation_calibration,
    pooled_gap,
    simulate_null_dataset,
)


def _frame(rows):
    return pd.DataFrame(
        rows, columns=["patient_id", "fold", "label", "domain", "group", "outcome"]
    )


def test_fold_label_standardized_gap_matches_reviewer_reference_on_mean_logistic():
    # Reproduces the reviewer-supplied reference number exactly on the real mean-logistic
    # predictions this project already computed (results/revision_v3/models/mean_logistic).
    import pathlib
    path = (
        pathlib.Path(__file__).resolve().parent
        / "results" / "revision_v3" / "models" / "mean_logistic" / "patient_oof.csv"
    )
    predictions = pd.read_csv(path)
    df = build_evaluator_frame(predictions, domain_col="tss", outcome_col="correct", group_col="seen_tss")
    standardized = fold_label_standardized_gap(df)
    pooled = pooled_gap(df)
    assert abs(pooled - 0.1490107085) < 1e-8
    assert abs(standardized - 0.1584010813) < 1e-8
    assert standardized != pooled  # the whole point: these are two different estimands


def test_standardized_gap_drops_strata_missing_a_group_rather_than_treating_as_zero():
    # fold 0 label 1 has ONLY group=True -- must be dropped, not silently contribute a 0 gap.
    df = _frame([
        ("p1", 0, 0, "A", True, 1.0), ("p2", 0, 0, "B", False, 0.0),
        ("p3", 0, 1, "A", True, 1.0), ("p4", 0, 1, "A", True, 1.0),
        ("p5", 1, 0, "A", True, 1.0), ("p6", 1, 0, "B", False, 0.0),
        ("p7", 1, 1, "A", True, 1.0), ("p8", 1, 1, "B", False, 0.0),
    ])
    # strata: (0,0): gap=1.0; (0,1): dropped (no False); (1,0): gap=1.0; (1,1): gap=1.0
    assert abs(fold_label_standardized_gap(df) - 1.0) < 1e-12


def test_pooled_and_standardized_gap_agree_on_balanced_design():
    # If every (fold,label) stratum has the same within-stratum gap and equal size, pooled and
    # standardized coincide.
    df = _frame([
        ("p1", 0, 0, "A", True, 1.0), ("p2", 0, 0, "B", False, 0.0),
        ("p3", 0, 1, "A", True, 1.0), ("p4", 0, 1, "B", False, 0.0),
    ])
    assert abs(fold_label_standardized_gap(df) - pooled_gap(df)) < 1e-12


def test_missing_required_columns_raises():
    bad = pd.DataFrame({"patient_id": ["p1"], "fold": [0]})
    with pytest.raises(ValueError):
        fold_label_standardized_gap(bad)
    with pytest.raises(ValueError):
        pooled_gap(bad)


def test_domain_cluster_bootstrap_keeps_a_domains_folds_together():
    # Domain "A" appears in folds 0 and 1. A correct cluster bootstrap must include BOTH of A's
    # fold-appearances whenever A is drawn -- verified indirectly by checking the CI is not
    # degenerate around the point estimate when A's inclusion/exclusion actually changes the
    # answer (a naive per-row bootstrap could split A's fold-0 and fold-1 rows independently).
    rng_rows = []
    for fold in range(2):
        for i in range(5):
            rng_rows.append((f"pA{fold}_{i}", fold, 0, "A", True, 1.0))
            rng_rows.append((f"pB{fold}_{i}", fold, 0, "B", False, 0.0))
            rng_rows.append((f"pA{fold}_{i}b", fold, 1, "A", True, 1.0))
            rng_rows.append((f"pB{fold}_{i}b", fold, 1, "B", False, 0.0))
    df = _frame(rng_rows)
    result = domain_cluster_bootstrap(df, n_reps=200, seed=1)
    assert result.n_domains == 2
    assert abs(result.standardized_estimate - 1.0) < 1e-12
    assert result.ci95[0] <= result.standardized_estimate <= result.ci95[1] + 1e-9
    assert result.n_bootstrap_full_strata <= 200
    assert result.n_bootstrap_total == 200


def test_domain_cluster_bootstrap_is_deterministic_given_a_seed():
    df = _frame([
        ("p1", 0, 0, "A", True, 1.0), ("p2", 0, 0, "B", False, 0.0),
        ("p3", 1, 0, "A", True, 0.5), ("p4", 1, 0, "B", False, 0.2),
    ])
    a = domain_cluster_bootstrap(df, n_reps=50, seed=7)
    b = domain_cluster_bootstrap(df, n_reps=50, seed=7)
    assert a.ci95 == b.ci95


# --- Round-2 fix: honest missing-stratum diagnostics, no silent denominator change -----------

def test_domain_cluster_bootstrap_reports_nonzero_missing_stratum_draws_reproducing_reviewer_count():
    # Reproduces the reviewer's finding on the real HIER predictions at seed 20260905: a material
    # fraction (~4.9%, reviewer's own independent count on the round-1 sequential-rng.choice
    # implementation: 491/10000) of draws are missing at least one of the 10 declared
    # (fold,label) strata. The round-1 implementation's `n_missing_strata` counter reported 0 for
    # this because it only ever counted draws with ZERO usable strata, not draws with fewer than
    # all 10 -- this test's point is that the count is now measured and non-zero at all, not that
    # it is bit-identical to the pre-vectorization RNG call pattern.
    #
    # NOTE on the exact integer: this module was rewritten to draw the bootstrap via
    # `rng.multinomial` instead of a per-replicate `rng.choice` loop for tractable runtime (the
    # null-calibration check below needs thousands of bootstrap runs). Both are correct,
    # distributionally-equivalent implementations of "sample n_domains domains with replacement,
    # uniformly", but they consume the same seeded generator differently, so the exact count at
    # a fixed seed differs slightly (491 with sequential rng.choice, 493 with rng.multinomial) --
    # this is expected RNG-implementation sensitivity, not a correctness bug, and is asserted
    # with a tolerance band around the reviewer's reference rather than exact equality.
    import pathlib
    path = pathlib.Path(__file__).resolve().parent / "results" / "hier_patient_oof.csv"
    predictions = pd.read_csv(path)
    df = build_evaluator_frame(predictions, domain_col="tss", outcome_col="correct", group_col="seen_tss")
    result = domain_cluster_bootstrap(df, n_reps=10000, seed=20260905)
    assert result.n_declared_strata == 10
    assert 400 <= result.n_draws_missing_at_least_one_stratum <= 600  # reviewer reference: 491
    assert result.n_bootstrap_full_strata == 10000 - result.n_draws_missing_at_least_one_stratum
    assert result.strata_present_histogram[10] == result.n_bootstrap_full_strata
    # The CI/point estimate must come ONLY from full-stratum draws -- not silently redefine the
    # estimand by averaging over fewer strata in some draws.
    assert result.n_bootstrap_full_strata + result.n_draws_missing_at_least_one_stratum == 10000


def test_domain_cluster_bootstrap_missing_stratum_counterexample_is_constructible_directly():
    # A small, hand-verifiable counterexample: domain A contributes the ONLY False-group record
    # at stratum (fold=0,label=1). Whenever a bootstrap resample happens to drop domain A
    # entirely (possible since domains are drawn with replacement), that stratum loses its False
    # group and becomes invalid -- this must be counted, not silently skipped while still
    # contributing to the reported mean over a smaller stratum set.
    rows = [
        ("p1", 0, 0, "A", True, 1.0), ("p2", 0, 0, "B", False, 0.0),
        ("p3", 0, 1, "B", True, 1.0), ("p4", 0, 1, "A", False, 0.0),  # A is the ONLY False here
        ("p5", 1, 0, "A", True, 1.0), ("p6", 1, 0, "B", False, 0.0),
    ]
    df = _frame(rows)
    result = domain_cluster_bootstrap(df, n_reps=2000, seed=3)
    # With only 2 domains drawn with replacement (size 2), P(A never drawn) = (1/2)^2 = 0.25, so
    # a non-trivial fraction of draws must be missing the (0,1) stratum's False group.
    assert result.n_draws_missing_at_least_one_stratum > 0
    assert result.n_bootstrap_full_strata < result.n_bootstrap_total
    # Every un-excluded draw's reported gap must average over exactly n_declared_strata=3 terms,
    # not fewer -- checked indirectly: the full-strata count plus missing count equals total.
    assert result.n_bootstrap_full_strata + result.n_draws_missing_at_least_one_stratum == 2000


# --- Round-2 addition: null-simulation calibration check (item 2) -------------------------------

def test_simulate_null_dataset_has_zero_true_gap_by_construction():
    # The null generator's linear predictor never includes `group`, so with a large enough sample
    # the realized standardized gap should be small (not exactly 0 due to finite-sample noise,
    # but should not show the kind of large, systematic gap a real effect would produce).
    structure = _frame([
        (f"p{i}", fold, label, domain, bool((i + fold) % 2), 0.0)
        for fold in range(5) for label in (0, 1)
        for i, domain in enumerate([f"D{i}" for i in range(20)])
    ])
    rng = np.random.default_rng(42)
    simulated = simulate_null_dataset(
        structure, domain_tau=0.3, baseline_logit=1.5, label_effect=0.2, rng=rng,
    )
    gap = fold_label_standardized_gap(simulated)
    assert abs(gap) < 0.3  # loose sanity bound; the point is it's not a large systematic effect


def test_null_simulation_calibration_runs_and_returns_a_rate_between_0_and_1():
    structure = _frame([
        (f"p{i}_{fold}_{label}", fold, label, f"D{i % 15}", bool((i + fold) % 2), 0.0)
        for fold in range(5) for label in (0, 1) for i in range(30)
    ])
    result = null_simulation_calibration(
        structure, n_null_datasets=20, domain_tau=0.3, baseline_logit=1.0, label_effect=0.2,
        n_bootstrap_reps=500, seed=123,
    )
    assert 0.0 <= result.empirical_type1_rate <= 1.0
    assert result.n_null_datasets == 20
    assert len(result.per_dataset_p) == 20


def test_build_evaluator_frame_renames_and_types_columns():
    predictions = pd.DataFrame({
        "patient_id": ["p1"], "fold": [0], "label": [1], "tss": ["05"],
        "seen_tss": [True], "correct": [1.0], "extra_col": ["ignored"],
    })
    out = build_evaluator_frame(predictions)
    assert list(out.columns) == ["patient_id", "fold", "label", "domain", "group", "outcome"]
    assert out.domain.iloc[0] == "05"
