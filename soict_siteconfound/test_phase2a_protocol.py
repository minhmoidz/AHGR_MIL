"""Freeze guards for the Phase-2A pre-registered protocol (v2.2).

These tests run no experiment. They assert that the protocol, its config and the
frozen decision margin cannot drift apart silently, and that the design decisions
made during author review survive later edits: changing the design requires
editing the config, the recorded hash in PHASE2A_PROTOCOL.md, and the literal
below -- three places, visibly.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "phase2a_config.json"
PROTOCOL = ROOT / "PHASE2A_PROTOCOL.md"
ORACLE_ARTIFACT = ROOT / "results" / "phase2a" / "oracle_validation.json"

# Frozen 2026-09-13 (v2.2, after the profiling run exposed the tie convention),
# before any confirmatory Phase-2A run.
FROZEN_CONFIG_SHA256 = "dcd6f1e28b56a554fad4aa8d1951094b39756c2237627b32bfc2f31337cd0f8a"
SUPERSEDED_V2_1_SHA256 = "3d508743bdd2ee7b51924b9a457d8a4fff49873f292916bc6c01a67ed07d6216"
SUPERSEDED_V1_SHA256 = "31c1a5793fae0348bf0973885ce70033b390e56c089e6cc46062cd5ebf095539"
SUPERSEDED_V2_SHA256 = "2214815bfd35d64a41d14ee55e3571913e720d5dc39994c5221c55c495cbc6cf"
FROZEN_DELTA = 0.01


def _config() -> dict:
    return json.loads(CONFIG.read_text())


def test_config_hash_is_frozen_and_matches_the_protocol_document():
    digest = hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    assert digest == FROZEN_CONFIG_SHA256, (
        "phase2a_config.json changed. If the change is intended and pre-run, update "
        "FROZEN_CONFIG_SHA256 and the hash in PHASE2A_PROTOCOL.md together."
    )
    recorded = re.search(r"Config SHA256:\*\* `([0-9a-f]{64})`", PROTOCOL.read_text())
    assert recorded is not None, "PHASE2A_PROTOCOL.md must record the config hash"
    assert recorded.group(1) == digest


def test_version_history_is_kept_not_overwritten():
    cfg = _config()
    assert cfg["protocol_id"].endswith("v2.2")
    superseded = [entry["sha256"] for entry in cfg["supersedes"]]
    assert superseded == [SUPERSEDED_V1_SHA256, SUPERSEDED_V2_SHA256, SUPERSEDED_V2_1_SHA256]
    text = PROTOCOL.read_text()
    assert SUPERSEDED_V1_SHA256[:12] in text
    assert SUPERSEDED_V2_SHA256[:12] in text
    assert SUPERSEDED_V2_1_SHA256[:12] in text


def test_the_amendment_declares_the_design_unchanged():
    """The author approved the run on condition that the experiment itself is
    unchanged: an amendment may move words and pin conventions, never the DGP, F,
    seeds, masks, target or delta. Holds for v2.1 and for v2.2."""
    amendment = _config()["amendment"]
    for token in ("data-generating process", "cell set F", "seeds", "masks", "target", "delta"):
        assert token in amendment, token
    assert "UNCHANGED" in amendment


def test_margin_is_the_phase_one_margin_and_declared_frozen():
    """delta must not be re-tuned to produce a favourable Phase-2A result."""
    from soict_siteconfound.run_extended_experiments import MARGIN

    cfg = _config()
    assert cfg["decision_margin_delta"] == MARGIN == 0.01
    assert cfg["delta_is_frozen"] is True


def test_abstention_cost_is_named_as_random_choice_not_deferral_cost():
    """Phase-1 constraint plus author review: c = 0.5 is the expected regret of a
    coin flip between two models, not the operational cost of deferring."""
    cfg = _config()
    metrics = cfg["metrics"]
    assert metrics["abstention_cost_grid"] == [0.0, 0.5, 1.0]
    assert metrics["abstention_cost_headline"] == 0.5
    note = metrics["abstention_cost_note"]
    assert "expected regret of choosing at random" in note
    assert "NOT a model of the operational cost" in note


def test_identity_is_verified_by_decision_equality_not_by_a_bootstrap_interval():
    """Author review 2: for fixed omega the two rules coincide algebraically, so
    the check is exact decision equality; a CI neither proves nor refutes it."""
    h1 = _config()["hypotheses"]["H1_fixed_omega_is_a_verification_not_a_finding"]
    assert "decision equality" in h1["test"]
    assert "bootstrap" in h1["not_tested_by"]
    assert "NOT reported as a scientific result" in h1["if_it_fails"]


def test_heterogeneous_omega_is_the_actual_experiment():
    cfg = _config()
    h2 = cfg["hypotheses"]["H2_heterogeneous_omega_is_the_experiment"]
    assert "frontier" in h2["test"] or "fixed-threshold family" in h2["test"]
    assert "DIFFERENCE in metrics" in h2["uncertainty"]
    assert "heterogeneous_omega" in cfg["masking"]
    assert cfg["masking"]["heterogeneous_omega"]["comparison_weights"]


def test_threshold_family_includes_exact_t_omega_and_both_endpoints():
    """Author review 2: t_omega does not land on a 0.01 grid, and a family
    reported without always-abstain hides the trade-off."""
    curve = next(r for r in _config()["rules"] if r["id"] == "standardized_curve")
    assert "exact t_omega" in curve["t_grid"]
    assert "t = 0" in curve["t_grid"]
    assert "infinity" in curve["always_abstain_point"]


def test_hindsight_tuned_threshold_is_not_called_an_upper_bound():
    tuned = next(r for r in _config()["rules"] if r["id"] == "standardized_best_in_family")
    assert "expected regret at c = 0.5" in tuned["objective_primary"]
    assert "only WITHIN the fixed-threshold family" in tuned["scope_note"]
    assert "not an upper bound over all policies" in tuned["scope_note"]


def test_margin_violation_covers_sign_errors_and_insufficient_margin():
    """Author review 3: the primary error metric must include both failure modes,
    with the sub-rates named separately."""
    m = _config()["metrics"]
    primary = m["margin_violation_rate_given_decided"]
    assert "Delta_true <= delta" in primary and "Delta_true >= -delta" in primary
    assert "sign_error_rate_given_decided" in m
    assert "right_sign_insufficient_margin_rate_given_decided" in m
    assert "unconditional_variants" in m


def test_no_decision_means_na_not_zero_including_in_the_bootstrap():
    m = _config()["metrics"]
    assert "NA, not 0" in m["na_rule"]
    assert "never silently dropped" in m["na_rule"]
    assert "contributing replicates is reported" in m["bootstrap_na_rule"]


def test_pairs_are_named_by_mechanism_and_gaps_are_reported_not_assumed():
    """Author review 4: a refit or a C change does not guarantee a regime."""
    cfg = _config()
    pairs = {p["id"]: p for p in cfg["predictor_pairs"]}
    assert "refit_pair" in pairs and "regularization_pair" in pairs
    assert "near_tie" not in pairs and "strong_vs_weak" not in pairs
    for pid in ("refit_pair", "regularization_pair"):
        assert "NOT assumed" in pairs[pid]["true_gap"]
    assert cfg["predictor_pair_rules"]["report_true_gap_distribution"] is True
    assert "No resampling scheme or hyperparameter is adjusted" in \
        cfg["predictor_pair_rules"]["no_tuning_to_regime"]
    # The strong-signal case must come from the DGP, fixed in advance.
    constructed = pairs["constructed_gap_pair"]
    assert constructed["F"], "the inverted cell set must be declared in advance"
    assert "known EXACTLY" in constructed["true_gap"]


def test_constructed_gap_is_known_exactly_but_not_guaranteed_to_clear_delta():
    """Author review 2.1-A: Q(F) = 0.25, so Delta > delta needs mean accuracy on F
    above 0.52, not above 0.5. The pilot minimum is feasibility, not a guarantee."""
    pair = next(p for p in _config()["predictor_pairs"] if p["id"] == "constructed_gap_pair")
    assert pair["F_mass_under_primary_target"] == 0.25
    assert "0.52" in pair["true_gap"]
    assert "NOT merely 0.5" in pair["true_gap"]
    assert "guaranteed" not in pair["true_gap"]
    assert "NOT assumed that every confirmatory seed clears delta" in pair["true_gap_is_not_guaranteed"]
    assert "not adjusted to enlarge the gap" in pair["frozen"]
    assert "guaranteed" not in pair["role"]


def test_constructed_partner_is_implementable_without_reading_true_labels():
    """F holds both labels at sites 0 and 1, so B conditions on the site only."""
    pair = next(p for p in _config()["predictor_pairs"] if p["id"] == "constructed_gap_pair")
    assert set(pair["F"]) == {"site-0_0", "site-0_1", "site-1_0", "site-1_1"}
    impl = pair["implementability"]
    assert "function of (x, site) alone" in impl
    assert "No access to the true label is needed at prediction time" in impl


def test_execution_details_are_closed():
    """Author review 5: seeds, streams, solver, resampling, mask composition,
    tie handling, and the moment the target is fixed."""
    cfg = _config()
    streams = cfg["replication"]["rng_streams"]["stream_index"]
    assert set(streams) == {"training", "training_resample", "evaluation", "masks", "bootstrap"}
    assert len(set(streams.values())) == len(streams), "streams must be disjoint"
    impl = cfg["implementation"]
    assert impl["classifier"]["solver"] == "lbfgs"
    assert impl["preprocessing"].startswith("none")
    assert "bootstrap of training rows" in impl["training_resample"]
    assert cfg["masking"]["target_is_fixed_before_masking"] is True
    for family in ("stress_extreme", "stress_adverse_sign"):
        assert "cell id" in cfg["masking"][family]["tie_handling"]
    assert cfg["masking"]["structural"]["blocks"]


def test_pooled_weights_do_not_assume_a_balanced_evaluation_sample():
    """Author review 5: L2 draws equal n per cell, so a raw mean is not 'pooled'."""
    cfg = _config()
    l2 = cfg["layers"]["L2_finite_evaluation"]
    assert "equal n per cell" in l2["sampling_design"]
    assert "importance weights" in l2["pooled_weights"]
    assert "must not be reported as 'pooled'" in l2["pooled_weights"]
    assert "P_obs" in cfg["layers"]["L1_analytic_oracle"]["pooled_weights"]
    assert "P_obs(s,y)" in cfg["dgp"]["observational_cell_law"]


def test_l1_containment_and_l2_coverage_are_distinguished():
    """Author review 7: a blanket ban on the word coverage would also ban
    reporting Layer-1 containment, which is a fact about the bound."""
    layers = _config()["layers"]
    assert "DETERMINISTIC containment" in layers["L1_analytic_oracle"]["containment_claim"]
    l2 = layers["L2_finite_evaluation"]["coverage_claim"]
    assert "No PROBABILISTIC coverage guarantee" in l2
    assert "descriptive diagnostic" in l2


def test_marginal_subtraction_equivalence_is_stated_generically():
    """Author review 7: it equals the paired envelope whenever target and support
    agree, not only under degenerate pairing."""
    rule = next(r for r in _config()["rules"] if r["id"] == "marginal_subtraction")
    assert "SAME target and the SAME support" in rule["role"]
    assert "Pairing changes the VARIANCE" in rule["role"]


def test_secondary_target_is_an_identity_check_not_a_condition():
    """Author review 1: the two targets coincide by construction."""
    targets = _config()["targets"]
    assert targets["primary"]["id"] == "uniform_cells"
    assert "never recomputed" in targets["primary"]["definition"]
    assert "IDENTITY CHECK ONLY" in targets["secondary"]["status"]


def test_profiling_seeds_are_disjoint_and_their_real_scope_is_declared():
    """Author review 2.1-D: the pilot was not technical-only -- it looked at the
    constructed gap. The scope is stated as it was, and it still may not select
    any rule, threshold or condition."""
    rep = _config()["replication"]
    prof = rep["profiling_seeds"]
    assert prof["range"] == "9000..9019"
    assert "9000" not in rep["analysis_seeds"]["L1"]
    assert "scientific feasibility" in prof["use"]
    assert "technical-ONLY was inaccurate" in prof["use"]
    assert "no rule is evaluated on these seeds" in prof["forbidden_use"]
    assert prof["excluded_from_confirmatory"] is True


def test_pilot_history_records_what_was_seen_including_the_analysis_seed_peek():
    """Author review 2.1-D: record the feasibility results that were looked at,
    and whether the design moved afterwards -- as it happened, not as it flatters."""
    hist = _config()["pilot_history"]
    events = hist["events"]
    peek = next(e for e in events if "ANALYSIS seeds 0..19" in e["what"])
    assert peek["seen"]["rho=0.8"]["min"] == 0.0251
    assert "broke the exploratory/confirmatory separation" in peek["assessment"]
    assert peek["consequence"].startswith("none")
    profiled = next(e for e in events if "PROFILING seeds 9000..9019" in e["what"])
    assert profiled["consequence"].startswith("none")
    assert "No decision rule has been evaluated" in hist["still_unseen_at_freeze_time"]
    assert "no longer unseen" in hist["residual_limitation"]
    assert "adjusted on the basis of confirmatory results" in hist["forward_rule"]


def test_compute_budget_is_bounded_and_overrun_returns_to_the_authors():
    compute = _config()["compute"]
    assert compute["step_2_confirmatory"]["max_workers"] == 4
    assert compute["step_2_confirmatory"]["budget_cpu_hours"] == 8
    assert "GPU" in compute["step_2_confirmatory"]["forbidden"]
    assert "STOP and return to the authors" in compute["overrun_rule"]
    assert "Resuming" in compute["run_once_means"]


def test_profiling_has_its_own_cap_and_the_totals_add_up():
    """Author review 2.1-2: 1 CPU-hour profiling + 8 confirmatory = 9 planned."""
    compute = _config()["compute"]
    assert compute["step_1_profiling"]["budget_cpu_hours"] == 1
    assert compute["total_planned_cpu_hours"] == (
        compute["step_1_profiling"]["budget_cpu_hours"]
        + compute["step_2_confirmatory"]["budget_cpu_hours"]
    ) == 9
    assert "NOT MEASURED" in compute["accounting_rule"]
    assert "never converted into an estimate" in compute["accounting_rule"]
    assert "feasibility" in compute["step_1_profiling"]["decision_scope"]
    assert "NOT the selection or amendment" in compute["step_1_profiling"]["decision_scope"]


def test_masks_are_not_counted_as_independent_cohorts():
    rep = _config()["replication"]
    assert rep["masks_are_design_variation"] is True
    assert rep["independent_unit"].startswith("seed")
    assert "cluster bootstrap" in rep["uncertainty"]["method"]


def test_protocol_is_marked_not_run():
    cfg = _config()
    assert "NOT RUN" in cfg["status"]
    assert "not run" in PROTOCOL.read_text().lower()
    # The freeze describes the design; execution is logged elsewhere so that the
    # hash stays stable across the run.
    assert "run_history.json" in cfg["status_note"]


def test_interpretation_rules_cover_every_outcome_including_no_advantage():
    interp = _config()["interpretation_declared_in_advance"]
    for key in ("H1_outcome", "H2_dominated", "H2_coincides",
                "H2_non_dominated_and_distinct", "H2_strict_improvement",
                "if_no_condition_separates", "identical_pair_check",
                "constructed_gap_reporting", "avoidable_conservatism_rule",
                "null_result_publication_rule", "stopping_rule"):
        assert key in interp, key
    assert "no error-rate advantage" in interp["if_no_condition_separates"]


def test_unresolved_on_a_large_true_gap_is_a_cost_not_proof_of_over_conservatism():
    """Author review 2.1-B: if the observed support is compatible with both
    orderings, abstaining is correct even when the oracle knows the answer."""
    interp = _config()["interpretation_declared_in_advance"]
    reporting = interp["constructed_gap_reporting"]
    assert "unresolved rate among the comparisons whose oracle gap exceeds delta" in reporting
    assert "NOT by itself evidence that a rule is over-conservative" in reporting
    assert "abstaining is the correct behaviour" in reporting
    avoidable = interp["avoidable_conservatism_rule"]
    assert "SAME observed information" in avoidable and "SAME assumptions" in avoidable
    assert "the bound is exhibited" in avoidable


def test_non_dominated_is_not_rewritten_as_unreachable_by_the_baseline():
    """Author review 2.1-C: a point on the family's frontier is non-dominated too."""
    cls = _config()["metrics"]["operating_point_classification"]
    assert set(cls) >= {"coincides", "non_dominated_and_distinct", "dominated",
                        "strict_improvement", "non_dominated_is_not_unreachable"}
    guard = cls["non_dominated_is_not_unreachable"]
    assert "lying exactly ON the fixed-threshold frontier is also non-dominated" in guard
    assert "NEVER rewritten" in guard
    h2 = _config()["hypotheses"]["H2_heterogeneous_omega_is_the_experiment"]
    assert "it is not asserted here" in h2["statement"]
    assert "operating_point_classification" in h2["test"]


def test_secondary_objective_reports_infeasible_instead_of_relaxing_itself():
    """Author review 2.1-3: primary objective is regret at c = 0.5; the
    resolution-constrained variant is secondary and may come back empty."""
    tuned = next(r for r in _config()["rules"] if r["id"] == "standardized_best_in_family")
    assert "resolution rate >= 0.5" in tuned["objective_secondary"]
    assert "INFEASIBLE/NA" in tuned["secondary_infeasible_rule"]
    assert "never relaxed" in tuned["secondary_infeasible_rule"]
    assert "hindsight" in tuned["hindsight_disclosure"]
    assert "without a calibration step" in tuned["hindsight_disclosure"]


def test_headline_is_the_tradeoff_not_a_single_scalar():
    rule = _config()["metrics"]["primary_reporting_rule"]
    assert "resolution / margin-violation trade-off" in rule
    assert "No conclusion is drawn from the scalar regret alone" in rule


@pytest.mark.parametrize("phrase", [
    "No foundation encoder is added at this step.",
    "No equivalence claim: UNRESOLVED stays a failure to resolve, not evidence of sameness.",
    "No probabilistic coverage statement is attached to any plug-in envelope.",
])
def test_standing_constraints_are_carried_into_the_config(phrase):
    assert phrase in _config()["non_goals"]


def test_oracle_validation_artifact_exists_and_matches_this_config():
    """Author review 5: keep the oracle evidence as an artifact, not a number in prose."""
    assert ORACLE_ARTIFACT.exists(), "run phase2a_oracle_check.py"
    payload = json.loads(ORACLE_ARTIFACT.read_text())
    assert payload["config_sha256"] == FROZEN_CONFIG_SHA256
    mc = payload["monte_carlo_validation"]
    assert mc["verdict"] == "within Monte Carlo noise"
    assert mc["max_abs_z"] < 4.0
    assert payload["degenerate_cases"]["all_ok"] is True
    feasibility = payload["constructed_gap_pair_feasibility"]
    # Feasibility evidence, NOT a guarantee: the artifact must record the realised
    # margins so a reader can see how thin they get, but nothing in the protocol
    # depends on every confirmatory seed clearing delta.
    assert feasibility["delta"] == FROZEN_DELTA
    assert "profiling seeds" in feasibility["seeds"]
    assert set(feasibility["per_rho"]) == {"0.0", "0.4", "0.8"}
    assert isinstance(feasibility["min_gap_over_all_conditions"], float)
    assert "NOT a guarantee for the analysis seeds" in feasibility["status"]


# --------------------------------------------------------------------------- #
# v2.2: the tie convention
# --------------------------------------------------------------------------- #
def test_tie_convention_is_declared_and_conservative():
    """A statistic exactly on its threshold abstains, in both algebraic forms.

    Without this the H1 identity holds on paper and fails in the code, and the
    direction matters: ties must abstain, so the convention cannot buy resolution
    for the adaptive rule.
    """
    conv = _config()["numerical_conventions"]
    assert conv["tie_tolerance"] == 1e-12
    assert "STRICT" in conv["decision_tie_rule"]
    assert "abstain" in conv["tie_direction_is_conservative"]
    lattice_spacing = 1.0 / (16 * 400)          # coarsest achievable at the largest n_per_cell
    assert conv["tie_tolerance"] < lattice_spacing / 1e6


def test_tie_convention_makes_the_two_rule_forms_agree_at_an_exact_tie():
    """The exact case found in profiling: obs_sum one ulp above delta+omega."""
    import numpy as np

    from soict_siteconfound import phase2a_runner as R

    omega, delta = 0.125, FROZEN_DELTA
    obs_sum = np.nextafter(delta + omega, 1.0)
    envelope = np.where(obs_sum - omega > delta + R.TIE_TOL, 1, 0)
    standardized = R.decide(np.array([obs_sum / (1.0 - omega)]), R.t_omega(omega))
    assert int(envelope) == 0 and int(standardized[0]) == 0


def test_pilot_history_records_the_profiling_run_that_found_it():
    events = _config()["pilot_history"]["events"]
    profiling = [e for e in events if "smoke" in e["when"]]
    assert len(profiling) == 1, "the run that changed the protocol must be on the record"
    assert profiling[0]["seen"]["h1_mismatches"] == 30
    assert "not changed" in profiling[0]["consequence"]


# --------------------------------------------------------------------------- #
# execution log
# --------------------------------------------------------------------------- #
RUN_HISTORY = ROOT / "results" / "phase2a" / "run_history.json"


def test_run_history_logs_every_run_against_the_hash_it_ran_under():
    """Runs are logged here, not by editing the protocol. A run made under a
    superseded design must stay visible as such rather than be absorbed into the
    current one."""
    history = json.loads(RUN_HISTORY.read_text())
    assert history["config_sha256_current"] == FROZEN_CONFIG_SHA256
    known = {FROZEN_CONFIG_SHA256, SUPERSEDED_V1_SHA256, SUPERSEDED_V2_SHA256,
             SUPERSEDED_V2_1_SHA256}
    for run in history["runs"]:
        assert run["config_sha256"] in known, run["id"]
        assert run["kind"].startswith(("profiling", "confirmatory")), run["id"]


def test_unmeasured_work_is_named_not_estimated():
    """The author's accounting rule: no estimate may be presented as a measurement."""
    history = json.loads(RUN_HISTORY.read_text())
    unmeasured = {run["id"] for run in history["runs"]
                  if run["cpu_seconds"] == "NOT MEASURED"
                  and run["kind"].startswith("profiling")}
    assert unmeasured == set(history["profiling_unmeasured"])
    measured = sum(run["cpu_seconds"] for run in history["runs"]
                   if run["kind"].startswith("profiling") and run["cpu_seconds"] != "NOT MEASURED")
    assert abs(measured - history["profiling_cpu_seconds_measured"]) < 0.5
    assert history["profiling_cpu_hours_measured"] <= history["budget"]["profiling_cap_cpu_hours"]
    confirmatory = [run for run in history["runs"] if run["kind"] == "confirmatory"]
    if confirmatory:
        spent = sum(run["cpu_seconds"] for run in confirmatory)
        assert spent / 3600 <= history["budget"]["confirmatory_cap_cpu_hours"]


# --------------------------------------------------------------------------- #
# H2 uncertainty completion (second author review, 2026-09-13)
# --------------------------------------------------------------------------- #
H2_UNCERTAINTY = ROOT / "results" / "phase2a" / "h2_uncertainty.json"


def test_h2_uncertainty_artifact_matches_this_config_and_covers_every_block():
    """Section 1 declares uncertainty on the DIFFERENCE in metrics, by seed-level
    cluster bootstrap; the point-estimate classification alone does not satisfy
    that sentence. This artifact must exist, match the frozen hash, and cover
    every heterogeneous-omega block."""
    payload = json.loads(H2_UNCERTAINTY.read_text())
    assert payload["config_sha256"] == FROZEN_CONFIG_SHA256
    assert len(payload["conditions"]) == 36


def test_h2_uncertainty_reports_na_not_zero_when_a_side_has_no_seed():
    """Regression guard: a block where the adaptive rule decided nothing in every
    seed must report the difference as NA (contributing_a == 0), not silently as
    a numeric mean of zero or of the reference rule's own value alone."""
    payload = json.loads(H2_UNCERTAINTY.read_text())
    for key, block in payload["conditions"].items():
        diff = block["violation_diff_adaptive_minus_reference"]
        if diff["contributing_a"] == 0 or diff["contributing_b"] == 0:
            assert diff["status"] in ("NA_no_seed_declared", "NA_too_few_contributing_replicates"), key
            assert math.isnan(diff["mean"]), key


def test_paired_diff_ci_uses_nanmean_of_means_not_nanmean_of_the_difference():
    """Regression guard for the estimand bug (FIX_TRACKER.md P30d): bootstrapping
    nanmean(a - b) silently drops any seed where either side is NaN before
    averaging, which is not the quantity being reported -- the two operating-point
    means being differenced are each already an average over that rule's OWN
    contributing seeds. a=[0, NaN], b=[1, 0] must give nanmean(a)-nanmean(b) =
    0 - 0.5 = -0.5, not nanmean(a-b) = 0-1 = -1.0."""
    from soict_siteconfound.phase2a_h2_uncertainty import macro_diff_ci
    a = np.array([0.0, np.nan])
    b = np.array([1.0, 0.0])
    result = macro_diff_ci(a, b, np.random.default_rng(0))
    assert abs(result["mean"] - (-0.5)) < 1e-12, result
    assert result["contributing_a"] == 1 and result["contributing_b"] == 2, result
