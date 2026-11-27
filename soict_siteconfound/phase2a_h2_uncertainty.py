"""Seed-level cluster bootstrap on rule-metric DIFFERENCES for H2, completing the
sentence in PHASE2A_PROTOCOL.md section 1 ("uncertainty is computed on the
difference in metrics between rules, by seed-level cluster bootstrap") that the
confirmatory run's aggregation never implemented -- it bootstrapped each rule's
own metric independently, never the difference against the adaptive rule.

This is a re-analysis, not a new experiment: it replays run_condition() on the
frozen config, the same seeds (L1 0..199, L2 0..99), restricted to the
heterogeneous_omega family (the only family H2 concerns).

What this script does NOT do (second author review, 2026-09-13):
  - It does not re-derive the coincides / non-dominated / dominated / strict-improvement
    label. That label is the one already declared in PHASE2A_PROTOCOL.md section 5/7 and
    computed from point estimates in confirm_report.json; it stays exactly as reported
    there, descriptive of the realized grid.
  - It does not run a joint/simultaneous dominance test across every threshold and
    condition. Every CI below is POINTWISE, for one specific comparison (support_aware
    against t=0, the rule this document's tables use throughout). Not finding a
    statistically supported dominance in a pointwise comparison is not proof of
    non-dominance in the population, and is not reported as one.

Run from the repo root as a module (not as a script), so that `run_phase2a_driver`
resolves the same way it does for the driver itself:

    python -m soict_siteconfound.phase2a_h2_uncertainty
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np

import run_phase2a_driver as D
from soict_siteconfound import phase2a_runner as R

OUT = Path(__file__).resolve().parent / "results" / "phase2a" / "h2_uncertainty.json"
N_BOOTSTRAP = 2000
ALPHA = 0.05
REFERENCE_RULE = "standardized_t=0.000000"   # the fixed rule used throughout PHASE2A_RESULTS.md


def macro_diff_ci(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> dict:
    """Bootstrap CI for nanmean(a) - nanmean(b), the SAME estimand as the two
    operating-point means already reported (each rule's own macro-average over its
    own contributing seeds) -- not nanmean(a - b), which silently drops any seed
    where either rule has no value and estimates a different, unreported quantity.
    """
    n = len(a)
    assert len(b) == n
    contributing_a = int(np.sum(~np.isnan(a)))
    contributing_b = int(np.sum(~np.isnan(b)))
    point_estimate = float(np.nanmean(a) - np.nanmean(b)) if contributing_a and contributing_b else np.nan
    min_required = max(1, int(np.ceil(D.MIN_CONTRIBUTING_FRACTION * n)))
    if contributing_a < min_required or contributing_b < min_required:
        status = "NA_no_seed_declared" if not (contributing_a and contributing_b) \
            else "NA_too_few_contributing_replicates"
        return {"mean": point_estimate, "ci_low": np.nan, "ci_high": np.nan,
                "contributing_a": contributing_a, "contributing_b": contributing_b,
                "status": status}

    idx = rng.integers(0, n, size=(N_BOOTSTRAP, n))
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        # A replicate can draw an all-NaN resample on one side (nanmean warns "Mean
        # of empty slice" and returns NaN, which is then filtered out below); same
        # resampled seed indices for both rules (seed-level clustering preserved),
        # each side's mean over its OWN non-NaN entries, matching how the two
        # operating-point means being differenced were computed.
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        stat = np.nanmean(a[idx], axis=1) - np.nanmean(b[idx], axis=1)
    stat = stat[~np.isnan(stat)]
    return {"mean": point_estimate,
            "ci_low": float(np.quantile(stat, ALPHA / 2)),
            "ci_high": float(np.quantile(stat, 1 - ALPHA / 2)),
            "contributing_a": contributing_a, "contributing_b": contributing_b,
            "n_usable_replicates": int(len(stat)), "status": "ok"}


def main() -> None:
    started = time.process_time()
    cfg = R.load_config()
    store = R.PredictorStore()
    rng = np.random.default_rng(np.random.SeedSequence(
        entropy=R.ENTROPY, spawn_key=(R.STREAM["bootstrap"], 99)))  # index 99: reserved for this re-analysis

    layers = [("L1", None, list(range(200)))]
    layers += [("L2", n, list(range(100)))
               for n in cfg["layers"]["L2_finite_evaluation"]["n_per_cell_grid"]]

    out = {}
    for layer, n_per_cell, seeds in layers:
        for cond in [c for c in D.conditions(cfg, layer) if c["family"] == "heterogeneous_omega"]:
            result = D.run_condition(cond, seeds, cfg, n_per_cell, store)
            rules = result["rules"]
            i_adapt = rules.index("support_aware")
            i_ref = rules.index(REFERENCE_RULE)
            m = result["metrics"]

            res_a = m["resolution_rate"][:, i_adapt]
            res_r = m["resolution_rate"][:, i_ref]
            viol_a = m["violation_rate_given_decided"][:, i_adapt]
            viol_r = m["violation_rate_given_decided"][:, i_ref]

            key = f"{layer}|n={n_per_cell}|rho={cond['rho']}|{cond['pair']}"
            out[key] = {
                "adaptive": {"resolution_mean": float(np.nanmean(res_a)) if np.any(~np.isnan(res_a)) else np.nan,
                            "violation_given_decided_mean": float(np.nanmean(viol_a)) if np.any(~np.isnan(viol_a)) else np.nan},
                "reference_rule": REFERENCE_RULE,
                "reference": {"resolution_mean": float(np.nanmean(res_r)) if np.any(~np.isnan(res_r)) else np.nan,
                             "violation_given_decided_mean": float(np.nanmean(viol_r)) if np.any(~np.isnan(viol_r)) else np.nan},
                # diff := reference - adaptive, so a positive resolution_diff means the
                # fixed rule resolves more; diff := adaptive - reference on violation, so
                # a negative violation_diff means the adaptive rule violates less.
                "resolution_diff_reference_minus_adaptive": macro_diff_ci(res_r, res_a, rng),
                "violation_diff_adaptive_minus_reference": macro_diff_ci(viol_a, viol_r, rng),
                "label_from_confirm_report_json": "unchanged; see confirm_report.json "
                    "h2[...].classification_violation_given_decided -- descriptive on the "
                    "realized grid, computed from point estimates, not re-derived here",
            }

    payload = {
        "purpose": ("Seed-level cluster bootstrap CIs for the specific comparison "
                   "support_aware vs standardized_t=0 (the rule PHASE2A_RESULTS.md tables "
                   "use throughout), completing PHASE2A_PROTOCOL.md section 1's uncertainty "
                   "sentence for that one comparison. POINTWISE: not a simultaneous test over "
                   "all thresholds and conditions, and does not classify dominance -- that "
                   "label stays the one already in confirm_report.json."),
        "estimand": "nanmean(rule_a's own metric) - nanmean(rule_b's own metric), each "
                   "averaged over its own contributing seeds with the SAME resampled seed "
                   "indices used for both rules in every bootstrap replicate; NOT "
                   "nanmean(rule_a - rule_b), which silently drops any seed where either "
                   "rule has no value and answers a different, unreported question. See "
                   "FIX_TRACKER.md P30d.",
        "config_sha256": R.FROZEN_CONFIG_SHA256,
        "n_bootstrap": N_BOOTSTRAP,
        "confidence_level": 1 - ALPHA,
        "conditions": out,
    }
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"wrote {OUT}")
    print(f"cpu_seconds: {time.process_time() - started:.1f}")


if __name__ == "__main__":
    main()
