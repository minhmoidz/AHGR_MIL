"""Shared inference engine for the seen/unseen gap (W4, revision v3, post-review round 2).

Fixes, relative to the pre-revision `analyze_oof_clustered.py` / Table 4 pipeline, and relative to
this module's own round-1 version:

- R06 (estimand/weighting mismatch): ONE estimand (fold x label standardized gap), used
  consistently for the point estimate, the CI, and the p-value basis.
- R07 (cluster dependence across folds): `domain_cluster_bootstrap` resamples whole domains (all
  of a domain's records, across every fold it appears in, moving together).
- Round-2 fix (reviewer-found defect in the round-1 bootstrap): the round-1 implementation
  silently averaged over WHICHEVER (fold,label) strata happened to be present in each resample,
  so the number of strata contributing to the mean varied draw-to-draw (measured: 491/10000
  draws at seed 20260905 were missing at least one of the 10 declared strata) while the reported
  `n_missing_strata` counter only ever flagged the (much rarer) case of ALL strata missing at
  once -- so the artifact reported 0 even though a real, silent denominator change was happening
  in ~4.9% of draws. Fixed: `domain_cluster_bootstrap` now (a) reports full presence diagnostics
  for every declared stratum, (b) uses ONLY full-stratum draws (all `len(strata_all)` strata
  present) for the reported CI/p-value, since that is the only way every draw estimates the SAME
  declared 10-stratum-average quantity as the point estimate, and (c) states the excluded-draw
  fraction explicitly rather than folding it into a silently-redefined estimand.
- Round-2 addition: `null_simulation_calibration` runs this exact pipeline on many synthetic
  datasets simulated under a KNOWN true null (zero seen/unseen effect) but WITH realistic
  domain-level dependence (a domain random effect shared by every record at that domain, reusing
  the REAL fold/domain/label/group structure of an actual OOF prediction file) to check whether
  the bootstrap's nominal-5% two-sided test actually has close to a 5% false-positive rate under
  that dependence structure. The bootstrap p-value is not called a validated/pivotal test in any
  docstring or report until this calibration check has actually been run and its result cited.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"patient_id", "fold", "label", "domain", "group", "outcome"}


def _check_columns(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"predictions frame missing required columns: {sorted(missing)}")


def fold_label_standardized_gap(df: pd.DataFrame) -> float:
    """The corrected primary estimand (plan Sect W4.1): mean over (fold,label) strata of the
    within-stratum (group=True minus group=False) outcome mean, each stratum weighted equally
    (patient-weighted WITHIN a stratum, stratum-equal-weighted ACROSS strata). A stratum missing
    either group contributes no term (dropped, not treated as a zero gap) and this is reported.
    """
    _check_columns(df)
    strata = df.groupby(["fold", "label"])
    gaps = []
    for _, group in strata:
        pos = group.loc[group.group, "outcome"]
        neg = group.loc[~group.group, "outcome"]
        if len(pos) == 0 or len(neg) == 0:
            continue
        gaps.append(pos.mean() - neg.mean())
    if not gaps:
        raise ValueError("no (fold,label) stratum has both group levels represented")
    return float(np.mean(gaps))


def pooled_gap(df: pd.DataFrame) -> float:
    """The naive, NON-standardized pooled gap (group=True minus group=False over all rows,
    patient-weighted with no stratification). Reported alongside the standardized estimate for
    transparency about how much stratification changes the number -- not used as the primary
    estimand (R06)."""
    _check_columns(df)
    pos = df.loc[df.group, "outcome"]
    neg = df.loc[~df.group, "outcome"]
    return float(pos.mean() - neg.mean())


@dataclass
class GapEstimate:
    standardized_estimate: float
    pooled_estimate: float
    ci95: tuple[float, float]
    n_bootstrap_full_strata: int
    n_bootstrap_total: int
    n_domains: int
    n_declared_strata: int
    n_draws_missing_at_least_one_stratum: int
    strata_present_histogram: dict
    method: str
    bootstrap_p_two_sided: float | None = None
    p_value_validated_by_null_calibration: bool = False
    details: dict = field(default_factory=dict)


def _build_domain_stratum_matrices(df: pd.DataFrame):
    """Precompute, per domain and per declared (fold,label) stratum, the sum/count of outcomes
    in the True and False groups. Enables a fully vectorized bootstrap (matrix multiply instead
    of a per-replicate pandas groupby), which is what makes the null-calibration check in
    `null_simulation_calibration` computationally feasible at all (thousands of null datasets x
    thousands of bootstrap replicates each)."""
    domains = np.array(sorted(df.domain.unique()))
    strata = sorted(df.groupby(["fold", "label"]).size().index)
    d_index = {d: i for i, d in enumerate(domains)}
    s_index = {s: i for i, s in enumerate(strata)}
    n_d, n_s = len(domains), len(strata)
    sum_pos = np.zeros((n_d, n_s))
    n_pos = np.zeros((n_d, n_s))
    sum_neg = np.zeros((n_d, n_s))
    n_neg = np.zeros((n_d, n_s))
    for (domain, fold, label, group), sub in df.groupby(["domain", "fold", "label", "group"]):
        i, j = d_index[domain], s_index[(fold, label)]
        if group:
            sum_pos[i, j] += sub.outcome.sum()
            n_pos[i, j] += len(sub)
        else:
            sum_neg[i, j] += sub.outcome.sum()
            n_neg[i, j] += len(sub)
    return domains, strata, sum_pos, n_pos, sum_neg, n_neg


def domain_cluster_bootstrap(
    df: pd.DataFrame,
    *,
    n_reps: int = 10000,
    seed: int = 20260905,
) -> GapEstimate:
    """Cluster bootstrap at the DOMAIN level: each resample draws domains with replacement (not
    patients, not fold x label x site units), and every record belonging to a resampled domain
    -- across every fold and label it appears in -- moves together (R07).

    Round-2 fix: the CI/p-value are computed ONLY from draws where every one of the declared
    (fold,label) strata has both groups represented -- i.e. draws that estimate the SAME
    10-stratum-average quantity as the point estimate. Draws missing at least one stratum are
    excluded from the reported distribution and counted explicitly
    (`n_draws_missing_at_least_one_stratum`), never silently averaged over a shrunken stratum set.
    """
    _check_columns(df)
    domains, strata, sum_pos, n_pos, sum_neg, n_neg = _build_domain_stratum_matrices(df)
    n_domains, n_strata = len(domains), len(strata)
    rng = np.random.default_rng(seed)

    # counts[b, d] = number of times domain d was drawn in bootstrap replicate b. Distributionally
    # identical to `rng.choice(domains, size=n_domains, replace=True)` run n_reps times, but
    # vectorized: a size-n_domains draw with replacement, uniform over domains, has counts that
    # are exactly Multinomial(n_domains, 1/n_domains each).
    counts = rng.multinomial(n_domains, np.full(n_domains, 1.0 / n_domains), size=n_reps)

    resampled_sum_pos = counts @ sum_pos   # (n_reps, n_strata)
    resampled_n_pos = counts @ n_pos
    resampled_sum_neg = counts @ sum_neg
    resampled_n_neg = counts @ n_neg

    valid = (resampled_n_pos > 0) & (resampled_n_neg > 0)   # (n_reps, n_strata)
    with np.errstate(invalid="ignore", divide="ignore"):
        stratum_gap = np.where(
            valid,
            resampled_sum_pos / np.where(resampled_n_pos > 0, resampled_n_pos, 1)
            - resampled_sum_neg / np.where(resampled_n_neg > 0, resampled_n_neg, 1),
            np.nan,
        )
    n_valid_strata_per_draw = valid.sum(axis=1)
    full_mask = n_valid_strata_per_draw == n_strata
    n_missing_at_least_one = int((~full_mask).sum())

    histogram = {
        int(k): int(v)
        for k, v in zip(*np.unique(n_valid_strata_per_draw, return_counts=True))
    }

    full_estimates = np.nanmean(stratum_gap[full_mask], axis=1)
    if full_estimates.size == 0:
        raise ValueError(
            "every bootstrap replicate was missing at least one declared (fold,label) stratum; "
            "cannot form a CI for the full-stratum estimand -- consider coarser strata"
        )
    ci = tuple(float(v) for v in np.percentile(full_estimates, [2.5, 97.5]))
    p_below = float((full_estimates <= 0).mean())
    p_above = float((full_estimates >= 0).mean())
    bootstrap_p = float(min(1.0, 2 * min(p_below, p_above)))

    return GapEstimate(
        standardized_estimate=fold_label_standardized_gap(df),
        pooled_estimate=pooled_gap(df),
        ci95=ci,
        n_bootstrap_full_strata=int(full_mask.sum()),
        n_bootstrap_total=n_reps,
        n_domains=n_domains,
        n_declared_strata=n_strata,
        n_draws_missing_at_least_one_stratum=n_missing_at_least_one,
        strata_present_histogram=histogram,
        method="domain_cluster_bootstrap_fold_label_standardized_full_strata_only",
        bootstrap_p_two_sided=bootstrap_p,
        p_value_validated_by_null_calibration=False,
        details={
            "excluded_draw_fraction": n_missing_at_least_one / n_reps,
            "note": (
                "p-value is a percentile-bootstrap tail fraction over full-stratum draws only. "
                "It is NOT described as a validated/pivotal test until null_simulation_calibration "
                "has been run on data with this dependence structure and its result cited "
                "alongside this number."
            ),
        },
    )


def build_evaluator_frame(
    predictions: pd.DataFrame,
    *,
    domain_col: str = "tss",
    outcome_col: str = "correct",
    group_col: str = "seen_tss",
) -> pd.DataFrame:
    """Adapt a project OOF prediction table (patient_id, fold, label, <domain_col>, <group_col>,
    <outcome_col>, ...) to this module's required schema. Used identically for MIL-A, MIL-B and
    the mean-logistic baseline so all three go through the same evaluator (no per-model
    special-casing)."""
    out = predictions[["patient_id", "fold", "label", domain_col, group_col, outcome_col]].copy()
    out.columns = ["patient_id", "fold", "label", "domain", "group", "outcome"]
    out["domain"] = out.domain.astype(str)
    out["group"] = out.group.astype(bool)
    out["outcome"] = out.outcome.astype(float)
    return out


def simulate_null_dataset(
    structure: pd.DataFrame,
    *,
    domain_tau: float,
    baseline_logit: float,
    label_effect: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Simulate a synthetic outcome column under the GENERATOR's own marginal associational null
    for `group` (seen/unseen status): `group` is given a zero coefficient in this specific
    logistic data-generating model, logit(p) = baseline_logit + label_effect*label + u_domain,
    with realistic domain-level dependence (each domain gets one shared random effect u_d ~
    N(0, domain_tau^2)), reusing the REAL fold/domain/label/group structure of an actual
    prediction file (`structure`, already in build_evaluator_frame schema) so that domains repeat
    across folds exactly as in the real registry (R07's dependence structure).

    This is a statement about THIS parametric generator, not a general causal claim: "group has
    coefficient zero in this specified DGP" is sufficient to make the SIMULATED standardized gap's
    population value exactly 0 under THIS model, by construction of the model -- it is not a
    demonstration that "zero causal effect" in any general sense implies "zero observed gap", and
    no potential-outcomes/exchangeability assumption is invoked or needed here. The purpose of this
    generator is narrow and mechanical: to check whether `domain_cluster_bootstrap`'s interval and
    tail-fraction behave as advertised when the TRUE value of the estimand (in this synthetic
    model) is known to be exactly 0 and the data have realistic domain dependence -- not to make
    any claim about the real seen/unseen effect's causal status.
    """
    domains = structure.domain.unique()
    u = dict(zip(domains, rng.normal(scale=domain_tau, size=len(domains))))
    logit = baseline_logit + label_effect * structure.label.to_numpy() + (
        structure.domain.map(u).to_numpy()
    )
    p = 1.0 / (1.0 + np.exp(-logit))
    outcome = (rng.uniform(size=len(structure)) < p).astype(float)
    out = structure.copy()
    out["outcome"] = outcome
    return out


@dataclass
class NullCalibrationResult:
    n_null_datasets: int
    nominal_alpha: float
    empirical_type1_rate: float
    empirical_type1_se: float
    mean_ci_width: float
    ci_contains_zero_rate: float
    domain_tau: float
    baseline_logit: float
    label_effect: float
    seed: int
    per_dataset_p: list = field(default_factory=list)


def null_simulation_calibration(
    structure: pd.DataFrame,
    *,
    n_null_datasets: int,
    domain_tau: float,
    baseline_logit: float,
    label_effect: float,
    n_bootstrap_reps: int,
    seed: int,
    alpha: float = 0.05,
) -> NullCalibrationResult:
    """Run `domain_cluster_bootstrap` on `n_null_datasets` synthetic datasets simulated under the
    generator's own marginal associational null (see `simulate_null_dataset` -- NOT a general
    causal null), and report two related but distinct diagnostics against the KNOWN true
    parameter value (exactly 0 in this synthetic model):

      - `empirical_type1_rate`: how often the two-sided bootstrap tail-fraction falls below the
        nominal `alpha` when the true value is 0 (a false-positive-rate check for the tail
        fraction AS a test statistic).
      - `ci_contains_zero_rate`: how often the reported 95% percentile interval actually contains
        the true value 0 (a direct EMPIRICAL COVERAGE check of the interval itself, distinct from
        the tail-fraction/Type-I question -- an interval can have a mildly inflated Type-I rate
        and simultaneously an empirical coverage rate below its nominal 95%, and both should be
        reported, not only one).

    Neither number is a general validity proof for any real-data claim; both are specific to this
    synthetic generator's dependence structure and parameterization. If either diagnostic departs
    materially from its nominal target, the calling code should describe the resulting intervals
    as exploratory/approximate rather than as calibrated confidence intervals, and should not use
    them to support a significance or ranking conclusion.
    """
    rng = np.random.default_rng(seed)
    rejections = 0
    ci_widths = []
    ci_contains_zero = 0
    per_dataset_p = []
    for i in range(n_null_datasets):
        null_df = simulate_null_dataset(
            structure, domain_tau=domain_tau, baseline_logit=baseline_logit,
            label_effect=label_effect, rng=rng,
        )
        result = domain_cluster_bootstrap(null_df, n_reps=n_bootstrap_reps, seed=seed + i + 1)
        per_dataset_p.append(result.bootstrap_p_two_sided)
        if result.bootstrap_p_two_sided is not None and result.bootstrap_p_two_sided < alpha:
            rejections += 1
        ci_widths.append(result.ci95[1] - result.ci95[0])
        if result.ci95[0] <= 0.0 <= result.ci95[1]:
            ci_contains_zero += 1
    rate = rejections / n_null_datasets
    se = float(np.sqrt(rate * (1 - rate) / n_null_datasets))
    return NullCalibrationResult(
        n_null_datasets=n_null_datasets, nominal_alpha=alpha,
        empirical_type1_rate=rate, empirical_type1_se=se,
        mean_ci_width=float(np.mean(ci_widths)),
        ci_contains_zero_rate=ci_contains_zero / n_null_datasets,
        domain_tau=domain_tau, baseline_logit=baseline_logit, label_effect=label_effect,
        seed=seed, per_dataset_p=per_dataset_p,
    )
