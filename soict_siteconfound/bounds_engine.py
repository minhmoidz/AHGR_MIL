"""Shared predictor-aware bounds engine (W2, revision v3).

Implements theory.md's Proposition 1 / 1' / 2 and Corollary 3 (predictor-aware endpoints), and a
generic target-Q construction that does not assume every domain is single-label (fixes R10, R19)
and that separates pair-specific / any-pair / all-label support (fixes R09).

This module supersedes the missing-cell handling in `partial_identification.py` and the target
construction in `target_q_sensitivity.py`. Those two files are kept unmodified as the pre-revision
baseline for before/after comparison (`revision_v3/pre_revision_sha256.txt`); this module is the
one used to produce `results/revision_v3/predictor_bounds.csv` and
`results/revision_v3/target_sensitivity.csv`.

TSS / domain codes are always treated as strings, never coerced to numeric (R04 discipline).
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

Cell = tuple[str, int]


class CABVValidationError(ValueError):
    """Raised by validate_* functions and by predictor_aware_accuracy_bounds' input checks.
    A ValueError subclass so existing `except ValueError` call sites keep working; named
    separately so CLI code (W3) can catch validation failures specifically."""


def validate_target(target: Mapping[Cell, float], *, tol: float = 1e-6) -> None:
    """Reject a target Q with negative weights, NaN weights, or a total mass not within `tol`
    of 1. Called at the start of every public bounds-engine entry point that accepts a target
    (W3: 'reject negative/NaN weights, invalid weight sums')."""
    if not target:
        raise CABVValidationError("target Q is empty")
    total = 0.0
    for cell, w in target.items():
        if not isinstance(w, (int, float)) or isinstance(w, bool):
            raise CABVValidationError(f"target weight at {cell!r} is not numeric: {w!r}")
        if w != w:  # NaN
            raise CABVValidationError(f"target weight at {cell!r} is NaN")
        if w < 0:
            raise CABVValidationError(f"target weight at {cell!r} is negative: {w}")
        total += w
    if abs(total - 1.0) > tol:
        raise CABVValidationError(
            f"target Q weights sum to {total}, not 1 (tolerance {tol}); "
            "a target must be a probability distribution over (domain,label) cells"
        )


def validate_cell_accuracy(cell_accuracy: Mapping[Cell, float]) -> None:
    """Reject an observed-cell-accuracy mapping with values outside [0,1] or NaN
    (W3: 'reject accuracy outside [0,1]')."""
    for cell, acc in cell_accuracy.items():
        if not isinstance(acc, (int, float)) or isinstance(acc, bool):
            raise CABVValidationError(f"accuracy at {cell!r} is not numeric: {acc!r}")
        if acc != acc:
            raise CABVValidationError(f"accuracy at {cell!r} is NaN")
        if acc < 0.0 or acc > 1.0:
            raise CABVValidationError(f"accuracy at {cell!r} = {acc} is outside [0,1]")


def validate_interval(lower: float, upper: float, *, label: str = "interval") -> None:
    """Reject a reversed interval (W3: 'reject reversed intervals')."""
    if lower != lower or upper != upper:
        raise CABVValidationError(f"{label} bound is NaN: [{lower}, {upper}]")
    if lower > upper + 1e-9:
        raise CABVValidationError(f"{label} is reversed: lower={lower} > upper={upper}")


class PredictorType(str, enum.Enum):
    """Selected explicitly by the caller -- never inferred silently, per theory.md Prop 1'."""

    SITE_ONLY = "SITE_ONLY"          # f(x) = g(domain) only; not cell-separating (Prop 2)
    CONSTANT = "CONSTANT"            # f(x) = c always; not cell-separating (Prop 1' example)
    GENERIC = "GENERIC"              # no structural assumption; generic worst-case envelope


# --------------------------------------------------------------------------------------
# Target (Q) construction -- generic over arbitrary (possibly multi-label) domain supports.
# --------------------------------------------------------------------------------------

def _domain_label_grid(registry: pd.DataFrame, label_universe: Sequence[int] | None) -> tuple[list[str], list[int]]:
    domains = sorted(registry.domain.astype(str).unique())
    labels = sorted(label_universe) if label_universe is not None else sorted(registry.label.unique())
    return domains, labels


def q_uniform(registry: pd.DataFrame, label_universe: Sequence[int] | None = None) -> dict[Cell, float]:
    """Uniform over ALL declared (domain, label) combinations, whether or not observed."""
    domains, labels = _domain_label_grid(registry, label_universe)
    weight = 1.0 / (len(domains) * len(labels))
    return {(d, y): weight for d in domains for y in labels}


def q_obs(registry: pd.DataFrame) -> dict[Cell, float]:
    """Empirical patient distribution over observed (domain, label) cells. omega_n == 0 by
    construction: this target only ever puts mass where data already exists."""
    patients = registry[["patient_id", "domain", "label"]].drop_duplicates("patient_id")
    counts = patients.groupby(["domain", "label"]).size()
    total = counts.sum()
    return {(str(d), int(y)): n / total for (d, y), n in counts.items()}


def q_siteweighted(registry: pd.DataFrame, label_universe: Sequence[int] | None = None) -> dict[Cell, float]:
    """Patient-marginal domain weights x label-uniform within each domain's declared label
    universe. Generalizes correctly to multi-label domains: does NOT assume 1/n_labels is the
    observed mass (that assumption -- true only when every domain is single-label -- was the R10
    defect in the previous target_q_sensitivity.py)."""
    patients = registry[["patient_id", "domain"]].drop_duplicates("patient_id")
    domain_n = patients.groupby("domain").size()
    total = domain_n.sum()
    _, labels = _domain_label_grid(registry, label_universe)
    out: dict[Cell, float] = {}
    for d, n in domain_n.items():
        w = (n / total) / len(labels)
        for y in labels:
            out[(str(d), int(y))] = w
    return out


def q_restricted(
    registry: pd.DataFrame, label_universe: Sequence[int] | None = None
) -> tuple[dict[Cell, float] | None, dict]:
    """Uniform target renormalized to domains that empirically contain EVERY label in the
    declared label universe (all-label support -- see `support_levels` below). Returns
    (target_or_None, diagnostics). target is None (NOT_DEFINED) if no domain qualifies -- this
    must never be silently treated as a zero-width interval (R19)."""
    domains, labels = _domain_label_grid(registry, label_universe)
    levels = support_levels(registry, label_universe)
    qualifying = sorted(levels["all_label_domains"])
    diagnostics = {
        "n_qualifying_domains": len(qualifying),
        "n_total_domains": len(domains),
        "qualifying_domains": qualifying,
    }
    if not qualifying:
        return None, {**diagnostics, "status": "NOT_DEFINED"}
    patients = registry[registry.domain.astype(str).isin(qualifying)][
        ["patient_id", "domain"]
    ].drop_duplicates("patient_id")
    domain_n = patients.groupby("domain").size()
    total_all = registry.patient_id.nunique()
    retained_mass = float(domain_n.sum() / total_all)
    diagnostics.update({
        "status": "DEFINED",
        "retained_patient_mass_fraction": retained_mass,
        "n_retained_patients": int(domain_n.sum()),
        "n_total_patients": int(total_all),
    })
    weight_per_domain = 1.0 / (len(qualifying) * len(labels))
    target = {(str(d), int(y)): weight_per_domain for d in qualifying for y in labels}
    return target, diagnostics


def q_alpha(registry: pd.DataFrame, alpha: float, label_universe: Sequence[int] | None = None) -> dict[Cell, float]:
    """Q_alpha = (1-alpha) Q_obs + alpha Q_uniform. Identity check: with O_n fixed and containing
    the support of Q_obs, omega_alpha(O_n) = alpha * omega_uniform(O_n)."""
    obs = q_obs(registry)
    unif = q_uniform(registry, label_universe)
    cells = set(obs) | set(unif)
    return {
        c: (1 - alpha) * obs.get(c, 0.0) + alpha * unif.get(c, 0.0)
        for c in cells
    }


# --------------------------------------------------------------------------------------
# Support levels (R09: pair-specific vs any-pair vs all-label; R03: sample vs population framing)
# --------------------------------------------------------------------------------------

def support_levels(registry: pd.DataFrame, label_universe: Sequence[int] | None = None) -> dict:
    domains, labels = _domain_label_grid(registry, label_universe)
    table = pd.crosstab(registry.domain.astype(str), registry.label).reindex(
        index=domains, columns=labels, fill_value=0
    )
    observed = table.gt(0)
    all_label_domains = set(observed.index[observed.all(axis=1)])
    any_pair_domains = set(observed.index[observed.sum(axis=1) >= 2])
    pair_specific: dict[str, set[str]] = {}
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            pair_specific[f"{a}|{b}"] = set(
                observed.index[observed[a] & observed[b]]
            )
    return {
        "domains": domains,
        "labels": labels,
        "observed_table": observed,
        "all_label_domains": all_label_domains,
        "any_pair_domains": any_pair_domains,
        "pair_specific_supported_domains": pair_specific,
        "n_observed_cells": int(observed.to_numpy().sum()),
        "n_possible_cells": int(observed.size),
        "positivity_coverage": float(observed.to_numpy().mean()),
    }


# --------------------------------------------------------------------------------------
# Predictor-aware bounds (theory.md Corollary 3 + Proposition 2)
# --------------------------------------------------------------------------------------

@dataclass
class PredictorAwareBounds:
    predictor_type: PredictorType
    lower: float
    upper: float
    is_exact: bool
    n_observed_target_mass: float
    n_missing_target_mass: float
    n_missing_cells: int
    missing_cell_bound_rule: str
    details: dict = field(default_factory=dict)


def site_only_lookup(train_registry: pd.DataFrame) -> dict[str, int]:
    """Fit g(s) = train-majority label at domain s. Ties broken by pandas' stable
    value_counts ordering (documented, deterministic -- not implicitly random)."""
    return (
        train_registry.groupby("domain").label.agg(lambda x: int(x.value_counts().index[0]))
        .to_dict()
    )


def predictor_aware_accuracy_bounds(
    target: Mapping[Cell, float],
    observed_cell_accuracy: Mapping[Cell, float],
    predictor_type: PredictorType,
    *,
    site_only_lookup_table: Mapping[str, int] | None = None,
    default_label: int | None = None,
    missing_cell_interval: Mapping[Cell, tuple[float, float]] | None = None,
) -> PredictorAwareBounds:
    """Corollary 3 / Proposition 2, unified.

    - PredictorType.SITE_ONLY: exact value for every target cell (Proposition 2), using
      `site_only_lookup_table` (falls back to `default_label` for a domain never seen in
      training -- this must be declared, not silently imputed as 0).
    - PredictorType.CONSTANT: exact value using observed_cell_accuracy's single unique value.
    - PredictorType.GENERIC: plug-in point estimate on observed cells, [0,1] (or a supplied
      `missing_cell_interval` per cell) worst-case envelope on missing cells.

    Validates inputs before computing anything (W3): `target` must be a valid probability
    distribution (validate_target), `observed_cell_accuracy` values must lie in [0,1]
    (validate_cell_accuracy), and a declared predictor type inconsistent with any supplied
    observed accuracies is rejected (CONSTANT below; SITE_ONLY here when accuracies are given).
    """
    validate_target(target)
    if observed_cell_accuracy:
        validate_cell_accuracy(observed_cell_accuracy)
    observed_mass = sum(w for c, w in target.items() if c in observed_cell_accuracy)
    missing_cells = [c for c in target if c not in observed_cell_accuracy]
    missing_mass = sum(target[c] for c in missing_cells)

    if predictor_type is PredictorType.SITE_ONLY:
        if site_only_lookup_table is None:
            raise CABVValidationError("SITE_ONLY requires site_only_lookup_table")
        value = 0.0
        unresolved = []
        for (domain, label), w in target.items():
            if domain in site_only_lookup_table:
                pred = site_only_lookup_table[domain]
            elif default_label is not None:
                pred = default_label
            else:
                unresolved.append(domain)
                continue
            value += w * float(pred == label)
        if unresolved:
            raise CABVValidationError(
                f"SITE_ONLY predictor undefined at domains {sorted(set(unresolved))}: "
                "declare default_label to fall back on unseen domains"
            )
        if observed_cell_accuracy:
            # Consistency check: a genuinely site-only predictor's observed cell accuracy must
            # equal 1[g(domain) == label] wherever both are known -- reject a SITE_ONLY
            # declaration that contradicts supplied predictions (W3: "reject ... inconsistent
            # predictor declarations").
            for (domain, label), acc in observed_cell_accuracy.items():
                pred = site_only_lookup_table.get(domain, default_label)
                if pred is None:
                    continue
                expected = float(pred == label)
                if abs(acc - expected) > 1e-9:
                    raise CABVValidationError(
                        f"SITE_ONLY declared with lookup g({domain})={pred}, but observed cell "
                        f"({domain},{label}) has accuracy {acc}, expected {expected} -- "
                        "predictions are not actually explained by a site-only rule"
                    )
        return PredictorAwareBounds(
            predictor_type=predictor_type, lower=value, upper=value, is_exact=True,
            n_observed_target_mass=observed_mass, n_missing_target_mass=missing_mass,
            n_missing_cells=len(missing_cells),
            missing_cell_bound_rule="EXACT_site_only_lookup_no_positivity_needed",
            details={"n_target_cells": len(target)},
        )

    if predictor_type is PredictorType.CONSTANT:
        # A constant predictor f(x) = constant_label = c has EXACT per-cell accuracy 1[c == y],
        # which varies with y -- it is not one shared number across all cells. The caller must
        # declare c (via default_label, reused here as the constant output); we do not infer it
        # from observed_cell_accuracy alone, because a single scalar "the constant value" would
        # conflate cells with y == c (accuracy 1) and y != c (accuracy 0).
        if default_label is None:
            raise CABVValidationError("CONSTANT requires default_label to specify the constant output c")
        c = default_label
        for (domain, label), acc in observed_cell_accuracy.items():
            expected = float(label == c)
            if abs(acc - expected) > 1e-9:
                raise CABVValidationError(
                    f"CONSTANT predictor (c={c}) asserted but observed cell ({domain},{label}) "
                    f"has accuracy {acc}, expected {expected} -- predictor is not actually "
                    "constant on the data"
                )
        value = sum(w * float(label == c) for (_, label), w in target.items())
        return PredictorAwareBounds(
            predictor_type=predictor_type, lower=value, upper=value,
            is_exact=True, n_observed_target_mass=observed_mass,
            n_missing_target_mass=missing_mass, n_missing_cells=len(missing_cells),
            missing_cell_bound_rule="EXACT_constant_predictor_no_positivity_needed",
            details={"constant_label": c},
        )

    # GENERIC: structure-agnostic worst case (or declared assumption interval).
    point = sum(target[c] * observed_cell_accuracy[c] for c in target if c in observed_cell_accuracy)
    lower = point
    upper = point
    for c in missing_cells:
        if missing_cell_interval is not None and c in missing_cell_interval:
            a, b = missing_cell_interval[c]
            if a != a or b != b:
                raise CABVValidationError(f"missing_cell_interval at {c!r} contains NaN: ({a},{b})")
            if a < 0.0 or b > 1.0:
                raise CABVValidationError(
                    f"missing_cell_interval at {c!r} = ({a},{b}) is outside [0,1]"
                )
            if a > b + 1e-9:
                raise CABVValidationError(f"missing_cell_interval at {c!r} is reversed: ({a},{b})")
        else:
            a, b = 0.0, 1.0
        lower += target[c] * a
        upper += target[c] * b
    rule = "GENERIC_[0,1]_worst_case" if missing_cell_interval is None else "GENERIC_declared_interval"
    validate_interval(lower, upper, label="predictor_aware_accuracy_bounds result")
    return PredictorAwareBounds(
        predictor_type=predictor_type, lower=lower, upper=upper,
        is_exact=(len(missing_cells) == 0),
        n_observed_target_mass=observed_mass, n_missing_target_mass=missing_mass,
        n_missing_cells=len(missing_cells), missing_cell_bound_rule=rule, details={},
    )


def pushforward_target(
    target: Mapping[Cell, float], domain_map: Mapping[str, str]
) -> dict[Cell, float]:
    """Push a (domain,label) target forward through a many-to-one domain-coarsening map
    (e.g. raw TSS -> GDC source name). `domain_map` maps a fine domain to its coarse domain;
    a fine domain absent from `domain_map` is left unchanged (identity).

    This must be applied to the FULL target grid, including cells with zero observed data --
    pushing forward only the *observed* cells (the R04 defect in the original
    `w1_domain_resolution_audit.pushforward_omega_d0_to_d1`) makes coarsening look like it
    trivially resolves everything, because an unobserved fine cell then never contributes any
    mass to check against the coarse registry's support at all.
    """
    out: dict[Cell, float] = {}
    for (d, y), w in target.items():
        coarse = domain_map.get(d, d)
        out[(coarse, y)] = out.get((coarse, y), 0.0) + w
    return out


def unsupported_mass(target: Mapping[Cell, float], observed_cells: set[Cell]) -> float:
    """Total target mass landing on cells absent from `observed_cells`."""
    return sum(w for c, w in target.items() if c not in observed_cells)


@dataclass
class FixedCollectionBounds:
    """Result of the plan's Section 6.3 'preferred' OOF option: a fixed collection {f_k} of
    fold-specific predictors, each evaluated ONLY on its own fold's test support, combined with
    declared, non-outcome-dependent fold weights pi_k. This is a materially different (and
    generally WIDER) object than pooling all folds' predictions into one flat cell-accuracy table
    and computing a single GENERIC bound (the 'pooled descriptive fallback') -- each f_k
    individually sees far fewer (domain,label) cells than the pooled union does, so R05 is not
    resolved by just labeling the pooled number; it requires this fold-disaggregated computation.
    """

    lower: float
    upper: float
    per_fold: list[dict]
    fold_weights: dict[int, float]


def fixed_collection_accuracy_bounds(
    predictions: pd.DataFrame,
    target: Mapping[Cell, float],
    *,
    fold_col: str = "fold",
    domain_col: str = "domain",
    label_col: str = "label",
    correct_col: str = "correct",
    weight_scheme: str = "patient_count",
) -> FixedCollectionBounds:
    """predictions: one row per (patient, fold) with domain/label/correct columns -- e.g. an
    OOF prediction table where each patient appears in exactly one fold (its own held-out test
    fold). Each fold's predictor f_k is treated as a separate fixed, GENERIC predictor: observed
    cells are (domain,label) pairs appearing in THAT fold's rows only; missing cells (including
    ones observed in OTHER folds but not this one) get the generic [0,1] worst-case envelope.
    fold weights: 'patient_count' (pi_k = n_k / N, declared before looking at any fold's
    accuracy) or 'uniform' (pi_k = 1/n_folds). Either is a valid declared weighting; whichever is
    used must be stated, not silently defaulted.
    """
    folds = sorted(predictions[fold_col].unique())
    total_n = len(predictions)
    per_fold = []
    if weight_scheme == "patient_count":
        weights = {k: (predictions[fold_col] == k).sum() / total_n for k in folds}
    elif weight_scheme == "uniform":
        weights = {k: 1.0 / len(folds) for k in folds}
    else:
        raise ValueError(f"unknown weight_scheme {weight_scheme!r}")

    lower_total = 0.0
    upper_total = 0.0
    for k in folds:
        fold_rows = predictions[predictions[fold_col] == k]
        cell_acc = {
            (str(d), int(y)): float(v)
            for (d, y), v in fold_rows.groupby([domain_col, label_col])[correct_col].mean().items()
        }
        bounds = predictor_aware_accuracy_bounds(target, cell_acc, PredictorType.GENERIC)
        pi_k = weights[k]
        lower_total += pi_k * bounds.lower
        upper_total += pi_k * bounds.upper
        per_fold.append({
            "fold": int(k), "weight": pi_k, "n_patients": int(len(fold_rows)),
                "n_domains_observed_this_fold": fold_rows[domain_col].nunique(),
                "n_target_cells": int(len(target)),
                "observed_target_mass": float(bounds.n_observed_target_mass),
                "absent_target_mass": float(bounds.n_missing_target_mass),
            "lower": bounds.lower, "upper": bounds.upper,
            "n_missing_cells": bounds.n_missing_cells,
        })
    return FixedCollectionBounds(
        lower=lower_total, upper=upper_total, per_fold=per_fold, fold_weights=weights,
    )


def cell_accuracy_from_predictions(predictions: pd.DataFrame) -> dict[Cell, float]:
    """predictions must have columns domain, label, correct (patient-level, one row/patient)."""
    grouped = predictions.groupby(["domain", "label"]).correct.mean()
    return {(str(d), int(y)): float(v) for (d, y), v in grouped.items()}
