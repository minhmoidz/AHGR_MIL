#!/usr/bin/env python3
"""Authoritative metric and validation core for Candidate A.

Candidate A is an exploratory, protocol-aware reliability analysis. This module
never trains models or writes into historical result directories. It deliberately
fails closed on malformed predictions, ambiguous probability schemas, split
mismatches, and cross-protocol comparisons.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

EPSILON = 1e-15
PROBABILITY_ATOL = 1e-6
PROBABILITY_RTOL = 1e-5
PREDECLARED_COVERAGES = (0.70, 0.80, 0.90, 0.95)
PRIMARY_SELECTOR = "msp"


class CandidateAError(ValueError):
    """Raised when an artifact violates the frozen Candidate A contract."""


@dataclass(frozen=True)
class PredictionData:
    path: Path
    frame: pd.DataFrame
    slide_ids: np.ndarray
    labels: np.ndarray
    predictions: np.ndarray
    probabilities: np.ndarray
    n_classes: int
    patients: np.ndarray | None = None
    folds: np.ndarray | None = None
    saved_prediction_disagreements: int = 0
    clipped_probability_count: int = 0


@dataclass(frozen=True)
class CoverageSelection:
    requested_coverage: float
    realized_coverage: float
    n_retained: int
    indices: np.ndarray
    cutoff_score: float
    cutoff_tie_count: int
    cuts_tie: bool


@dataclass(frozen=True)
class BootstrapResult:
    observed_delta: float
    ci_low: float
    ci_high: float
    valid_replicates: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_json_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _probability_columns(frame: pd.DataFrame) -> list[str]:
    indexed: list[tuple[int, str]] = []
    for column in frame.columns:
        if not column.startswith("prob_"):
            continue
        suffix = column[5:]
        if suffix.isdigit():
            indexed.append((int(suffix), column))
    indexed.sort()
    return [column for _, column in indexed]


def _require_contiguous_probability_columns(columns: Sequence[str], n_classes: int) -> None:
    expected = [f"prob_{index}" for index in range(n_classes)]
    if list(columns) != expected:
        raise CandidateAError(
            f"probability columns must be contiguous {expected}, found {list(columns)}"
        )


def _check_probability_values(probabilities: np.ndarray, *, atol: float) -> None:
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise CandidateAError(f"probabilities must have shape [N,C>=2], found {probabilities.shape}")
    if not np.isfinite(probabilities).all():
        raise CandidateAError("probabilities contain NaN or infinite values")
    if (probabilities < -atol).any() or (probabilities > 1.0 + atol).any():
        raise CandidateAError("probabilities fall outside [0,1]")
    row_sums = probabilities.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=atol, rtol=0.0):
        maximum_error = float(np.max(np.abs(row_sums - 1.0)))
        raise CandidateAError(f"probability rows do not sum to one; max error={maximum_error:.3g}")


def canonical_probabilities(
    frame: pd.DataFrame,
    n_classes: int,
    *,
    atol: float = PROBABILITY_ATOL,
    rtol: float = PROBABILITY_RTOL,
) -> np.ndarray:
    """Return a validated [N,C] probability matrix without silent normalization."""
    if n_classes < 2:
        raise CandidateAError(f"n_classes must be at least 2, found {n_classes}")

    prob_columns = _probability_columns(frame)
    aliases = [column for column in ("prob", "probability") if column in frame.columns]

    if n_classes > 2:
        _require_contiguous_probability_columns(prob_columns, n_classes)
        probabilities = frame[prob_columns].to_numpy(dtype=float)
        _check_probability_values(probabilities, atol=atol)
        return probabilities

    full_probabilities: np.ndarray | None = None
    if prob_columns and set(prob_columns) == {"prob_0", "prob_1"}:
        _require_contiguous_probability_columns(prob_columns, 2)
        full_probabilities = frame[prob_columns].to_numpy(dtype=float)
        _check_probability_values(full_probabilities, atol=atol)

    scalar_values: list[tuple[str, np.ndarray]] = []
    for alias in aliases:
        scalar_values.append((alias, frame[alias].to_numpy(dtype=float)))
    if "prob_1" in frame.columns:
        scalar_values.append(("prob_1", frame["prob_1"].to_numpy(dtype=float)))

    if not scalar_values and full_probabilities is None:
        raise CandidateAError("binary prediction file lacks prob, probability, or prob_0/prob_1")

    reference_name: str
    reference: np.ndarray
    if scalar_values:
        reference_name, reference = scalar_values[0]
        if not np.isfinite(reference).all() or (reference < -atol).any() or (reference > 1.0 + atol).any():
            raise CandidateAError(f"{reference_name} contains invalid probabilities")
        for alias, values in scalar_values[1:]:
            if not np.allclose(reference, values, atol=atol, rtol=rtol):
                maximum_error = float(np.max(np.abs(reference - values)))
                raise CandidateAError(
                    f"binary probability aliases {reference_name} and {alias} disagree; "
                    f"max error={maximum_error:.3g}"
                )
    else:
        reference_name = "prob_1"
        reference = full_probabilities[:, 1]  # type: ignore[index]

    if full_probabilities is not None and not np.allclose(
        reference, full_probabilities[:, 1], atol=atol, rtol=rtol
    ):
        maximum_error = float(np.max(np.abs(reference - full_probabilities[:, 1])))
        raise CandidateAError(
            f"{reference_name} disagrees with prob_1; max error={maximum_error:.3g}"
        )

    probabilities = np.column_stack((1.0 - reference, reference))
    _check_probability_values(probabilities, atol=atol)
    return probabilities


def canonical_predictions(probabilities: np.ndarray) -> np.ndarray:
    if probabilities.shape[1] == 2:
        return (probabilities[:, 1] >= 0.5).astype(int)
    return probabilities.argmax(axis=1).astype(int)


def load_prediction_file(
    path: Path,
    *,
    n_classes: int,
    expected_split: str | None = "test",
    allow_missing_split_column: bool = False,
    strict_saved_predictions: bool = True,
) -> PredictionData:
    frame = pd.read_csv(path)
    if frame.empty:
        raise CandidateAError(f"prediction file is empty: {path}")

    if expected_split is not None:
        if "split" not in frame.columns:
            if not allow_missing_split_column:
                raise CandidateAError(f"prediction file lacks split column: {path}")
        else:
            normalized = frame["split"].astype(str).str.lower()
            expected = expected_split.lower()
            if not (normalized == expected).any():
                raise CandidateAError(f"prediction file has no split={expected_split} rows: {path}")
            frame = frame.loc[normalized == expected].copy()

    required = {"slide_id", "label"}
    missing = required.difference(frame.columns)
    if missing:
        raise CandidateAError(f"prediction file missing columns {sorted(missing)}: {path}")
    if frame["slide_id"].isna().any():
        raise CandidateAError(f"prediction file contains missing slide_id: {path}")
    if frame["slide_id"].astype(str).duplicated().any():
        duplicates = frame.loc[frame["slide_id"].astype(str).duplicated(), "slide_id"].astype(str)
        raise CandidateAError(f"duplicate slide_id values in {path}: {duplicates.iloc[:3].tolist()}")

    labels = frame["label"].to_numpy(dtype=int)
    if ((labels < 0) | (labels >= n_classes)).any():
        raise CandidateAError(f"labels outside 0..{n_classes - 1}: {path}")

    probabilities = canonical_probabilities(frame, n_classes)
    predictions = canonical_predictions(probabilities)
    saved: np.ndarray | None = None
    if "pred" in frame.columns:
        saved = frame["pred"].to_numpy(dtype=int)
    elif "prediction" in frame.columns:
        saved = frame["prediction"].to_numpy(dtype=int)
    disagreements = int(np.sum(saved != predictions)) if saved is not None else 0
    if strict_saved_predictions and disagreements:
        raise CandidateAError(
            f"saved predictions disagree with canonical decision rule on {disagreements} rows: {path}"
        )

    patients = frame["patient_id"].astype(str).to_numpy() if "patient_id" in frame.columns else None
    folds = frame["fold"].astype(str).to_numpy() if "fold" in frame.columns else None
    clipped = int(np.sum((probabilities <= EPSILON) | (probabilities >= 1.0 - EPSILON)))
    return PredictionData(
        path=path,
        frame=frame.reset_index(drop=True),
        slide_ids=frame["slide_id"].astype(str).to_numpy(),
        labels=labels,
        predictions=predictions,
        probabilities=probabilities,
        n_classes=n_classes,
        patients=patients,
        folds=folds,
        saved_prediction_disagreements=disagreements,
        clipped_probability_count=clipped,
    )


def read_split_file(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"slide_id", "label", "split"}
    missing = required.difference(frame.columns)
    if missing:
        raise CandidateAError(f"split file missing columns {sorted(missing)}: {path}")
    if frame["slide_id"].astype(str).duplicated().any():
        raise CandidateAError(f"split file contains duplicate slide_id values: {path}")
    return frame


def validate_against_split(
    data: PredictionData,
    split_frame: pd.DataFrame,
    *,
    expected_split: str,
) -> dict[str, int]:
    normalized = split_frame["split"].astype(str).str.lower()
    expected = split_frame.loc[normalized == expected_split.lower()].copy()
    if expected.empty:
        raise CandidateAError(f"declared split has no {expected_split} rows")

    expected_ids = expected["slide_id"].astype(str).tolist()
    observed_ids = data.slide_ids.tolist()
    if set(expected_ids) != set(observed_ids):
        missing = sorted(set(expected_ids).difference(observed_ids))
        extra = sorted(set(observed_ids).difference(expected_ids))
        raise CandidateAError(
            f"prediction/split membership mismatch: missing={missing[:3]}, extra={extra[:3]}, "
            f"expected={len(expected_ids)}, observed={len(observed_ids)}"
        )

    expected_labels = expected.set_index(expected["slide_id"].astype(str))["label"].astype(int)
    observed_labels = pd.Series(data.labels, index=data.slide_ids)
    expected_labels = expected_labels.loc[observed_labels.index]
    mismatches = int(np.sum(expected_labels.to_numpy() != observed_labels.to_numpy()))
    if mismatches:
        raise CandidateAError(f"prediction labels disagree with split labels on {mismatches} rows")

    return {"expected_rows": len(expected), "observed_rows": len(data.labels), "label_mismatches": 0}


def validate_patient_separation(split_frame: pd.DataFrame) -> dict[str, int]:
    if "patient_id" not in split_frame.columns:
        return {"patient_column_present": 0, "val_test_patient_overlap": 0}
    patient_ids = split_frame["patient_id"].astype(str)
    normalized = split_frame["split"].astype(str).str.lower()
    val = set(patient_ids.loc[normalized == "val"])
    test = set(patient_ids.loc[normalized == "test"])
    overlap = val.intersection(test)
    if overlap:
        raise CandidateAError(f"validation/test patient overlap detected: {sorted(overlap)[:3]}")
    return {"patient_column_present": 1, "val_test_patient_overlap": 0}


def expected_calibration_error(
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    confidence = probabilities.max(axis=1)
    correct = predictions == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    result = 0.0
    for index in range(n_bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (
            (confidence >= lower) & (confidence <= upper)
            if index == 0
            else (confidence > lower) & (confidence <= upper)
        )
        if mask.any():
            result += float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    return float(result)


def brier_score(labels: np.ndarray, probabilities: np.ndarray) -> float:
    if probabilities.shape[1] == 2:
        return float(np.mean((probabilities[:, 1] - labels) ** 2))
    one_hot = label_binarize(labels, classes=list(range(probabilities.shape[1])))
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def negative_log_likelihood(labels: np.ndarray, probabilities: np.ndarray) -> float:
    clipped = np.clip(probabilities, EPSILON, 1.0)
    return float(log_loss(labels, clipped, labels=list(range(probabilities.shape[1]))))


def base_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float | int | str]:
    predictions = canonical_predictions(probabilities)
    n_classes = probabilities.shape[1]
    metrics: dict[str, float | int | str] = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "ece10_toplabel": expected_calibration_error(labels, predictions, probabilities, n_bins=10),
        "brier": brier_score(labels, probabilities),
        "brier_definition": "binary_positive_class" if n_classes == 2 else "multiclass_class_sum",
        "nll": negative_log_likelihood(labels, probabilities),
        "clipped_probability_count": int(
            np.sum((probabilities <= EPSILON) | (probabilities >= 1.0 - EPSILON))
        ),
    }
    if n_classes == 2:
        positive = probabilities[:, 1]
        metrics["auroc"] = float(roc_auc_score(labels, positive)) if len(np.unique(labels)) > 1 else math.nan
        metrics["auprc"] = (
            float(average_precision_score(labels, positive)) if len(np.unique(labels)) > 1 else math.nan
        )
    else:
        one_hot = label_binarize(labels, classes=list(range(n_classes)))
        metrics["auroc"] = float(
            roc_auc_score(one_hot, probabilities, average="macro", multi_class="ovr")
        )
        metrics["auprc"] = float(average_precision_score(one_hot, probabilities, average="macro"))
    return metrics


def entropy(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(probabilities, EPSILON, 1.0)
    return -np.sum(clipped * np.log(clipped), axis=1)


def confidence_scores(probabilities: np.ndarray) -> dict[str, np.ndarray]:
    sorted_probabilities = np.sort(probabilities, axis=1)
    margin = sorted_probabilities[:, -1] - sorted_probabilities[:, -2]
    maximum_entropy = math.log(probabilities.shape[1])
    return {
        "msp": probabilities.max(axis=1),
        "margin": margin,
        "neg_entropy": 1.0 - entropy(probabilities) / maximum_entropy,
    }


def deterministic_order(scores: np.ndarray, slide_ids: np.ndarray) -> np.ndarray:
    if len(scores) != len(slide_ids):
        raise CandidateAError("scores and slide_ids have different lengths")
    return np.lexsort((slide_ids.astype(str), -scores.astype(float)))


def ranking_equivalent(
    first: np.ndarray,
    second: np.ndarray,
    slide_ids: np.ndarray,
) -> bool:
    return np.array_equal(deterministic_order(first, slide_ids), deterministic_order(second, slide_ids))


def select_at_coverage(
    scores: np.ndarray,
    slide_ids: np.ndarray,
    coverage: float,
) -> CoverageSelection:
    if not 0.0 < coverage <= 1.0:
        raise CandidateAError(f"coverage must be in (0,1], found {coverage}")
    order = deterministic_order(scores, slide_ids)
    n_retained = max(1, int(math.ceil(len(order) * coverage)))
    indices = order[:n_retained]
    cutoff_score = float(scores[order[n_retained - 1]])
    cutoff_tie_count = int(np.sum(np.isclose(scores, cutoff_score, atol=0.0, rtol=0.0)))
    retained_tie_count = int(np.sum(np.isclose(scores[indices], cutoff_score, atol=0.0, rtol=0.0)))
    return CoverageSelection(
        requested_coverage=coverage,
        realized_coverage=n_retained / len(order),
        n_retained=n_retained,
        indices=indices,
        cutoff_score=cutoff_score,
        cutoff_tie_count=cutoff_tie_count,
        cuts_tie=retained_tie_count < cutoff_tie_count,
    )


def aurc(
    labels: np.ndarray,
    probabilities: np.ndarray,
    scores: np.ndarray,
    slide_ids: np.ndarray,
) -> float:
    predictions = canonical_predictions(probabilities)
    order = deterministic_order(scores, slide_ids)
    errors = (predictions[order] != labels[order]).astype(float)
    cumulative_risk = np.cumsum(errors) / np.arange(1, len(errors) + 1)
    return float(cumulative_risk.mean())


def selective_metrics(
    data: PredictionData,
    *,
    coverages: Sequence[float] = PREDECLARED_COVERAGES,
) -> list[dict[str, float | int | str]]:
    scores_by_name = confidence_scores(data.probabilities)
    rows: list[dict[str, float | int | str]] = []
    binary_equivalence = data.n_classes == 2 and all(
        ranking_equivalent(scores_by_name["msp"], scores_by_name[name], data.slide_ids)
        for name in ("margin", "neg_entropy")
    )
    for selector, scores in scores_by_name.items():
        selector_aurc = aurc(data.labels, data.probabilities, scores, data.slide_ids)
        for coverage in coverages:
            selection = select_at_coverage(scores, data.slide_ids, coverage)
            index = selection.indices
            retained_probabilities = data.probabilities[index]
            retained_labels = data.labels[index]
            retained_predictions = canonical_predictions(retained_probabilities)
            rows.append(
                {
                    "selector": selector,
                    "selector_role": "primary" if selector == PRIMARY_SELECTOR else "secondary",
                    "binary_selector_equivalence": int(binary_equivalence),
                    "aurc": selector_aurc,
                    "requested_coverage": selection.requested_coverage,
                    "realized_coverage": selection.realized_coverage,
                    "n_retained": selection.n_retained,
                    "cutoff_score": selection.cutoff_score,
                    "cutoff_tie_count": selection.cutoff_tie_count,
                    "cuts_tie": int(selection.cuts_tie),
                    "risk": float(1.0 - accuracy_score(retained_labels, retained_predictions)),
                    "accuracy": float(accuracy_score(retained_labels, retained_predictions)),
                    "macro_f1": float(
                        f1_score(retained_labels, retained_predictions, average="macro", zero_division=0)
                    ),
                    "ece10_toplabel": expected_calibration_error(
                        retained_labels, retained_predictions, retained_probabilities, n_bins=10
                    ),
                    "brier": brier_score(retained_labels, retained_probabilities),
                    "nll": negative_log_likelihood(retained_labels, retained_probabilities),
                }
            )
    return rows


def temperature_scale(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise CandidateAError(f"temperature must be positive, found {temperature}")
    clipped = np.clip(probabilities, EPSILON, 1.0)
    logits = np.log(clipped) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    exponentiated = np.exp(logits)
    return exponentiated / exponentiated.sum(axis=1, keepdims=True)


def fit_temperature(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    lower: float = 0.05,
    upper: float = 20.0,
) -> tuple[float, bool, float]:
    label_space = list(range(probabilities.shape[1]))

    def objective(log_temperature: float) -> float:
        scaled = temperature_scale(probabilities, math.exp(log_temperature))
        return float(log_loss(labels, np.clip(scaled, EPSILON, 1.0), labels=label_space))

    result = minimize_scalar(
        objective,
        bounds=(math.log(lower), math.log(upper)),
        method="bounded",
        options={"xatol": 1e-6},
    )
    return float(math.exp(result.x)), bool(result.success), float(result.fun)


def assert_temperature_invariants(
    labels: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    slide_ids: np.ndarray,
    *,
    atol: float = 1e-12,
) -> None:
    if not np.array_equal(canonical_predictions(before), canonical_predictions(after)):
        raise CandidateAError("temperature scaling changed hard predictions")
    before_metrics = base_metrics(labels, before)
    after_metrics = base_metrics(labels, after)
    for metric in ("auroc", "auprc"):
        if not math.isclose(float(before_metrics[metric]), float(after_metrics[metric]), abs_tol=atol, rel_tol=0.0):
            raise CandidateAError(f"temperature scaling changed {metric}")
    before_scores = confidence_scores(before)
    after_scores = confidence_scores(after)
    for selector in before_scores:
        if not ranking_equivalent(before_scores[selector], after_scores[selector], slide_ids):
            raise CandidateAError(f"temperature scaling changed {selector} ranking")


def concatenate_predictions(items: Sequence[PredictionData], *, synthetic_path: Path) -> PredictionData:
    if not items:
        raise CandidateAError("cannot concatenate an empty prediction list")
    n_classes = {item.n_classes for item in items}
    if len(n_classes) != 1:
        raise CandidateAError(f"cannot concatenate different class counts: {sorted(n_classes)}")
    slide_ids = np.concatenate([item.slide_ids for item in items])
    if pd.Series(slide_ids).duplicated().any():
        raise CandidateAError("pooled OOF predictions contain duplicate slide_id values")
    labels = np.concatenate([item.labels for item in items])
    probabilities = np.concatenate([item.probabilities for item in items], axis=0)
    patients = (
        np.concatenate([item.patients for item in items])
        if all(item.patients is not None for item in items)
        else None
    )
    folds = np.concatenate(
        [
            item.folds
            if item.folds is not None
            else np.full(len(item.labels), str(index), dtype=object)
            for index, item in enumerate(items)
        ]
    )
    frame = pd.DataFrame({"slide_id": slide_ids, "label": labels})
    return PredictionData(
        path=synthetic_path,
        frame=frame,
        slide_ids=slide_ids,
        labels=labels,
        predictions=canonical_predictions(probabilities),
        probabilities=probabilities,
        n_classes=next(iter(n_classes)),
        patients=patients,
        folds=folds,
        clipped_probability_count=int(
            np.sum((probabilities <= EPSILON) | (probabilities >= 1.0 - EPSILON))
        ),
    )


def align_predictions(first: PredictionData, second: PredictionData) -> tuple[PredictionData, PredictionData]:
    first_index = pd.Index(first.slide_ids)
    second_index = pd.Index(second.slide_ids)
    if set(first_index) != set(second_index):
        raise CandidateAError(
            f"paired methods have different slide sets: first={len(first_index)}, second={len(second_index)}"
        )
    second_positions = second_index.get_indexer(first_index)
    if (second_positions < 0).any():
        raise CandidateAError("failed to align paired prediction rows")
    if not np.array_equal(first.labels, second.labels[second_positions]):
        raise CandidateAError("paired methods disagree on labels")

    def subset(data: PredictionData, positions: np.ndarray) -> PredictionData:
        return PredictionData(
            path=data.path,
            frame=data.frame.iloc[positions].reset_index(drop=True),
            slide_ids=data.slide_ids[positions],
            labels=data.labels[positions],
            predictions=data.predictions[positions],
            probabilities=data.probabilities[positions],
            n_classes=data.n_classes,
            patients=data.patients[positions] if data.patients is not None else None,
            folds=data.folds[positions] if data.folds is not None else None,
            saved_prediction_disagreements=data.saved_prediction_disagreements,
            clipped_probability_count=data.clipped_probability_count,
        )

    return first, subset(second, second_positions)


def _bootstrap_indices(data: PredictionData, rng: np.random.Generator) -> np.ndarray:
    folds = data.folds if data.folds is not None else np.full(len(data.labels), "all", dtype=object)
    patients = data.patients if data.patients is not None else data.slide_ids
    sampled: list[int] = []
    for fold in sorted(np.unique(folds).astype(str)):
        fold_positions = np.flatnonzero(folds.astype(str) == fold)
        fold_patients = patients[fold_positions].astype(str)
        clusters = sorted(np.unique(fold_patients))
        chosen = rng.choice(clusters, size=len(clusters), replace=True)
        by_cluster = {cluster: fold_positions[fold_patients == cluster] for cluster in clusters}
        for cluster in chosen:
            sampled.extend(by_cluster[str(cluster)].tolist())
    return np.asarray(sampled, dtype=int)


def paired_bootstrap_delta(
    first: PredictionData,
    second: PredictionData,
    metric: Callable[[PredictionData], float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> BootstrapResult:
    first, second = align_predictions(first, second)
    observed = float(metric(first) - metric(second))
    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    for replicate in range(n_boot):
        positions = _bootstrap_indices(first, rng)
        if len(np.unique(first.labels[positions])) < 2:
            continue
        synthetic_ids = np.array(
            [f"{first.slide_ids[position]}__boot{replicate}_{index}" for index, position in enumerate(positions)]
        )

        def sampled(data: PredictionData) -> PredictionData:
            return PredictionData(
                path=data.path,
                frame=data.frame.iloc[positions].reset_index(drop=True),
                slide_ids=synthetic_ids,
                labels=data.labels[positions],
                predictions=data.predictions[positions],
                probabilities=data.probabilities[positions],
                n_classes=data.n_classes,
                patients=data.patients[positions] if data.patients is not None else None,
                folds=data.folds[positions] if data.folds is not None else None,
            )

        try:
            deltas.append(float(metric(sampled(first)) - metric(sampled(second))))
        except (CandidateAError, ValueError):
            continue
    if len(deltas) < 10:
        return BootstrapResult(observed, math.nan, math.nan, len(deltas))
    low, high = np.percentile(np.asarray(deltas), [2.5, 97.5])
    return BootstrapResult(observed, float(low), float(high), len(deltas))


def metric_accessor(name: str, *, coverage: float | None = None) -> Callable[[PredictionData], float]:
    if name in {"nll", "ece10_toplabel", "brier", "auroc", "auprc", "accuracy", "macro_f1"}:
        return lambda data: float(base_metrics(data.labels, data.probabilities)[name])
    if name == "aurc":
        return lambda data: aurc(
            data.labels,
            data.probabilities,
            confidence_scores(data.probabilities)[PRIMARY_SELECTOR],
            data.slide_ids,
        )
    if name == "risk":
        if coverage is None:
            raise CandidateAError("risk metric requires coverage")

        def risk_at_coverage(data: PredictionData) -> float:
            scores = confidence_scores(data.probabilities)[PRIMARY_SELECTOR]
            selection = select_at_coverage(scores, data.slide_ids, coverage)
            predictions = canonical_predictions(data.probabilities[selection.indices])
            return float(1.0 - accuracy_score(data.labels[selection.indices], predictions))

        return risk_at_coverage
    raise CandidateAError(f"unsupported metric accessor: {name}")


def write_tsv(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    materialized = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not materialized:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in materialized:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in materialized:
            writer.writerow({key: _format_value(row.get(key, "")) for key in fieldnames})


def _format_value(value: object) -> object:
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return "nan" if math.isnan(numeric) else f"{numeric:.12g}"
    if value is None:
        return ""
    return value
