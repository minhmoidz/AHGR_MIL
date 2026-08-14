#!/usr/bin/env python3
"""Fail-closed evaluator and proxy gate runner for Candidate E v2."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import label_binarize

from candidate_a_core import (
    EPSILON,
    PREDECLARED_COVERAGES,
    brier_score,
    confidence_scores,
    deterministic_order,
    negative_log_likelihood,
    select_at_coverage,
)

PROTOCOL_ID = "TRC-CAL-E-001"
SUPPORTED_DATASETS = ("TCGA-ESCA", "TCGA-Lung")
VARIANTS = ("CE", "LS", "ENT", "MARGIN", "FULL", "LS_ENT", "LS_MARGIN", "ENT_MARGIN")
VARIANT_FACTOR_COUNTS = {
    "CE": 0,
    "LS": 1,
    "ENT": 1,
    "MARGIN": 1,
    "FULL": 3,
    "LS_ENT": 2,
    "LS_MARGIN": 2,
    "ENT_MARGIN": 2,
}
REQUIRED_METADATA_COLUMNS = (
    "run_id",
    "dataset",
    "protocol_id",
    "variant",
    "fold",
    "seed",
    "split",
    "slide_id",
    "patient_id",
    "label",
    "pred",
    "checkpoint_sha256",
    "split_sha256",
    "config_sha256",
)
CONSTANT_METADATA_COLUMNS = (
    "run_id",
    "dataset",
    "protocol_id",
    "variant",
    "fold",
    "seed",
    "split",
    "checkpoint_sha256",
    "split_sha256",
    "config_sha256",
)
HASH_COLUMNS = ("checkpoint_sha256", "split_sha256", "config_sha256")
FORBIDDEN_PROBABILITY_ALIASES = ("prob", "probability", "probs")
HASH_RE = re.compile(r"^[0-9a-fA-F]{64}$")
INDEXED_RE = re.compile(r"^(logit|prob)_(\d+)$")
EXPECTED_OOF_COUNTS = {"TCGA-ESCA": 156, "TCGA-Lung": 647}
HIGH_CONFIDENCE_THRESHOLDS = (0.90, 0.95)
PROBABILITY_ATOL = 1e-6
PROBABILITY_RTOL = 1e-5
CF_RANDOM_STATE = 1729
CF_DEFAULT_SPLITS = 5


class CandidateEEvaluatorError(ValueError):
    """Raised when an artifact violates the Candidate E v2 contract."""


@dataclass(frozen=True)
class ValidatedPrediction:
    path: Path
    frame: pd.DataFrame
    run_id: str
    dataset: str
    protocol_id: str
    variant: str
    fold: int
    seed: int
    split: str
    slide_ids: np.ndarray
    patient_ids: np.ndarray
    labels: np.ndarray
    predictions: np.ndarray
    logits: np.ndarray
    probabilities: np.ndarray
    n_classes: int
    hashes: dict[str, str]


@dataclass(frozen=True)
class CrossFittedTemperatureResult:
    probabilities: np.ndarray
    predictions: np.ndarray
    temperatures: tuple[float, ...]
    holdout_folds: np.ndarray
    metrics: dict[str, float | int | str]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_csv_strict(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise CandidateEEvaluatorError(f"file does not exist: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        try:
            header = next(csv.reader(handle))
        except StopIteration as exc:
            raise CandidateEEvaluatorError(f"CSV is empty: {path}") from exc
    duplicates = sorted({name for name in header if header.count(name) > 1})
    if duplicates:
        raise CandidateEEvaluatorError(f"duplicate CSV columns: {duplicates}")
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        raise CandidateEEvaluatorError(f"cannot parse CSV {path}: {exc}") from exc
    if frame.empty:
        raise CandidateEEvaluatorError(f"prediction file is empty: {path}")
    return frame


def _require_no_missing(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    for column in columns:
        if frame[column].isna().any():
            raise CandidateEEvaluatorError(f"column {column} contains missing values")
        if frame[column].dtype == object and frame[column].astype(str).str.strip().eq("").any():
            raise CandidateEEvaluatorError(f"column {column} contains empty values")


def _numeric_column(frame: pd.DataFrame, column: str) -> np.ndarray:
    try:
        values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
    except Exception as exc:
        raise CandidateEEvaluatorError(f"column {column} is not strictly numeric") from exc
    if not np.isfinite(values).all():
        raise CandidateEEvaluatorError(f"column {column} contains NaN or Inf")
    return values


def _integer_column(frame: pd.DataFrame, column: str) -> np.ndarray:
    values = _numeric_column(frame, column)
    if not np.equal(values, np.floor(values)).all():
        raise CandidateEEvaluatorError(f"column {column} must contain integers")
    return values.astype(int)


def _indexed_columns(frame: pd.DataFrame, prefix: str) -> list[str]:
    matching = [str(column) for column in frame.columns if str(column).startswith(prefix)]
    malformed = [column for column in matching if INDEXED_RE.fullmatch(column) is None]
    if malformed:
        raise CandidateEEvaluatorError(f"malformed {prefix.rstrip('_')} columns: {malformed}")
    indexed = sorted((int(column.split("_")[1]), column) for column in matching)
    if not indexed:
        raise CandidateEEvaluatorError(f"missing {prefix}0..C-1 columns")
    expected_indices = list(range(indexed[-1][0] + 1))
    observed_indices = [index for index, _ in indexed]
    if observed_indices != expected_indices:
        raise CandidateEEvaluatorError(
            f"{prefix.rstrip('_')} columns must be contiguous 0..C-1; found {observed_indices}"
        )
    return [column for _, column in indexed]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentiated = np.exp(shifted)
    denominator = exponentiated.sum(axis=1, keepdims=True)
    if not np.isfinite(exponentiated).all() or not np.isfinite(denominator).all() or (denominator <= 0).any():
        raise CandidateEEvaluatorError("softmax produced nonfinite probabilities")
    return exponentiated / denominator


def _ensure_finite_payload(value: object, *, context: str) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _ensure_finite_payload(item, context=f"{context}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _ensure_finite_payload(item, context=f"{context}[{index}]")
    elif isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        raise CandidateEEvaluatorError(f"nonfinite metric at {context}")


def _finite_ratio(numerator: float, denominator: float, *, context: str) -> float:
    if not math.isfinite(numerator) or not math.isfinite(denominator) or denominator <= 0:
        raise CandidateEEvaluatorError(f"nonfinite or nonpositive denominator for {context}")
    value = numerator / denominator
    if not math.isfinite(value):
        raise CandidateEEvaluatorError(f"nonfinite ratio for {context}")
    return value


def read_split_file(path: Path) -> pd.DataFrame:
    frame = _read_csv_strict(path)
    required = {"slide_id", "patient_id", "label", "split"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise CandidateEEvaluatorError(f"split file missing columns: {missing}")
    _require_no_missing(frame, sorted(required))
    slide_ids = frame["slide_id"].astype(str)
    if slide_ids.duplicated().any():
        duplicates = slide_ids.loc[slide_ids.duplicated()].tolist()[:3]
        raise CandidateEEvaluatorError(f"split file contains duplicate slide_id values: {duplicates}")
    _integer_column(frame, "label")
    normalized = frame["split"].astype(str).str.strip().str.lower()
    unknown = sorted(set(normalized).difference({"train", "val", "test"}))
    if unknown:
        raise CandidateEEvaluatorError(f"split file contains unknown split values: {unknown}")
    validate_patient_separation(frame)
    return frame


def validate_patient_separation(split_frame: pd.DataFrame) -> None:
    normalized = split_frame["split"].astype(str).str.strip().str.lower()
    patients = split_frame["patient_id"].astype(str)
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = set(patients.loc[normalized == left]).intersection(patients.loc[normalized == right])
        if overlap:
            raise CandidateEEvaluatorError(
                f"{left}/{right} patient overlap detected: {sorted(overlap)[:3]}"
            )


def _validate_against_split(
    data: ValidatedPrediction,
    split_frame: pd.DataFrame,
    expected_split: str,
) -> None:
    normalized = split_frame["split"].astype(str).str.strip().str.lower()
    expected = split_frame.loc[normalized == expected_split.lower()].copy()
    if expected.empty:
        raise CandidateEEvaluatorError(f"split file has no split={expected_split} rows")
    expected_ids = expected["slide_id"].astype(str)
    observed_ids = pd.Index(data.slide_ids.astype(str))
    if set(expected_ids) != set(observed_ids):
        missing = sorted(set(expected_ids).difference(observed_ids))
        extra = sorted(set(observed_ids).difference(expected_ids))
        raise CandidateEEvaluatorError(
            f"prediction/split membership mismatch: missing={missing[:3]}, extra={extra[:3]}, "
            f"expected={len(expected_ids)}, observed={len(observed_ids)}"
        )
    expected_by_id = expected.assign(slide_id=expected_ids).set_index("slide_id")
    aligned = expected_by_id.loc[observed_ids]
    expected_labels = pd.to_numeric(aligned["label"], errors="raise").to_numpy(dtype=int)
    label_mismatches = int(np.sum(expected_labels != data.labels))
    if label_mismatches:
        raise CandidateEEvaluatorError(
            f"prediction labels disagree with split labels on {label_mismatches} rows"
        )
    expected_patients = aligned["patient_id"].astype(str).to_numpy()
    patient_mismatches = int(np.sum(expected_patients != data.patient_ids.astype(str)))
    if patient_mismatches:
        raise CandidateEEvaluatorError(
            f"prediction patient IDs disagree with split file on {patient_mismatches} rows"
        )


def _validate_contract_metadata(data: ValidatedPrediction) -> None:
    if data.protocol_id != PROTOCOL_ID:
        raise CandidateEEvaluatorError(
            f"protocol mismatch: expected={PROTOCOL_ID}, observed={data.protocol_id}"
        )
    if data.dataset not in SUPPORTED_DATASETS:
        raise CandidateEEvaluatorError(
            f"dataset {data.dataset} is outside Candidate E protocol: {SUPPORTED_DATASETS}"
        )
    if data.variant not in VARIANTS:
        raise CandidateEEvaluatorError(f"unknown Candidate E variant: {data.variant}")
    if data.fold not in range(5):
        raise CandidateEEvaluatorError(f"fold must be in 0..4, observed={data.fold}")
    expected_seed = 42 + data.fold
    if data.seed != expected_seed:
        raise CandidateEEvaluatorError(
            f"seed policy mismatch for fold {data.fold}: expected={expected_seed}, observed={data.seed}"
        )


def validate_prediction_file(
    path: str | Path,
    *,
    expected_split: str,
    split_csv: str | Path | None = None,
    expected_hashes: Mapping[str, str] | None = None,
    expected_dataset: str | None = None,
    expected_protocol_id: str | None = None,
    expected_variant: str | None = None,
    expected_fold: int | None = None,
    expected_seed: int | None = None,
) -> ValidatedPrediction:
    """Load and strictly validate one prediction CSV without changing its rows."""
    path = Path(path)
    frame = _read_csv_strict(path)
    missing = sorted(set(REQUIRED_METADATA_COLUMNS).difference(frame.columns))
    if missing:
        raise CandidateEEvaluatorError(f"missing required columns: {missing}")
    aliases = [column for column in FORBIDDEN_PROBABILITY_ALIASES if column in frame.columns]
    if aliases:
        raise CandidateEEvaluatorError(f"forbidden probability alias columns: {aliases}")

    logit_columns = _indexed_columns(frame, "logit_")
    probability_columns = _indexed_columns(frame, "prob_")
    if len(logit_columns) != len(probability_columns):
        raise CandidateEEvaluatorError(
            f"logit/probability class counts disagree: {len(logit_columns)} vs {len(probability_columns)}"
        )
    n_classes = len(logit_columns)
    if n_classes < 2:
        raise CandidateEEvaluatorError(f"at least two classes are required, found {n_classes}")

    checked_columns = list(REQUIRED_METADATA_COLUMNS) + logit_columns + probability_columns
    _require_no_missing(frame, checked_columns)
    for column in CONSTANT_METADATA_COLUMNS:
        values = frame[column].astype(str).str.strip()
        if values.nunique(dropna=False) != 1:
            raise CandidateEEvaluatorError(f"metadata column {column} contains multiple values")

    folds = _integer_column(frame, "fold")
    seeds = _integer_column(frame, "seed")
    labels = _integer_column(frame, "label")
    predictions = _integer_column(frame, "pred")
    logits = np.column_stack([_numeric_column(frame, column) for column in logit_columns])
    probabilities = np.column_stack(
        [_numeric_column(frame, column) for column in probability_columns]
    )

    if ((labels < 0) | (labels >= n_classes)).any():
        raise CandidateEEvaluatorError(f"labels must be in 0..{n_classes - 1}")
    if ((predictions < 0) | (predictions >= n_classes)).any():
        raise CandidateEEvaluatorError(f"predictions must be in 0..{n_classes - 1}")
    if (probabilities < -PROBABILITY_ATOL).any() or (probabilities > 1.0 + PROBABILITY_ATOL).any():
        raise CandidateEEvaluatorError("probabilities fall outside [0,1]")
    row_sums = probabilities.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=PROBABILITY_ATOL, rtol=0.0):
        raise CandidateEEvaluatorError(
            f"probability rows do not sum to one; max error={np.max(np.abs(row_sums - 1.0)):.3g}"
        )
    replayed = _softmax(logits)
    if not np.allclose(probabilities, replayed, atol=PROBABILITY_ATOL, rtol=PROBABILITY_RTOL):
        raise CandidateEEvaluatorError(
            f"saved probabilities disagree with softmax(logits); max error="
            f"{np.max(np.abs(probabilities - replayed)):.3g}"
        )
    canonical_predictions = np.argmax(probabilities, axis=1).astype(int)
    disagreements = int(np.sum(predictions != canonical_predictions))
    if disagreements:
        raise CandidateEEvaluatorError(
            f"pred disagrees with argmax(probabilities) on {disagreements} rows"
        )

    slide_ids = frame["slide_id"].astype(str).to_numpy()
    if pd.Series(slide_ids).duplicated().any():
        duplicates = pd.Series(slide_ids).loc[pd.Series(slide_ids).duplicated()].tolist()[:3]
        raise CandidateEEvaluatorError(f"duplicate slide_id values: {duplicates}")
    patient_ids = frame["patient_id"].astype(str).to_numpy()
    split = frame["split"].astype(str).str.strip().iloc[0].lower()
    if split != expected_split.lower():
        raise CandidateEEvaluatorError(f"expected split={expected_split}, found split={split}")

    hashes = {column: frame[column].astype(str).str.strip().iloc[0].lower() for column in HASH_COLUMNS}
    for column, value in hashes.items():
        if HASH_RE.fullmatch(value) is None:
            raise CandidateEEvaluatorError(f"{column} is not a 64-character SHA-256 hex digest")
    if expected_hashes:
        unknown = sorted(set(expected_hashes).difference(HASH_COLUMNS))
        if unknown:
            raise CandidateEEvaluatorError(f"unknown expected hash keys: {unknown}")
        for column, expected in expected_hashes.items():
            if hashes[column] != str(expected).strip().lower():
                raise CandidateEEvaluatorError(
                    f"hash mismatch for {column}: expected={expected}, observed={hashes[column]}"
                )

    data = ValidatedPrediction(
        path=path,
        frame=frame.reset_index(drop=True),
        run_id=frame["run_id"].astype(str).str.strip().iloc[0],
        dataset=frame["dataset"].astype(str).str.strip().iloc[0],
        protocol_id=frame["protocol_id"].astype(str).str.strip().iloc[0],
        variant=frame["variant"].astype(str).str.strip().iloc[0].upper(),
        fold=int(folds[0]),
        seed=int(seeds[0]),
        split=split,
        slide_ids=slide_ids,
        patient_ids=patient_ids,
        labels=labels,
        predictions=predictions,
        logits=logits,
        probabilities=probabilities,
        n_classes=n_classes,
        hashes=hashes,
    )
    _validate_contract_metadata(data)

    expected_values = {
        "dataset": expected_dataset,
        "protocol_id": expected_protocol_id,
        "variant": None if expected_variant is None else expected_variant.upper(),
        "fold": expected_fold,
        "seed": expected_seed,
    }
    observed_values = {
        "dataset": data.dataset,
        "protocol_id": data.protocol_id,
        "variant": data.variant,
        "fold": data.fold,
        "seed": data.seed,
    }
    for key, expected in expected_values.items():
        if expected is not None and observed_values[key] != expected:
            raise CandidateEEvaluatorError(
                f"metadata mismatch for {key}: expected={expected}, observed={observed_values[key]}"
            )

    if split_csv is not None:
        split_path = Path(split_csv)
        observed_split_hash = sha256_file(split_path)
        if data.hashes["split_sha256"] != observed_split_hash:
            raise CandidateEEvaluatorError(
                f"hash mismatch for split_sha256: expected file hash={observed_split_hash}, "
                f"observed={data.hashes['split_sha256']}"
            )
        split_frame = read_split_file(split_path)
        _validate_against_split(data, split_frame, expected_split)
    return data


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
        mask = ((confidence >= lower) if index == 0 else (confidence > lower)) & (confidence <= upper)
        if mask.any():
            result += float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    return float(result)


def classwise_ece(labels: np.ndarray, probabilities: np.ndarray, *, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    class_values: list[float] = []
    for class_index in range(probabilities.shape[1]):
        targets = labels == class_index
        scores = probabilities[:, class_index]
        value = 0.0
        for index in range(n_bins):
            lower, upper = edges[index], edges[index + 1]
            mask = ((scores >= lower) if index == 0 else (scores > lower)) & (scores <= upper)
            if mask.any():
                value += float(mask.mean()) * abs(float(targets[mask].mean()) - float(scores[mask].mean()))
        class_values.append(value)
    return float(np.mean(class_values))


def compute_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    predictions: np.ndarray | None = None,
) -> dict[str, float | int | str]:
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=float)
    if labels.ndim != 1 or probabilities.ndim != 2 or len(labels) != len(probabilities) or len(labels) == 0:
        raise CandidateEEvaluatorError("labels/probabilities have invalid or empty shapes")
    if not np.isfinite(probabilities).all():
        raise CandidateEEvaluatorError("probabilities contain NaN or Inf")
    if (probabilities < 0).any() or (probabilities > 1).any():
        raise CandidateEEvaluatorError("probabilities fall outside [0,1]")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=PROBABILITY_ATOL, rtol=0.0):
        raise CandidateEEvaluatorError("probability rows do not sum to one")
    predictions = np.argmax(probabilities, axis=1).astype(int) if predictions is None else np.asarray(predictions)
    if predictions.shape != labels.shape:
        raise CandidateEEvaluatorError("predictions and labels have different shapes")
    n_classes = probabilities.shape[1]
    if set(np.unique(labels)) != set(range(n_classes)):
        raise CandidateEEvaluatorError("metrics require every class to be represented")
    metrics: dict[str, float | int | str] = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "ece10_toplabel": expected_calibration_error(labels, predictions, probabilities),
        "ece10_classwise": classwise_ece(labels, probabilities),
        "brier": brier_score(labels, probabilities),
        "brier_definition": "binary_positive_class" if n_classes == 2 else "multiclass_class_sum",
        "nll": negative_log_likelihood(labels, probabilities),
        "clipped_probability_count": int(
            np.sum((probabilities <= EPSILON) | (probabilities >= 1.0 - EPSILON))
        ),
    }
    if n_classes == 2:
        metrics["auroc"] = float(roc_auc_score(labels, probabilities[:, 1]))
        metrics["auprc"] = float(average_precision_score(labels, probabilities[:, 1]))
    else:
        one_hot = label_binarize(labels, classes=list(range(n_classes)))
        metrics["auroc"] = float(
            roc_auc_score(one_hot, probabilities, average="macro", multi_class="ovr")
        )
        metrics["auprc"] = float(average_precision_score(one_hot, probabilities, average="macro"))
    _ensure_finite_payload(metrics, context="metrics")
    return metrics


def _temperature_nll(log_temperature: float, logits: np.ndarray, labels: np.ndarray) -> float:
    temperature = math.exp(log_temperature)
    probabilities = _softmax(logits / temperature)
    value = float(negative_log_likelihood(labels, probabilities))
    return value if math.isfinite(value) else math.inf


def _fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Deterministically minimize NLL over T in [exp(-5), exp(5)]."""
    left, right = -5.0, 5.0
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = right - ratio * (right - left)
    x2 = left + ratio * (right - left)
    f1 = _temperature_nll(x1, logits, labels)
    f2 = _temperature_nll(x2, logits, labels)
    for _ in range(96):
        if f1 <= f2:
            right, x2, f2 = x2, x1, f1
            x1 = right - ratio * (right - left)
            f1 = _temperature_nll(x1, logits, labels)
        else:
            left, x1, f1 = x1, x2, f2
            x2 = left + ratio * (right - left)
            f2 = _temperature_nll(x2, logits, labels)
    temperature = math.exp((left + right) / 2.0)
    if not math.isfinite(temperature) or temperature <= 0:
        raise CandidateEEvaluatorError("temperature fitting produced a nonfinite value")
    return temperature


def cross_fitted_temperature_scaling(
    data: ValidatedPrediction,
    *,
    n_splits: int = CF_DEFAULT_SPLITS,
) -> CrossFittedTemperatureResult:
    """Fit on patient-disjoint validation complements and score held-out patients."""
    patient_label_counts = (
        pd.DataFrame({"patient_id": data.patient_ids.astype(str), "label": data.labels})
        .groupby("patient_id", sort=False)["label"]
        .nunique()
    )
    if (patient_label_counts != 1).any():
        raise CandidateEEvaluatorError("cross-fitted TS requires one label per patient")
    patient_labels = (
        pd.DataFrame({"patient_id": data.patient_ids.astype(str), "label": data.labels})
        .drop_duplicates("patient_id")
    )
    class_patient_counts = np.bincount(
        patient_labels["label"].to_numpy(dtype=int), minlength=data.n_classes
    )
    if (class_patient_counts < 2).any():
        raise CandidateEEvaluatorError(
            "cross-fitted temperature scaling requires at least two patients per class"
        )
    actual_splits = min(int(n_splits), int(class_patient_counts.min()))
    if actual_splits < 2:
        raise CandidateEEvaluatorError("cross-fitted temperature scaling requires at least two folds")

    stable_order = np.argsort(data.slide_ids.astype(str), kind="mergesort")
    ordered_labels = data.labels[stable_order]
    ordered_patients = data.patient_ids[stable_order].astype(str)
    splitter = StratifiedGroupKFold(
        n_splits=actual_splits,
        shuffle=True,
        random_state=CF_RANDOM_STATE,
    )
    scaled = np.empty_like(data.probabilities, dtype=float)
    holdout_folds = np.full(len(data.labels), -1, dtype=int)
    temperatures: list[float] = []
    for fold_index, (fit_ordered, score_ordered) in enumerate(
        splitter.split(np.zeros(len(ordered_labels)), ordered_labels, groups=ordered_patients)
    ):
        fit_indices = stable_order[fit_ordered]
        score_indices = stable_order[score_ordered]
        if set(data.patient_ids[fit_indices].astype(str)).intersection(
            data.patient_ids[score_indices].astype(str)
        ):
            raise CandidateEEvaluatorError("temperature fit and score patients overlap")
        temperature = _fit_temperature(data.logits[fit_indices], data.labels[fit_indices])
        temperatures.append(temperature)
        scaled[score_indices] = _softmax(data.logits[score_indices] / temperature)
        holdout_folds[score_indices] = fold_index
    if (holdout_folds < 0).any() or not np.isfinite(scaled).all():
        raise CandidateEEvaluatorError("cross-fitted temperature scaling did not score every row")
    predictions = np.argmax(scaled, axis=1).astype(int)
    metrics = compute_metrics(data.labels, scaled, predictions)
    return CrossFittedTemperatureResult(
        probabilities=scaled,
        predictions=predictions,
        temperatures=tuple(float(value) for value in temperatures),
        holdout_folds=holdout_folds,
        metrics=metrics,
    )


def _aurc(data: ValidatedPrediction, scores: np.ndarray) -> float:
    order = deterministic_order(scores, data.slide_ids)
    errors = (data.predictions[order] != data.labels[order]).astype(float)
    value = float(np.mean(np.cumsum(errors) / np.arange(1, len(errors) + 1)))
    if not math.isfinite(value):
        raise CandidateEEvaluatorError("AURC is nonfinite")
    return value


def selective_metrics(data: ValidatedPrediction) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    for selector, scores in confidence_scores(data.probabilities).items():
        selector_aurc = _aurc(data, scores)
        for coverage in PREDECLARED_COVERAGES:
            selection = select_at_coverage(scores, data.slide_ids, coverage)
            indices = selection.indices
            retained_predictions = data.predictions[indices]
            retained_labels = data.labels[indices]
            rows.append(
                {
                    "selector": selector,
                    "requested_coverage": float(coverage),
                    "realized_coverage": float(selection.realized_coverage),
                    "n_retained": int(selection.n_retained),
                    "risk": float(np.mean(retained_predictions != retained_labels)),
                    "aurc": selector_aurc,
                    "cutoff_score": float(selection.cutoff_score),
                    "cutoff_tie_count": int(selection.cutoff_tie_count),
                    "cuts_tie": int(selection.cuts_tie),
                }
            )
    _ensure_finite_payload(rows, context="selective_metrics")
    return rows


def high_confidence_errors(data: ValidatedPrediction) -> list[dict[str, object]]:
    confidence = data.probabilities.max(axis=1)
    wrong = data.predictions != data.labels
    rows: list[dict[str, object]] = []
    for threshold in HIGH_CONFIDENCE_THRESHOLDS:
        selected = confidence >= threshold
        error_indices = np.flatnonzero(selected & wrong)
        rows.append(
            {
                "threshold": threshold,
                "n_at_or_above_threshold": int(selected.sum()),
                "n_errors": int(len(error_indices)),
                "error_rate_among_selected": float(wrong[selected].mean()) if selected.any() else 0.0,
                "errors": [
                    {
                        "slide_id": str(data.slide_ids[index]),
                        "patient_id": str(data.patient_ids[index]),
                        "label": int(data.labels[index]),
                        "pred": int(data.predictions[index]),
                        "confidence": float(confidence[index]),
                    }
                    for index in error_indices
                ],
            }
        )
    _ensure_finite_payload(rows, context="high_confidence_errors")
    return rows


def _pooled_data(items: Sequence[ValidatedPrediction], *, split: str) -> ValidatedPrediction:
    if not items:
        raise CandidateEEvaluatorError("cannot pool an empty prediction collection")
    slide_ids = np.concatenate([item.slide_ids for item in items])
    if pd.Series(slide_ids).duplicated().any():
        raise CandidateEEvaluatorError("pooled predictions contain duplicate slide_id values")
    probabilities = np.concatenate([item.probabilities for item in items], axis=0)
    labels = np.concatenate([item.labels for item in items])
    predictions = np.concatenate([item.predictions for item in items])
    return ValidatedPrediction(
        path=Path("<pooled>"),
        frame=pd.concat([item.frame for item in items], ignore_index=True),
        run_id="<pooled>",
        dataset=items[0].dataset,
        protocol_id=items[0].protocol_id,
        variant=items[0].variant,
        fold=-1,
        seed=-1,
        split=split,
        slide_ids=slide_ids,
        patient_ids=np.concatenate([item.patient_ids for item in items]),
        labels=labels,
        predictions=predictions,
        logits=np.concatenate([item.logits for item in items], axis=0),
        probabilities=probabilities,
        n_classes=items[0].n_classes,
        hashes={},
    )


def validation_report(data: ValidatedPrediction) -> dict[str, object]:
    report = {
        "valid": True,
        "status": "BASELINE_READY" if data.variant == "CE" else "INCONCLUSIVE",
        "path": str(data.path),
        "run_id": data.run_id,
        "dataset": data.dataset,
        "protocol_id": data.protocol_id,
        "variant": data.variant,
        "fold": data.fold,
        "seed": data.seed,
        "split": data.split,
        "rows": len(data.labels),
        "n_classes": data.n_classes,
        "metrics": compute_metrics(data.labels, data.probabilities, data.predictions),
        "selective_metrics": selective_metrics(data),
        "high_confidence_errors": high_confidence_errors(data),
    }
    _ensure_finite_payload(report, context="validation_report")
    return report


def _relative_reduction(reference: float, candidate: float) -> float:
    if not math.isfinite(reference) or not math.isfinite(candidate):
        raise CandidateEEvaluatorError("nonfinite primary metric in gate evaluation")
    if reference <= 0:
        return 0.0 if candidate == reference else (-math.inf if candidate > reference else math.inf)
    return (reference - candidate) / reference


def _metric_deltas(reference: Mapping[str, object], candidate: Mapping[str, object]) -> dict[str, float]:
    return {
        "nll_relative_reduction": _relative_reduction(float(reference["nll"]), float(candidate["nll"])),
        "brier_relative_reduction": _relative_reduction(float(reference["brier"]), float(candidate["brier"])),
        "auroc_delta": float(candidate["auroc"]) - float(reference["auroc"]),
        "auprc_delta": float(candidate["auprc"]) - float(reference["auprc"]),
        "ece10_toplabel_delta": float(candidate["ece10_toplabel"]) - float(reference["ece10_toplabel"]),
    }


def _check_matched_pair(reference: ValidatedPrediction, candidate: ValidatedPrediction) -> None:
    for field in ("dataset", "protocol_id", "fold", "seed", "split", "n_classes"):
        if getattr(reference, field) != getattr(candidate, field):
            raise CandidateEEvaluatorError(
                f"matched-arm mismatch for {field}: CE={getattr(reference, field)}, "
                f"candidate={getattr(candidate, field)}"
            )
    if reference.hashes["split_sha256"] != candidate.hashes["split_sha256"]:
        raise CandidateEEvaluatorError("matched arms use different split hashes")
    if set(reference.slide_ids.astype(str)) != set(candidate.slide_ids.astype(str)):
        raise CandidateEEvaluatorError("matched arms have different validation membership")
    reference_labels = dict(zip(reference.slide_ids.astype(str), reference.labels, strict=True))
    for slide_id, label in zip(candidate.slide_ids.astype(str), candidate.labels, strict=True):
        if reference_labels[slide_id] != label:
            raise CandidateEEvaluatorError("matched arms have inconsistent labels")
    if candidate.variant == "CE":
        raise CandidateEEvaluatorError("candidate arm must not use variant CE")
    if reference.hashes["checkpoint_sha256"] == candidate.hashes["checkpoint_sha256"]:
        raise CandidateEEvaluatorError("CE and candidate cannot share a checkpoint hash")
    if reference.hashes["config_sha256"] == candidate.hashes["config_sha256"]:
        raise CandidateEEvaluatorError("CE and candidate cannot share a config hash")


def _temperature_payload(result: CrossFittedTemperatureResult) -> dict[str, object]:
    return {
        "method": "deterministic_validation_only_cross_fit",
        "n_folds": len(result.temperatures),
        "temperatures": list(result.temperatures),
        "metrics": result.metrics,
    }


def evaluate_proxy_a(
    ce_prediction: str | Path,
    candidate_predictions: Sequence[str | Path],
    *,
    split_csv: str | Path,
) -> dict[str, object]:
    """Evaluate the registered fold-0 validation-only Proxy-A gate."""
    ce = validate_prediction_file(
        ce_prediction,
        expected_split="val",
        split_csv=split_csv,
        expected_dataset="TCGA-ESCA",
        expected_protocol_id=PROTOCOL_ID,
        expected_variant="CE",
        expected_fold=0,
        expected_seed=42,
    )
    ce_metrics = compute_metrics(ce.labels, ce.probabilities, ce.predictions)
    ce_ts = cross_fitted_temperature_scaling(ce)
    baseline = {
        "status": "BASELINE_READY",
        "run_id": ce.run_id,
        "variant": ce.variant,
        "raw_metrics": ce_metrics,
        "cross_fitted_temperature_scaling": _temperature_payload(ce_ts),
    }
    if not candidate_predictions:
        return {
            "valid": True,
            "status": "BASELINE_READY",
            "protocol_id": PROTOCOL_ID,
            "stage": "proxy_a",
            "baseline": baseline,
            "candidates": [],
            "selected_variant": None,
        }

    candidates: list[dict[str, object]] = []
    seen_variants: set[str] = set()
    for path in candidate_predictions:
        candidate = validate_prediction_file(
            path,
            expected_split="val",
            split_csv=split_csv,
            expected_dataset="TCGA-ESCA",
            expected_protocol_id=PROTOCOL_ID,
            expected_fold=0,
            expected_seed=42,
        )
        if candidate.variant in seen_variants:
            raise CandidateEEvaluatorError(f"duplicate candidate variant in Proxy-A: {candidate.variant}")
        seen_variants.add(candidate.variant)
        _check_matched_pair(ce, candidate)
        raw_metrics = compute_metrics(candidate.labels, candidate.probabilities, candidate.predictions)
        candidate_ts = cross_fitted_temperature_scaling(candidate)
        deltas = _metric_deltas(ce_metrics, raw_metrics)
        immediate_kill = (
            deltas["auroc_delta"] < -0.02
            or deltas["auprc_delta"] < -0.02
            or (
                float(raw_metrics["nll"]) > float(ce_metrics["nll"])
                and float(raw_metrics["brier"]) > float(ce_metrics["brier"])
            )
        )
        hard_pass = (
            deltas["nll_relative_reduction"] >= 0.05
            and deltas["brier_relative_reduction"] >= 0.03
            and deltas["auroc_delta"] >= -0.01
            and deltas["auprc_delta"] >= -0.01
            and deltas["ece10_toplabel_delta"] <= 0.01
            and float(raw_metrics["nll"]) <= 1.05 * float(ce_ts.metrics["nll"])
            and float(raw_metrics["brier"]) <= 1.05 * float(ce_ts.metrics["brier"])
        )
        status = "PROXY_KILL" if immediate_kill else ("PROXY_PASS" if hard_pass else "INCONCLUSIVE")
        candidates.append(
            {
                "status": status,
                "run_id": candidate.run_id,
                "variant": candidate.variant,
                "raw_metrics": raw_metrics,
                "cross_fitted_temperature_scaling": _temperature_payload(candidate_ts),
                "deltas_vs_raw_ce": deltas,
                "raw_candidate_vs_ce_cross_fitted_ts": {
                    "nll_ratio": _finite_ratio(
                        float(raw_metrics["nll"]),
                        float(ce_ts.metrics["nll"]),
                        context="raw candidate / CE cross-fitted TS NLL",
                    ),
                    "brier_ratio": _finite_ratio(
                        float(raw_metrics["brier"]),
                        float(ce_ts.metrics["brier"]),
                        context="raw candidate / CE cross-fitted TS Brier",
                    ),
                },
            }
        )

    passing = [row for row in candidates if row["status"] == "PROXY_PASS"]
    selected = min(
        passing,
        key=lambda row: (
            float(row["raw_metrics"]["nll"]),
            float(row["raw_metrics"]["brier"]),
            VARIANT_FACTOR_COUNTS[str(row["variant"])],
            float(row["raw_metrics"]["ece10_toplabel"]),
            str(row["variant"]),
        ),
        default=None,
    )
    if selected is not None:
        status = "PROXY_PASS"
    elif all(row["status"] == "PROXY_KILL" for row in candidates):
        status = "PROXY_KILL"
    else:
        status = "INCONCLUSIVE"
    payload = {
        "valid": True,
        "status": status,
        "protocol_id": PROTOCOL_ID,
        "stage": "proxy_a",
        "baseline": baseline,
        "candidates": candidates,
        "selected_variant": None if selected is None else selected["variant"],
    }
    _ensure_finite_payload(payload, context="proxy_a")
    return payload


def evaluate_replication(
    ce_fold0_prediction: str | Path,
    candidate_fold0_prediction: str | Path,
    ce_fold1_prediction: str | Path,
    candidate_fold1_prediction: str | Path,
    *,
    split_csv_fold0: str | Path,
    split_csv_fold1: str | Path,
) -> dict[str, object]:
    """Evaluate Proxy-A plus the registered independent fold-1 replication gate."""
    proxy = evaluate_proxy_a(
        ce_fold0_prediction,
        [candidate_fold0_prediction],
        split_csv=split_csv_fold0,
    )
    if proxy["status"] != "PROXY_PASS":
        return {
            "valid": True,
            "status": proxy["status"],
            "protocol_id": PROTOCOL_ID,
            "stage": "proxy_replication",
            "proxy_a": proxy,
            "replication": None,
        }
    selected_variant = str(proxy["selected_variant"])
    ce0 = validate_prediction_file(
        ce_fold0_prediction, expected_split="val", split_csv=split_csv_fold0, expected_variant="CE"
    )
    candidate0 = validate_prediction_file(
        candidate_fold0_prediction,
        expected_split="val",
        split_csv=split_csv_fold0,
        expected_variant=selected_variant,
    )
    ce1 = validate_prediction_file(
        ce_fold1_prediction,
        expected_split="val",
        split_csv=split_csv_fold1,
        expected_dataset="TCGA-ESCA",
        expected_protocol_id=PROTOCOL_ID,
        expected_variant="CE",
        expected_fold=1,
        expected_seed=43,
    )
    candidate1 = validate_prediction_file(
        candidate_fold1_prediction,
        expected_split="val",
        split_csv=split_csv_fold1,
        expected_dataset="TCGA-ESCA",
        expected_protocol_id=PROTOCOL_ID,
        expected_variant=selected_variant,
        expected_fold=1,
        expected_seed=43,
    )
    _check_matched_pair(ce1, candidate1)
    ce1_metrics = compute_metrics(ce1.labels, ce1.probabilities, ce1.predictions)
    candidate1_metrics = compute_metrics(candidate1.labels, candidate1.probabilities, candidate1.predictions)
    fold1_deltas = _metric_deltas(ce1_metrics, candidate1_metrics)
    ce1_ts = cross_fitted_temperature_scaling(ce1)
    candidate1_ts = cross_fitted_temperature_scaling(candidate1)

    pooled_ce = _pooled_data([ce0, ce1], split="val")
    pooled_candidate = _pooled_data([candidate0, candidate1], split="val")
    ce_pooled_metrics = compute_metrics(
        pooled_ce.labels, pooled_ce.probabilities, pooled_ce.predictions
    )
    candidate_pooled_metrics = compute_metrics(
        pooled_candidate.labels, pooled_candidate.probabilities, pooled_candidate.predictions
    )
    pooled_deltas = _metric_deltas(ce_pooled_metrics, candidate_pooled_metrics)

    immediate_kill = (
        fold1_deltas["auroc_delta"] < -0.02
        or fold1_deltas["auprc_delta"] < -0.02
        or (
            float(candidate1_metrics["nll"]) > float(ce1_metrics["nll"])
            and float(candidate1_metrics["brier"]) > float(ce1_metrics["brier"])
        )
    )
    replication_pass = (
        fold1_deltas["nll_relative_reduction"] >= 0.02
        and fold1_deltas["brier_relative_reduction"] >= 0.02
        and fold1_deltas["auroc_delta"] >= -0.01
        and fold1_deltas["auprc_delta"] >= -0.01
        and pooled_deltas["nll_relative_reduction"] >= 0.05
        and pooled_deltas["brier_relative_reduction"] >= 0.03
        and pooled_deltas["auroc_delta"] >= -0.01
        and pooled_deltas["auprc_delta"] >= -0.01
    )
    status = "PROXY_KILL" if immediate_kill else ("PROXY_PASS" if replication_pass else "INCONCLUSIVE")
    payload = {
        "valid": True,
        "status": status,
        "protocol_id": PROTOCOL_ID,
        "stage": "proxy_replication",
        "selected_variant": selected_variant,
        "proxy_a": proxy,
        "replication": {
            "status": status,
            "fold1": {
                "ce_raw_metrics": ce1_metrics,
                "candidate_raw_metrics": candidate1_metrics,
                "deltas": fold1_deltas,
                "ce_cross_fitted_temperature_scaling": _temperature_payload(ce1_ts),
                "candidate_cross_fitted_temperature_scaling": _temperature_payload(candidate1_ts),
            },
            "pooled_fold0_fold1": {
                "ce_raw_metrics": ce_pooled_metrics,
                "candidate_raw_metrics": candidate_pooled_metrics,
                "deltas": pooled_deltas,
            },
        },
    }
    _ensure_finite_payload(payload, context="replication")
    return payload


def aggregate_prediction_files(
    paths: Sequence[str | Path],
    *,
    split_csvs: Sequence[str | Path] | None = None,
    expected_hashes: Sequence[Mapping[str, str] | None] | None = None,
    expected_dataset: str | None = None,
    expected_protocol_id: str | None = None,
    expected_variant: str | None = None,
) -> dict[str, object]:
    """Validate and aggregate exactly five full-confirmatory test folds."""
    if split_csvs is None:
        raise CandidateEEvaluatorError("full aggregate requires a split CSV for every fold")
    if len(split_csvs) != len(paths):
        raise CandidateEEvaluatorError("--split-csv count must match prediction file count")
    if expected_hashes is not None and len(expected_hashes) != len(paths):
        raise CandidateEEvaluatorError("expected_hashes count must match prediction file count")
    items = [
        validate_prediction_file(
            path,
            expected_split="test",
            split_csv=split_csvs[index],
            expected_hashes=None if expected_hashes is None else expected_hashes[index],
            expected_dataset=expected_dataset,
            expected_protocol_id=expected_protocol_id,
            expected_variant=expected_variant,
        )
        for index, path in enumerate(paths)
    ]
    if not items:
        raise CandidateEEvaluatorError("no prediction files supplied")
    folds = sorted(item.fold for item in items)
    if folds != [0, 1, 2, 3, 4]:
        raise CandidateEEvaluatorError(f"full aggregate requires folds exactly [0,1,2,3,4], found {folds}")
    for item in items:
        if item.seed != 42 + item.fold:
            raise CandidateEEvaluatorError("full aggregate violates seed policy 42 + fold")
    if len({item.dataset for item in items}) != 1:
        raise CandidateEEvaluatorError("aggregate contains multiple datasets")
    if len({item.protocol_id for item in items}) != 1:
        raise CandidateEEvaluatorError("aggregate contains multiple protocol IDs")
    if len({item.variant for item in items}) != 1:
        raise CandidateEEvaluatorError("aggregate contains mixed variants")
    if len({item.n_classes for item in items}) != 1:
        raise CandidateEEvaluatorError("aggregate contains multiple class counts")
    if len({item.hashes["checkpoint_sha256"] for item in items}) != len(items):
        raise CandidateEEvaluatorError(
            "full aggregate requires a distinct checkpoint_sha256 for every fold"
        )
    if len({item.hashes["split_sha256"] for item in items}) != len(items):
        raise CandidateEEvaluatorError(
            "full aggregate requires a distinct split_sha256 for every fold"
        )
    config_hashes_by_fold = [
        item.hashes["config_sha256"] for item in sorted(items, key=lambda value: value.fold)
    ]
    if len(set(config_hashes_by_fold)) not in (1, len(items)):
        raise CandidateEEvaluatorError(
            "full aggregate config hashes are inconsistent across folds"
        )
    dataset = items[0].dataset
    if dataset not in EXPECTED_OOF_COUNTS:
        raise CandidateEEvaluatorError(
            f"full aggregate has no frozen OOF count for dataset={dataset}; expected one of {sorted(EXPECTED_OOF_COUNTS)}"
        )
    ordered = sorted(items, key=lambda item: item.fold)
    pooled = _pooled_data(ordered, split="test")

    expected_oof: dict[str, tuple[str, int]] = {}
    for split_path in split_csvs:
        split_frame = read_split_file(Path(split_path))
        test_rows = split_frame.loc[
            split_frame["split"].astype(str).str.strip().str.lower() == "test"
        ]
        for row in test_rows.itertuples(index=False):
            slide_id = str(row.slide_id)
            value = (str(row.patient_id), int(row.label))
            if slide_id in expected_oof:
                raise CandidateEEvaluatorError(
                    f"split maps assign slide_id={slide_id} to test in multiple folds"
                )
            expected_oof[slide_id] = value
    observed_oof = {
        str(slide_id): (str(patient_id), int(label))
        for slide_id, patient_id, label in zip(
            pooled.slide_ids, pooled.patient_ids, pooled.labels, strict=True
        )
    }
    if observed_oof != expected_oof:
        missing = sorted(set(expected_oof).difference(observed_oof))
        extra = sorted(set(observed_oof).difference(expected_oof))
        raise CandidateEEvaluatorError(
            f"exact OOF membership/labels mismatch: missing={missing[:3]}, extra={extra[:3]}"
        )

    expected_count = EXPECTED_OOF_COUNTS[dataset]
    if len(expected_oof) != expected_count:
        raise CandidateEEvaluatorError(
            f"full aggregate OOF count mismatch for {dataset}: expected={expected_count}, observed={len(expected_oof)}"
        )

    fold_metrics: list[dict[str, object]] = []
    for item in ordered:
        fold_metrics.append(
            {
                "fold": item.fold,
                "run_id": item.run_id,
                "variant": item.variant,
                "rows": len(item.labels),
                **compute_metrics(item.labels, item.probabilities, item.predictions),
            }
        )
    metric_names = (
        "accuracy",
        "macro_f1",
        "ece10_toplabel",
        "ece10_classwise",
        "brier",
        "nll",
        "auroc",
        "auprc",
    )
    fold_summary = {
        metric: {
            "mean": float(np.mean([float(row[metric]) for row in fold_metrics])),
            "std_population_ddof0": float(
                np.std([float(row[metric]) for row in fold_metrics], ddof=0)
            ),
        }
        for metric in metric_names
    }
    payload = {
        "valid": True,
        "dataset": dataset,
        "protocol_id": items[0].protocol_id,
        "variant": items[0].variant,
        "folds": folds,
        "oof_rows": len(pooled.labels),
        "expected_oof_rows": expected_count,
        "fold_metrics": fold_metrics,
        "fold_summary": fold_summary,
        "pooled_metrics": compute_metrics(pooled.labels, pooled.probabilities, pooled.predictions),
        "selective_metrics": selective_metrics(pooled),
        "high_confidence_errors": high_confidence_errors(pooled),
    }
    _ensure_finite_payload(payload, context="aggregate")
    return payload


def _expected_hash_args(args: argparse.Namespace) -> dict[str, str] | None:
    supplied = {
        "checkpoint_sha256": getattr(args, "expected_checkpoint_sha256", None),
        "split_sha256": getattr(args, "expected_split_sha256", None),
        "config_sha256": getattr(args, "expected_config_sha256", None),
    }
    result = {key: value for key, value in supplied.items() if value is not None}
    return result or None


def _write_or_print(payload: Mapping[str, object], output: str | None) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if output:
        Path(output).write_text(text, encoding="utf-8")
    else:
        print(text, end="")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="validate one prediction file on CPU")
    validate.add_argument("prediction_csv")
    validate.add_argument("--split", choices=("val", "test"), default="val")
    validate.add_argument("--split-csv")
    validate.add_argument("--dataset")
    validate.add_argument("--protocol-id")
    validate.add_argument("--variant")
    validate.add_argument("--fold", type=int)
    validate.add_argument("--seed", type=int)
    validate.add_argument("--expected-checkpoint-sha256")
    validate.add_argument("--expected-split-sha256")
    validate.add_argument("--expected-config-sha256")
    validate.add_argument("--output")

    temperature = subparsers.add_parser(
        "temperature-scale", help="run deterministic validation-only cross-fitted TS on CPU"
    )
    temperature.add_argument("prediction_csv")
    temperature.add_argument("--split-csv", required=True)
    temperature.add_argument("--output")

    proxy = subparsers.add_parser("proxy-a", help="evaluate the registered Proxy-A gate on CPU")
    proxy.add_argument("--ce", required=True)
    proxy.add_argument("--candidate", action="append", default=[])
    proxy.add_argument("--split-csv", required=True)
    proxy.add_argument("--output")

    replication = subparsers.add_parser(
        "replication", help="evaluate Proxy-A and independent fold-1 replication on CPU"
    )
    replication.add_argument("--ce-fold0", required=True)
    replication.add_argument("--candidate-fold0", required=True)
    replication.add_argument("--ce-fold1", required=True)
    replication.add_argument("--candidate-fold1", required=True)
    replication.add_argument("--split-csv-fold0", required=True)
    replication.add_argument("--split-csv-fold1", required=True)
    replication.add_argument("--output")

    aggregate = subparsers.add_parser("aggregate", help="aggregate five full-confirmatory test folds")
    aggregate.add_argument("prediction_csv", nargs="+")
    aggregate.add_argument("--split-csv", action="append", required=True)
    aggregate.add_argument("--dataset")
    aggregate.add_argument("--protocol-id")
    aggregate.add_argument("--variant")
    aggregate.add_argument("--output")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "validate":
            data = validate_prediction_file(
                args.prediction_csv,
                expected_split=args.split,
                split_csv=args.split_csv,
                expected_hashes=_expected_hash_args(args),
                expected_dataset=args.dataset,
                expected_protocol_id=args.protocol_id,
                expected_variant=args.variant,
                expected_fold=args.fold,
                expected_seed=args.seed,
            )
            payload = validation_report(data)
        elif args.command == "temperature-scale":
            data = validate_prediction_file(
                args.prediction_csv,
                expected_split="val",
                split_csv=args.split_csv,
            )
            result = cross_fitted_temperature_scaling(data)
            payload = {
                "valid": True,
                "status": "BASELINE_READY" if data.variant == "CE" else "INCONCLUSIVE",
                "variant": data.variant,
                "raw_metrics": compute_metrics(data.labels, data.probabilities, data.predictions),
                "cross_fitted_temperature_scaling": _temperature_payload(result),
            }
        elif args.command == "proxy-a":
            payload = evaluate_proxy_a(args.ce, args.candidate, split_csv=args.split_csv)
        elif args.command == "replication":
            payload = evaluate_replication(
                args.ce_fold0,
                args.candidate_fold0,
                args.ce_fold1,
                args.candidate_fold1,
                split_csv_fold0=args.split_csv_fold0,
                split_csv_fold1=args.split_csv_fold1,
            )
        else:
            payload = aggregate_prediction_files(
                args.prediction_csv,
                split_csvs=args.split_csv,
                expected_dataset=args.dataset,
                expected_protocol_id=args.protocol_id,
                expected_variant=args.variant,
            )
        _write_or_print(payload, args.output)
        return 0
    except CandidateEEvaluatorError as exc:
        status = "PROXY_NAN" if "NaN" in str(exc) or "nonfinite" in str(exc) else "PROXY_FAIL"
        print(json.dumps({"valid": False, "status": status, "error": str(exc)}, indent=2))
        return 2
    except (ValueError, FloatingPointError, OverflowError) as exc:
        print(json.dumps({"valid": False, "status": "PROXY_NAN", "error": str(exc)}, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
