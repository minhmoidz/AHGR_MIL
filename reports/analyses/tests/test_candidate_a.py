from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path("/home/minhtt/Gmmamba_ours")
if str(ROOT / "reports/analyses") not in sys.path:
    sys.path.insert(0, str(ROOT / "reports/analyses"))

from candidate_a_core import (  # noqa: E402
    CandidateAError,
    PREDECLARED_COVERAGES,
    align_predictions,
    aurc,
    brier_score,
    canonical_probabilities,
    confidence_scores,
    deterministic_order,
    expected_calibration_error,
    fit_temperature,
    load_prediction_file,
    ranking_equivalent,
    select_at_coverage,
    temperature_scale,
    assert_temperature_invariants,
)


def test_binary_aliases_must_agree() -> None:
    frame = pd.DataFrame(
        {
            "slide_id": ["a", "b"],
            "label": [0, 1],
            "prob": [0.2, 0.8],
            "probability": [0.2, 0.8],
            "prob_1": [0.2, 0.8],
        }
    )
    probs = canonical_probabilities(frame, 2)
    assert np.allclose(probs[:, 1], np.array([0.2, 0.8]))


def test_binary_alias_conflict_fails() -> None:
    frame = pd.DataFrame(
        {
            "slide_id": ["a"],
            "label": [1],
            "prob": [0.8],
            "probability": [0.7],
        }
    )
    with pytest.raises(CandidateAError):
        canonical_probabilities(frame, 2)


def test_multiclass_requires_contiguous_probability_columns() -> None:
    frame = pd.DataFrame(
        {
            "slide_id": ["a"],
            "label": [0],
            "prob_0": [0.6],
            "prob_2": [0.4],
        }
    )
    with pytest.raises(CandidateAError):
        canonical_probabilities(frame, 3)


def test_brier_uses_binary_positive_class_convention() -> None:
    labels = np.array([0, 1])
    probabilities = np.array([[0.8, 0.2], [0.3, 0.7]])
    expected = ((0.2 - 0) ** 2 + (0.7 - 1) ** 2) / 2
    assert brier_score(labels, probabilities) == pytest.approx(expected)


def test_toplabel_ece_known_case() -> None:
    labels = np.array([1, 1])
    probabilities = np.array([[0.4, 0.6], [0.4, 0.6]])
    predictions = np.array([1, 1])
    ece = expected_calibration_error(labels, predictions, probabilities, n_bins=10)
    assert ece == pytest.approx(0.4)


def test_deterministic_tie_break_uses_slide_id() -> None:
    scores = np.array([0.9, 0.9, 0.7])
    slide_ids = np.array(["b", "a", "c"])
    order = deterministic_order(scores, slide_ids)
    assert order.tolist() == [1, 0, 2]


def test_binary_selectors_are_ranking_equivalent() -> None:
    probabilities = np.array(
        [
            [0.95, 0.05],
            [0.75, 0.25],
            [0.45, 0.55],
            [0.1, 0.9],
        ]
    )
    slide_ids = np.array(["a", "b", "c", "d"])
    scores = confidence_scores(probabilities)
    assert ranking_equivalent(scores["msp"], scores["margin"], slide_ids)
    assert ranking_equivalent(scores["msp"], scores["neg_entropy"], slide_ids)


def test_select_at_coverage_reports_tie_cut() -> None:
    scores = np.array([0.9, 0.8, 0.8, 0.1])
    slide_ids = np.array(["a", "b", "c", "d"])
    selection = select_at_coverage(scores, slide_ids, 0.5)
    assert selection.n_retained == 2
    assert selection.cuts_tie == 1
    assert selection.cutoff_tie_count == 2


def test_aurc_is_zero_for_perfect_ranking() -> None:
    labels = np.array([1, 1, 0, 0])
    probabilities = np.array(
        [
            [0.01, 0.99],
            [0.02, 0.98],
            [0.99, 0.01],
            [0.98, 0.02],
        ]
    )
    scores = confidence_scores(probabilities)["msp"]
    slide_ids = np.array(["a", "b", "c", "d"])
    assert aurc(labels, probabilities, scores, slide_ids) == pytest.approx(0.0)


def test_temperature_scaling_preserves_predictions_and_rankings() -> None:
    labels = np.array([0, 1, 0, 1])
    probabilities = np.array(
        [
            [0.8, 0.2],
            [0.3, 0.7],
            [0.6, 0.4],
            [0.2, 0.8],
        ]
    )
    scaled = temperature_scale(probabilities, 1.7)
    slide_ids = np.array(["a", "b", "c", "d"])
    assert_temperature_invariants(labels, probabilities, scaled, slide_ids)


def test_fit_temperature_returns_positive_value() -> None:
    labels = np.array([0, 1, 0, 1])
    probabilities = np.array(
        [
            [0.8, 0.2],
            [0.2, 0.8],
            [0.7, 0.3],
            [0.1, 0.9],
        ]
    )
    temperature, success, objective = fit_temperature(labels, probabilities)
    assert success is True
    assert temperature > 0
    assert objective >= 0


def test_load_prediction_file_detects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "slide_id": ["x", "x"],
            "label": [0, 1],
            "prob": [0.2, 0.8],
            "pred": [0, 1],
            "split": ["test", "test"],
        }
    ).to_csv(path, index=False)
    with pytest.raises(CandidateAError):
        load_prediction_file(path, n_classes=2, expected_split="test")


def test_align_predictions_requires_same_slide_set() -> None:
    from candidate_a_core import PredictionData

    first = PredictionData(
        path=Path("first"),
        frame=pd.DataFrame({"slide_id": ["a"], "label": [0]}),
        slide_ids=np.array(["a"]),
        labels=np.array([0]),
        predictions=np.array([0]),
        probabilities=np.array([[0.9, 0.1]]),
        n_classes=2,
    )
    second = PredictionData(
        path=Path("second"),
        frame=pd.DataFrame({"slide_id": ["b"], "label": [0]}),
        slide_ids=np.array(["b"]),
        labels=np.array([0]),
        predictions=np.array([0]),
        probabilities=np.array([[0.9, 0.1]]),
        n_classes=2,
    )
    with pytest.raises(CandidateAError):
        align_predictions(first, second)


def test_coverages_are_predeclared_expected_values() -> None:
    assert PREDECLARED_COVERAGES == (0.70, 0.80, 0.90, 0.95)
