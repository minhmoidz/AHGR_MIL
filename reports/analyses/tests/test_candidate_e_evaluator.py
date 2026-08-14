from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path("/home/minhtt/Gmmamba_ours")
ANALYSES = ROOT / "reports/analyses"
if str(ANALYSES) not in sys.path:
    sys.path.insert(0, str(ANALYSES))

from candidate_e_evaluator import (  # noqa: E402
    CandidateEEvaluatorError,
    aggregate_prediction_files,
    compute_metrics,
    cross_fitted_temperature_scaling,
    evaluate_proxy_a,
    evaluate_replication,
    main,
    sha256_file,
    validate_prediction_file,
)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prediction_frame(
    *,
    n: int = 8,
    n_classes: int = 2,
    fold: int = 0,
    split: str = "val",
    dataset: str = "TCGA-ESCA",
    variant: str = "CE",
    id_offset: int = 0,
    positive_scores: np.ndarray | None = None,
) -> pd.DataFrame:
    labels = np.arange(n) % n_classes
    if positive_scores is not None:
        if n_classes != 2 or len(positive_scores) != n:
            raise ValueError("positive_scores require binary predictions of matching length")
        probabilities = np.column_stack([1.0 - positive_scores, positive_scores])
        logits = np.log(probabilities)
    else:
        logits = np.full((n, n_classes), -1.0)
        logits[np.arange(n), labels] = 1.5
        shifted = logits - logits.max(axis=1, keepdims=True)
        probabilities = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    frame = pd.DataFrame(
        {
            "run_id": f"run-{variant}-fold-{fold}",
            "dataset": dataset,
            "protocol_id": "TRC-CAL-E-001",
            "variant": variant,
            "fold": fold,
            "seed": 42 + fold,
            "split": split,
            "slide_id": [f"slide-{id_offset + index}" for index in range(n)],
            "patient_id": [f"patient-{id_offset + index}" for index in range(n)],
            "label": labels,
            "pred": probabilities.argmax(axis=1),
            "checkpoint_sha256": digest(f"checkpoint-{variant}-{fold}-{id_offset}"),
            "split_sha256": digest(f"split-{fold}-{id_offset}"),
            "config_sha256": digest(f"config-{variant}-{fold}-{id_offset}"),
        }
    )
    for index in range(n_classes):
        frame[f"logit_{index}"] = logits[:, index]
        frame[f"prob_{index}"] = probabilities[:, index]
    return frame


def write_csv(tmp_path: Path, frame: pd.DataFrame, name: str) -> Path:
    path = tmp_path / name
    frame.to_csv(path, index=False)
    return path


def split_frame_for(predictions: pd.DataFrame) -> pd.DataFrame:
    expected = predictions[["slide_id", "patient_id", "label", "split"]].copy()
    extra = pd.DataFrame(
        {
            "slide_id": ["train-slide", "test-slide"],
            "patient_id": ["train-patient", "test-patient"],
            "label": [0, 1],
            "split": ["train", "test"],
        }
    )
    return pd.concat([expected, extra], ignore_index=True)


def write_bound_prediction(
    tmp_path: Path,
    frame: pd.DataFrame,
    split_frame: pd.DataFrame,
    *,
    stem: str,
) -> tuple[Path, Path]:
    split_path = write_csv(tmp_path, split_frame, f"{stem}_split.csv")
    frame = frame.copy()
    frame["split_sha256"] = sha256_file(split_path)
    prediction_path = write_csv(tmp_path, frame, f"{stem}_pred.csv")
    return prediction_path, split_path


def rewrite_probabilities(path: Path, positive_scores: np.ndarray) -> None:
    frame = pd.read_csv(path)
    probabilities = np.column_stack([1.0 - positive_scores, positive_scores])
    logits = np.log(probabilities)
    frame[["logit_0", "logit_1"]] = logits
    frame[["prob_0", "prob_1"]] = probabilities
    frame["pred"] = probabilities.argmax(axis=1)
    frame.to_csv(path, index=False)


def proxy_scores(n: int, *, candidate: bool) -> np.ndarray:
    labels = np.arange(n) % 2
    scores = np.where(labels == 1, 0.90, 0.10).astype(float)
    error_indices = np.array([0, 1, 10, 11])
    if candidate:
        scores = np.where(labels == 1, 0.95, 0.05).astype(float)
        scores[error_indices[labels[error_indices] == 0]] = 0.55
        scores[error_indices[labels[error_indices] == 1]] = 0.45
    else:
        scores[error_indices[labels[error_indices] == 0]] = 0.99
        scores[error_indices[labels[error_indices] == 1]] = 0.01
    return scores


def make_proxy_pair(
    tmp_path: Path,
    *,
    fold: int,
    id_offset: int,
    candidate_variant: str = "LS",
) -> tuple[Path, Path, Path]:
    n = 40
    ce = prediction_frame(
        n=n,
        fold=fold,
        variant="CE",
        id_offset=id_offset,
        positive_scores=proxy_scores(n, candidate=False),
    )
    candidate = prediction_frame(
        n=n,
        fold=fold,
        variant=candidate_variant,
        id_offset=id_offset,
        positive_scores=proxy_scores(n, candidate=True),
    )
    split = split_frame_for(ce)
    split_path = write_csv(tmp_path, split, f"proxy_fold{fold}_split.csv")
    split_hash = sha256_file(split_path)
    ce["split_sha256"] = split_hash
    candidate["split_sha256"] = split_hash
    ce_path = write_csv(tmp_path, ce, f"ce_fold{fold}.csv")
    candidate_path = write_csv(tmp_path, candidate, f"{candidate_variant}_fold{fold}.csv")
    return ce_path, candidate_path, split_path


def test_positive_binary_fixture_and_metrics(tmp_path: Path) -> None:
    frame = prediction_frame()
    path, split_path = write_bound_prediction(
        tmp_path, frame, split_frame_for(frame), stem="binary"
    )
    data = validate_prediction_file(
        path,
        expected_split="val",
        split_csv=split_path,
        expected_dataset="TCGA-ESCA",
        expected_protocol_id="TRC-CAL-E-001",
        expected_variant="CE",
        expected_fold=0,
        expected_seed=42,
    )
    metrics = compute_metrics(data.labels, data.probabilities, data.predictions)
    assert data.n_classes == 2
    assert data.variant == "CE"
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["auroc"] == pytest.approx(1.0)


def test_positive_multiclass_fixture(tmp_path: Path) -> None:
    frame = prediction_frame(n=9, n_classes=3)
    data = validate_prediction_file(
        write_csv(tmp_path, frame, "multiclass.csv"), expected_split="val"
    )
    assert compute_metrics(data.labels, data.probabilities)["auroc"] == pytest.approx(1.0)


def test_variant_is_mandatory_and_one_arm_only(tmp_path: Path) -> None:
    missing = prediction_frame().drop(columns=["variant"])
    with pytest.raises(CandidateEEvaluatorError, match="missing required columns.*variant"):
        validate_prediction_file(write_csv(tmp_path, missing, "missing.csv"), expected_split="val")

    mixed = prediction_frame()
    mixed.loc[1, "variant"] = "LS"
    with pytest.raises(CandidateEEvaluatorError, match="variant contains multiple values"):
        validate_prediction_file(write_csv(tmp_path, mixed, "mixed.csv"), expected_split="val")


@pytest.mark.parametrize("alias", ["prob", "probability", "probs"])
def test_rejects_probability_aliases(tmp_path: Path, alias: str) -> None:
    frame = prediction_frame()
    frame[alias] = frame["prob_1"]
    with pytest.raises(CandidateEEvaluatorError, match="forbidden probability alias"):
        validate_prediction_file(write_csv(tmp_path, frame, "alias.csv"), expected_split="val")


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda frame: frame.drop(columns=["logit_1"]), "class counts disagree"),
        (lambda frame: frame.rename(columns={"prob_1": "prob_2"}), "contiguous"),
        (lambda frame: frame.rename(columns={"prob_1": "prob_extra"}), "malformed"),
    ],
)
def test_rejects_bad_logit_probability_schema(tmp_path: Path, mutation, message: str) -> None:
    with pytest.raises(CandidateEEvaluatorError, match=message):
        validate_prediction_file(
            write_csv(tmp_path, mutation(prediction_frame()), "bad_schema.csv"),
            expected_split="val",
        )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_rejects_nan_and_inf(tmp_path: Path, value: float) -> None:
    frame = prediction_frame()
    frame.loc[0, "logit_0"] = value
    with pytest.raises(CandidateEEvaluatorError, match="missing|NaN or Inf"):
        validate_prediction_file(write_csv(tmp_path, frame, "nonfinite.csv"), expected_split="val")


def test_compute_metrics_fails_closed_on_nonfinite() -> None:
    with pytest.raises(CandidateEEvaluatorError, match="NaN or Inf"):
        compute_metrics(np.array([0, 1]), np.array([[1.0, 0.0], [np.nan, np.nan]]))


def test_rejects_probability_and_prediction_inconsistency(tmp_path: Path) -> None:
    frame = prediction_frame()
    frame.loc[0, ["prob_0", "prob_1"]] = [0.4, 0.4]
    with pytest.raises(CandidateEEvaluatorError, match="sum to one"):
        validate_prediction_file(write_csv(tmp_path, frame, "sum.csv"), expected_split="val")

    frame = prediction_frame()
    frame.loc[0, ["prob_0", "prob_1"]] = [0.6, 0.4]
    with pytest.raises(CandidateEEvaluatorError, match=r"softmax\(logits\)"):
        validate_prediction_file(write_csv(tmp_path, frame, "softmax.csv"), expected_split="val")

    frame = prediction_frame(n=2)
    frame.loc[0, ["logit_0", "logit_1", "prob_0", "prob_1"]] = [0.0, 0.0, 0.5, 0.5]
    frame.loc[0, "pred"] = 1
    with pytest.raises(CandidateEEvaluatorError, match="argmax"):
        validate_prediction_file(write_csv(tmp_path, frame, "argmax.csv"), expected_split="val")


def test_rejects_protocol_seed_and_hash_policy(tmp_path: Path) -> None:
    frame = prediction_frame()
    frame["protocol_id"] = "wrong"
    with pytest.raises(CandidateEEvaluatorError, match="protocol mismatch"):
        validate_prediction_file(write_csv(tmp_path, frame, "protocol.csv"), expected_split="val")

    frame = prediction_frame(fold=1)
    frame["seed"] = 42
    with pytest.raises(CandidateEEvaluatorError, match="seed policy mismatch"):
        validate_prediction_file(write_csv(tmp_path, frame, "seed.csv"), expected_split="val")

    frame = prediction_frame()
    path, split_path = write_bound_prediction(
        tmp_path, frame, split_frame_for(frame), stem="hash"
    )
    altered = split_frame_for(frame)
    altered.loc[len(altered)] = ["new-train", "new-patient", 0, "train"]
    altered.to_csv(split_path, index=False)
    with pytest.raises(CandidateEEvaluatorError, match="hash mismatch for split_sha256"):
        validate_prediction_file(path, expected_split="val", split_csv=split_path)


def test_rejects_split_membership_labels_and_patient_overlap(tmp_path: Path) -> None:
    frame = prediction_frame()
    split = split_frame_for(frame)
    split.loc[0, "slide_id"] = "fabricated"
    path, split_path = write_bound_prediction(tmp_path, frame, split, stem="membership")
    with pytest.raises(CandidateEEvaluatorError, match="membership mismatch"):
        validate_prediction_file(path, expected_split="val", split_csv=split_path)

    split = split_frame_for(frame)
    split.loc[0, "label"] = 1 - int(split.loc[0, "label"])
    path, split_path = write_bound_prediction(tmp_path, frame, split, stem="labels")
    with pytest.raises(CandidateEEvaluatorError, match="split labels"):
        validate_prediction_file(path, expected_split="val", split_csv=split_path)

    split = split_frame_for(frame)
    split.loc[split["split"] == "test", "patient_id"] = frame.loc[0, "patient_id"]
    path, split_path = write_bound_prediction(tmp_path, frame, split, stem="overlap")
    with pytest.raises(CandidateEEvaluatorError, match="val/test patient overlap"):
        validate_prediction_file(path, expected_split="val", split_csv=split_path)


def test_cross_fitted_temperature_scaling_is_deterministic_and_out_of_sample(tmp_path: Path) -> None:
    ce_path, _, split_path = make_proxy_pair(tmp_path, fold=0, id_offset=0)
    data = validate_prediction_file(ce_path, expected_split="val", split_csv=split_path)
    first = cross_fitted_temperature_scaling(data)
    second = cross_fitted_temperature_scaling(data)
    assert first.temperatures == pytest.approx(second.temperatures)
    assert first.probabilities == pytest.approx(second.probabilities)
    assert set(first.holdout_folds) == set(range(len(first.temperatures)))
    assert np.isfinite(first.probabilities).all()
    assert first.metrics["nll"] < compute_metrics(data.labels, data.probabilities)["nll"]


def test_proxy_a_baseline_ready_and_pass(tmp_path: Path) -> None:
    ce_path, candidate_path, split_path = make_proxy_pair(tmp_path, fold=0, id_offset=0)
    baseline = evaluate_proxy_a(ce_path, [], split_csv=split_path)
    assert baseline["status"] == "BASELINE_READY"

    report = evaluate_proxy_a(ce_path, [candidate_path], split_csv=split_path)
    assert report["status"] == "PROXY_PASS"
    assert report["selected_variant"] == "LS"
    assert report["baseline"]["status"] == "BASELINE_READY"
    assert report["candidates"][0]["status"] == "PROXY_PASS"


def test_proxy_a_kill_and_inconclusive(tmp_path: Path) -> None:
    ce_path, candidate_path, split_path = make_proxy_pair(tmp_path, fold=0, id_offset=0)
    killed_scores = 1.0 - proxy_scores(40, candidate=False)
    rewrite_probabilities(candidate_path, killed_scores)
    killed = evaluate_proxy_a(ce_path, [candidate_path], split_csv=split_path)
    assert killed["status"] == "PROXY_KILL"

    _, candidate_path, _ = make_proxy_pair(
        tmp_path, fold=0, id_offset=0, candidate_variant="ENT"
    )
    ce_frame = pd.read_csv(ce_path)
    rewrite_probabilities(candidate_path, ce_frame["prob_1"].to_numpy())
    inconclusive = evaluate_proxy_a(ce_path, [candidate_path], split_csv=split_path)
    assert inconclusive["status"] == "INCONCLUSIVE"


def test_replication_passes_only_with_proxy_and_fold1(tmp_path: Path) -> None:
    ce0, candidate0, split0 = make_proxy_pair(tmp_path, fold=0, id_offset=0)
    ce1, candidate1, split1 = make_proxy_pair(tmp_path, fold=1, id_offset=100)
    report = evaluate_replication(
        ce0,
        candidate0,
        ce1,
        candidate1,
        split_csv_fold0=split0,
        split_csv_fold1=split1,
    )
    assert report["status"] == "PROXY_PASS"
    assert report["selected_variant"] == "LS"
    assert report["replication"]["fold1"]["deltas"]["nll_relative_reduction"] >= 0.02
    assert report["replication"]["pooled_fold0_fold1"]["deltas"][
        "brier_relative_reduction"
    ] >= 0.03


def make_full_fold_files(
    tmp_path: Path,
    counts: list[int],
    *,
    variants: list[str] | None = None,
) -> tuple[list[Path], list[Path]]:
    paths: list[Path] = []
    split_paths: list[Path] = []
    offset = 0
    variants = variants or ["LS"] * len(counts)
    for fold, (count, variant) in enumerate(zip(counts, variants, strict=True)):
        frame = prediction_frame(
            n=count,
            fold=fold,
            split="test",
            dataset="TCGA-ESCA",
            variant=variant,
            id_offset=offset,
        )
        split = frame[["slide_id", "patient_id", "label", "split"]].copy()
        path, split_path = write_bound_prediction(tmp_path, frame, split, stem=f"fold_{fold}")
        paths.append(path)
        split_paths.append(split_path)
        offset += count
    return paths, split_paths


def test_full_aggregate_requires_all_split_maps_and_folds(tmp_path: Path) -> None:
    paths, split_paths = make_full_fold_files(tmp_path, [31, 31, 31, 31])
    with pytest.raises(CandidateEEvaluatorError, match="requires a split CSV"):
        aggregate_prediction_files(paths)
    with pytest.raises(CandidateEEvaluatorError, match="folds exactly"):
        aggregate_prediction_files(paths, split_csvs=split_paths)


def test_full_aggregate_rejects_mixed_variant_and_fabricated_ids(tmp_path: Path) -> None:
    paths, split_paths = make_full_fold_files(
        tmp_path, [32, 31, 31, 31, 31], variants=["LS", "LS", "ENT", "LS", "LS"]
    )
    with pytest.raises(CandidateEEvaluatorError, match="mixed variants"):
        aggregate_prediction_files(paths, split_csvs=split_paths)

    paths, split_paths = make_full_fold_files(tmp_path, [32, 31, 31, 31, 31])
    frame = pd.read_csv(paths[0])
    frame.loc[0, "slide_id"] = "fabricated-slide"
    frame.to_csv(paths[0], index=False)
    with pytest.raises(CandidateEEvaluatorError, match="membership mismatch"):
        aggregate_prediction_files(paths, split_csvs=split_paths)


def test_full_aggregate_rejects_wrong_oof_count_and_reused_hashes(tmp_path: Path) -> None:
    paths, split_paths = make_full_fold_files(tmp_path, [31, 31, 31, 31, 31])
    with pytest.raises(CandidateEEvaluatorError, match="OOF count mismatch"):
        aggregate_prediction_files(paths, split_csvs=split_paths)

    paths, split_paths = make_full_fold_files(tmp_path, [32, 31, 31, 31, 31])
    first = pd.read_csv(paths[0])
    second = pd.read_csv(paths[1])
    second["checkpoint_sha256"] = first.loc[0, "checkpoint_sha256"]
    second.to_csv(paths[1], index=False)
    with pytest.raises(CandidateEEvaluatorError, match="distinct checkpoint_sha256"):
        aggregate_prediction_files(paths, split_csvs=split_paths)


def test_full_aggregate_metric_replay_and_population_std(tmp_path: Path) -> None:
    paths, split_paths = make_full_fold_files(tmp_path, [32, 31, 31, 31, 31])
    for fold, path in enumerate(paths):
        frame = pd.read_csv(path)
        for row in range(fold):
            label = int(frame.loc[row, "label"])
            wrong = 1 - label
            frame.loc[row, ["logit_0", "logit_1"]] = [-1.0, -1.0]
            frame.loc[row, f"logit_{wrong}"] = 1.5
            logits = frame.loc[row, ["logit_0", "logit_1"]].to_numpy(dtype=float)
            probabilities = np.exp(logits - logits.max())
            probabilities /= probabilities.sum()
            frame.loc[row, ["prob_0", "prob_1"]] = probabilities
            frame.loc[row, "pred"] = wrong
        frame.to_csv(path, index=False)

    report = aggregate_prediction_files(paths, split_csvs=split_paths)
    assert report["oof_rows"] == 156
    assert report["variant"] == "LS"
    accuracies = np.array([row["accuracy"] for row in report["fold_metrics"]], dtype=float)
    assert report["fold_summary"]["accuracy"]["mean"] == pytest.approx(accuracies.mean())
    assert report["fold_summary"]["accuracy"]["std_population_ddof0"] == pytest.approx(
        accuracies.std(ddof=0)
    )
    pooled = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    replay = compute_metrics(
        pooled["label"].to_numpy(dtype=int),
        pooled[["prob_0", "prob_1"]].to_numpy(dtype=float),
        pooled["pred"].to_numpy(dtype=int),
    )
    assert report["pooled_metrics"]["nll"] == pytest.approx(replay["nll"])
    assert report["pooled_metrics"]["brier"] == pytest.approx(replay["brier"])


def test_cpu_cli_proxy_command_and_fail_status(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ce_path, candidate_path, split_path = make_proxy_pair(tmp_path, fold=0, id_offset=0)
    exit_code = main(
        [
            "proxy-a",
            "--ce",
            str(ce_path),
            "--candidate",
            str(candidate_path),
            "--split-csv",
            str(split_path),
        ]
    )
    assert exit_code == 0
    assert json.loads(capsys.readouterr().out)["status"] == "PROXY_PASS"

    bad = pd.read_csv(candidate_path).drop(columns=["variant"])
    bad_path = write_csv(tmp_path, bad, "bad_cli.csv")
    exit_code = main(
        [
            "proxy-a",
            "--ce",
            str(ce_path),
            "--candidate",
            str(bad_path),
            "--split-csv",
            str(split_path),
        ]
    )
    assert exit_code == 2
    assert json.loads(capsys.readouterr().out)["status"] == "PROXY_FAIL"
