#!/usr/bin/env python3
"""Focused validation-only temperature scaling for ACMIL Direct TCGA-ESCA.

Uses the replay-verified ACMIL validation exports and historical test predictions
for the five Direct ESCA folds. This is still exploratory Candidate A evidence,
but it is the first end-to-end validation-fitted calibration run in the repo.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from candidate_a_core import (
    assert_temperature_invariants,
    base_metrics,
    fit_temperature,
    load_prediction_file,
    sha256_file,
    temperature_scale,
)

ROOT = Path("/home/minhtt/Gmmamba_ours")
OUTPUT_DIR = ROOT / "reports/analyses/candidate_a"
GENERATED = OUTPUT_DIR / "generated_predictions"
METHOD = "ACMIL"
DATASET = "TCGA-ESCA"
PROTOCOL_ID = "direct-root-esca156"
FOLDS = [0, 1, 2, 3, 4]


def run() -> dict:
    fold_rows = []
    for fold in FOLDS:
        val_path = GENERATED / f"{PROTOCOL_ID}-acmil-fold{fold}.validation.csv"
        test_path = ROOT / f"results/ACMIL/TCGA-ESCA/fold_{fold}/predictions.csv"
        validation = load_prediction_file(
            val_path,
            n_classes=2,
            expected_split="validation",
            allow_missing_split_column=False,
            strict_saved_predictions=True,
        )
        test = load_prediction_file(
            test_path,
            n_classes=2,
            expected_split="test",
            allow_missing_split_column=False,
            strict_saved_predictions=True,
        )

        temperature, success, validation_objective = fit_temperature(
            validation.labels,
            validation.probabilities,
        )
        scaled = temperature_scale(test.probabilities, temperature)
        assert_temperature_invariants(test.labels, test.probabilities, scaled, test.slide_ids)

        before = base_metrics(test.labels, test.probabilities)
        after = base_metrics(test.labels, scaled)
        validation_before = base_metrics(validation.labels, validation.probabilities)
        validation_after = base_metrics(validation.labels, temperature_scale(validation.probabilities, temperature))

        row = {
            "protocol_id": PROTOCOL_ID,
            "dataset": DATASET,
            "method": METHOD,
            "fold": fold,
            "temperature": temperature,
            "temperature_fit_success": int(success),
            "validation_objective": validation_objective,
            "validation_rows": len(validation.labels),
            "test_rows": len(test.labels),
            "validation_prediction_sha256": sha256_file(val_path),
            "test_prediction_sha256": sha256_file(test_path),
            "validation_before_nll": validation_before["nll"],
            "validation_after_nll": validation_after["nll"],
            "validation_before_ece10": validation_before["ece10_toplabel"],
            "validation_after_ece10": validation_after["ece10_toplabel"],
        }
        for name in ["auroc", "auprc", "accuracy", "macro_f1", "ece10_toplabel", "brier", "nll"]:
            row[f"test_before_{name}"] = before[name]
            row[f"test_after_{name}"] = after[name]
            row[f"test_delta_{name}"] = float(after[name]) - float(before[name])
        fold_rows.append(row)

    fold_df = pd.DataFrame(fold_rows)
    aggregate = {
        "protocol_id": PROTOCOL_ID,
        "dataset": DATASET,
        "method": METHOD,
        "n_folds": len(fold_df),
        "temperature_mean": float(fold_df["temperature"].mean()),
        "temperature_std_pop": float(fold_df["temperature"].std(ddof=0)),
    }
    for name in ["auroc", "auprc", "accuracy", "macro_f1", "ece10_toplabel", "brier", "nll"]:
        aggregate[f"test_before_{name}_mean"] = float(fold_df[f"test_before_{name}"].mean())
        aggregate[f"test_after_{name}_mean"] = float(fold_df[f"test_after_{name}"].mean())
        aggregate[f"test_delta_{name}_mean"] = float(fold_df[f"test_delta_{name}"].mean())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fold_path = OUTPUT_DIR / "acmil_esca_temperature_scaling_fold.tsv"
    aggregate_path = OUTPUT_DIR / "acmil_esca_temperature_scaling_aggregate.tsv"
    report_path = OUTPUT_DIR / "acmil_esca_temperature_scaling_report.md"

    fold_df.to_csv(fold_path, sep="\t", index=False)
    pd.DataFrame([aggregate]).to_csv(aggregate_path, sep="\t", index=False)

    report_lines = [
        "# ACMIL Direct ESCA Validation-Only Temperature Scaling",
        "",
        "Status: exploratory Candidate A calibration run",
        "",
        "This report uses replay-verified ACMIL validation exports for Direct TCGA-ESCA folds 0-4 and applies a scalar temperature fitted on each fold's validation predictions to the matching historical test predictions.",
        "",
        f"- Fold table: `{fold_path}`",
        f"- Aggregate table: `{aggregate_path}`",
        "",
        "## Aggregate means",
        "",
        f"- Temperature mean: {aggregate['temperature_mean']:.6f}",
        f"- Test ECE10 mean before: {aggregate['test_before_ece10_toplabel_mean']:.6f}",
        f"- Test ECE10 mean after: {aggregate['test_after_ece10_toplabel_mean']:.6f}",
        f"- Test Brier mean before: {aggregate['test_before_brier_mean']:.6f}",
        f"- Test Brier mean after: {aggregate['test_after_brier_mean']:.6f}",
        f"- Test NLL mean before: {aggregate['test_before_nll_mean']:.6f}",
        f"- Test NLL mean after: {aggregate['test_after_nll_mean']:.6f}",
        "",
        "AUROC/AUPRC and hard predictions are asserted invariant by construction and verified for every fold.",
        "",
    ]
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    return {
        "fold_path": str(fold_path),
        "aggregate_path": str(aggregate_path),
        "report_path": str(report_path),
        "temperature_mean": aggregate["temperature_mean"],
        "ece_before_mean": aggregate["test_before_ece10_toplabel_mean"],
        "ece_after_mean": aggregate["test_after_ece10_toplabel_mean"],
        "brier_before_mean": aggregate["test_before_brier_mean"],
        "brier_after_mean": aggregate["test_after_brier_mean"],
        "nll_before_mean": aggregate["test_before_nll_mean"],
        "nll_after_mean": aggregate["test_after_nll_mean"],
    }


def main() -> None:
    result = run()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
