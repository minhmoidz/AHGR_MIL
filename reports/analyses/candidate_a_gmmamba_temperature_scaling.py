#!/usr/bin/env python3
"""Focused validation-only temperature scaling for Ours-GMMamba and GMMamba baseline on Direct TCGA-ESCA and TCGA-Lung."""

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

TARGETS = [
    {
        "method_name": "Ours-GMMamba",
        "dataset": "TCGA-ESCA",
        "protocol_id": "direct-root-esca156",
        "artifact_prefix": "direct-root-esca156-gmmamba",
        "test_path_fmt": "results/Ours-GMMamba/TCGA-ESCA/fold_{fold}/v_temp2_cga_ls_cls/predictions.csv",
        "out_prefix": "ours_gmmamba_esca",
    },
    {
        "method_name": "GMMamba",
        "dataset": "TCGA-ESCA",
        "protocol_id": "direct-root-esca156",
        "artifact_prefix": "direct-root-esca156-gmmamba",
        "test_path_fmt": "results/GMMamba/TCGA-ESCA/fold_{fold}/predictions.csv",
        "out_prefix": "gmmamba_esca",
    },
    {
        "method_name": "Ours-GMMamba",
        "dataset": "TCGA-Lung",
        "protocol_id": "direct-root-lung647",
        "artifact_prefix": "direct-root-lung647-gmmamba",
        "test_path_fmt": "results/Ours-GMMamba/TCGA-Lung/fold_{fold}/v_temp2_cga_ls_cls/predictions.csv",
        "out_prefix": "ours_gmmamba_lung",
    },
    {
        "method_name": "GMMamba",
        "dataset": "TCGA-Lung",
        "protocol_id": "direct-root-lung647",
        "artifact_prefix": "direct-root-lung647-gmmamba",
        "test_path_fmt": "results/GMMamba/TCGA-Lung/fold_{fold}/predictions.csv",
        "out_prefix": "gmmamba_lung",
    },
]

FOLDS = [0, 1, 2, 3, 4]


def run_target(target: dict) -> dict:
    fold_rows = []
    all_test_labels = []
    all_test_probs_before = []
    all_test_probs_after = []

    for fold in FOLDS:
        val_path = GENERATED / f"{target['artifact_prefix']}-fold{fold}.validation.csv"
        test_path = ROOT / target['test_path_fmt'].format(fold=fold)

        if not val_path.exists() or not test_path.exists():
            print(f"  [SKIP] missing files for fold {fold}: {val_path} or {test_path}")
            continue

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
        val_before = base_metrics(validation.labels, validation.probabilities)
        val_after = base_metrics(validation.labels, temperature_scale(validation.probabilities, temperature))

        fold_rows.append(
            {
                "method": target["method_name"],
                "dataset": target["dataset"],
                "protocol_id": target["protocol_id"],
                "fold": fold,
                "temperature": temperature,
                "fit_success": success,
                "val_nll_before": val_before["nll"],
                "val_nll_after": val_after["nll"],
                "val_ece10_before": val_before["ece10_toplabel"],
                "val_ece10_after": val_after["ece10_toplabel"],
                "test_nll_before": before["nll"],
                "test_nll_after": after["nll"],
                "test_ece10_before": before["ece10_toplabel"],
                "test_ece10_after": after["ece10_toplabel"],
                "test_brier_before": before["brier"],
                "test_brier_after": after["brier"],
                "test_auroc": after["auroc"],
                "test_auprc": after["auprc"],
                "test_accuracy": after["accuracy"],
                "test_macro_f1": after["macro_f1"],
                "val_path": str(val_path),
                "val_sha256": sha256_file(val_path),
                "test_path": str(test_path),
                "test_sha256": sha256_file(test_path),
            }
        )
        all_test_labels.append(test.labels)
        all_test_probs_before.append(test.probabilities)
        all_test_probs_after.append(scaled)

    if not fold_rows:
        return {}

    fold_df = pd.DataFrame(fold_rows)
    import numpy as np
    cat_labels = np.concatenate(all_test_labels)
    cat_before = np.vstack(all_test_probs_before)
    cat_after = np.vstack(all_test_probs_after)

    pooled_before = base_metrics(cat_labels, cat_before)
    pooled_after = base_metrics(cat_labels, cat_after)

    agg_row = {
        "method": target["method_name"],
        "dataset": target["dataset"],
        "protocol_id": target["protocol_id"],
        "n_folds": len(fold_rows),
        "mean_temperature": float(fold_df["temperature"].mean()),
        "min_temperature": float(fold_df["temperature"].min()),
        "max_temperature": float(fold_df["temperature"].max()),
        "pooled_nll_before": pooled_before["nll"],
        "pooled_nll_after": pooled_after["nll"],
        "pooled_ece10_before": pooled_before["ece10_toplabel"],
        "pooled_ece10_after": pooled_after["ece10_toplabel"],
        "pooled_brier_before": pooled_before["brier"],
        "pooled_brier_after": pooled_after["brier"],
        "pooled_auroc": pooled_after["auroc"],
        "pooled_auprc": pooled_after["auprc"],
        "pooled_accuracy": pooled_after["accuracy"],
        "pooled_macro_f1": pooled_after["macro_f1"],
    }
    agg_df = pd.DataFrame([agg_row])

    prefix = target["out_prefix"]
    fold_df.to_csv(OUTPUT_DIR / f"{prefix}_temperature_scaling_fold.tsv", sep="\t", index=False)
    agg_df.to_csv(OUTPUT_DIR / f"{prefix}_temperature_scaling_aggregate.tsv", sep="\t", index=False)

    report_lines = [
        f"# {target['method_name']} {target['dataset']} Temperature Scaling Report",
        "",
        f"- Protocol: `{target['protocol_id']}`",
        f"- Dataset: `{target['dataset']}`",
        f"- Folds evaluated: {len(fold_rows)}",
        f"- Mean fitted temperature: {agg_row['mean_temperature']:.4f} (range: [{agg_row['min_temperature']:.4f}, {agg_row['max_temperature']:.4f}])",
        "",
        "## Pooled Test Set Calibration Impact",
        "",
        f"- **NLL**: {pooled_before['nll']:.4f} -> **{pooled_after['nll']:.4f}**",
        f"- **ECE10**: {pooled_before['ece10_toplabel']:.4f} -> **{pooled_after['ece10_toplabel']:.4f}**",
        f"- **Brier**: {pooled_before['brier']:.4f} -> **{pooled_after['brier']:.4f}**",
        f"- **AUROC**: {pooled_after['auroc']:.4f} (invariant)",
        f"- **AUPRC**: {pooled_after['auprc']:.4f} (invariant)",
        "",
    ]
    (OUTPUT_DIR / f"{prefix}_temperature_scaling_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return agg_row


def main():
    results = []
    for target in TARGETS:
        print(f"Running temperature scaling for {target['method_name']} on {target['dataset']}...")
        res = run_target(target)
        if res:
            results.append(res)
    print("Done! Aggregate summary:")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
