"""Target-Q sensitivity for frozen TCGA-Lung OOF predictors.

This is a post-hoc sensitivity analysis.  It does not train or select models.
It evaluates the same three generic frozen predictors under declared targets:
registry mixture, site-marginal/label-balanced, uniform raw TSS, a convex
Q_obs-to-Q_uniform family, and uniform normalized institution grouping.

Outputs are deterministic given the checked-in CSV artifacts.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from bounds_engine import q_alpha, q_obs, q_siteweighted, q_uniform
from pairwise_bounds_engine import (
    build_dominance_graph,
    compute_paired_differences,
    decide_pairwise,
    fold_aggregated_pairwise_bounds,
    naive_standardized_difference,
)


ROOT = Path(__file__).resolve().parents[1]
SC = ROOT / "soict_siteconfound"
OUT = SC / "results" / "revision_target_q"
MARGIN = 0.01


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_models() -> tuple[dict[str, pd.DataFrame], dict[str, Path]]:
    paths = {
        "MIL-A": SC / "results" / "hier_patient_oof.csv",
        "MIL-B": SC / "results" / "ier_patient_oof.csv",
        "Mean-Logistic": (
            SC / "results" / "revision_v3" / "models" / "mean_logistic"
            / "patient_oof.csv"
        ),
    }
    models: dict[str, pd.DataFrame] = {}
    for name, path in paths.items():
        frame = pd.read_csv(path).copy()
        if "pred" in frame.columns:
            frame = frame.rename(columns={"pred": "prediction"})
        required = {"patient_id", "fold", "label", "tss", "prediction"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path} missing {sorted(missing)}")
        frame["domain"] = frame["tss"].astype(str).str.zfill(2)
        frame["label"] = frame["label"].astype(int)
        frame["prediction"] = frame["prediction"].astype(int)
        if "probability" in frame.columns:
            frame["score"] = frame["probability"].astype(float)
        elif "prob" in frame.columns:
            frame["score"] = frame["prob"].astype(float)
        else:
            raise ValueError(f"{path} has no positive-class probability column")
        if not frame.score.between(0.0, 1.0).all():
            raise ValueError(f"{path} contains score outside [0,1]")
        if frame.patient_id.duplicated().any():
            raise ValueError(f"{path} has duplicate patient IDs")
        models[name] = frame

    anchor = models["MIL-A"].set_index("patient_id")
    for name, frame in models.items():
        other = frame.set_index("patient_id")
        if set(anchor.index) != set(other.index):
            raise ValueError(f"patient set mismatch for {name}")
        joined = anchor[["fold", "label", "domain"]].join(
            other[["fold", "label", "domain"]], lsuffix="_a", rsuffix="_b"
        )
        for col in ("fold", "label", "domain"):
            if not joined[f"{col}_a"].equals(joined[f"{col}_b"]):
                raise ValueError(f"{col} mismatch for {name}")
    return models, paths


def fold_standardized_gap(paired: pd.DataFrame, target: dict) -> float:
    total = len(paired)
    value = 0.0
    for _, group in paired.groupby("fold"):
        value += len(group) / total * naive_standardized_difference(group, target)
    return float(value)


def evaluate_target(
    target_name: str,
    resolution: str,
    target: dict,
    models: dict[str, pd.DataFrame],
) -> tuple[list[dict], dict]:
    target = {f"{domain}::{int(label)}": weight for (domain, label), weight in target.items()}
    prepared: dict[str, pd.DataFrame] = {}
    for name, frame in models.items():
        out = frame.copy()
        out["cell"] = [
            f"{domain}::{int(label)}" for domain, label in zip(out["domain"], out["label"])
        ]
        prepared[name] = out

    graph = build_dominance_graph(
        prepared,
        target,
        margin=MARGIN,
        id_col="patient_id",
        label_col="label",
        pred_col="prediction",
        cell_col="cell",
        fold_col="fold",
        weight_scheme="patient_count",
    )

    pair_rows: list[dict] = []
    for pair_name, payload in graph["comparisons"].items():
        model_a, model_b = pair_name
        result = payload["bounds"]
        paired = compute_paired_differences(
            prepared[model_a],
            prepared[model_b],
            id_col="patient_id",
            label_col="label",
            pred_col="prediction",
            cell_col="cell",
            meta_cols=["fold"],
        )
        pair_rows.append(
            {
                "target_name": target_name,
                "resolution": resolution,
                "model_a": model_a,
                "model_b": model_b,
                "registry_missing_mass": sum(
                    weight
                    for cell, weight in target.items()
                    if cell not in set(prepared[model_a].cell)
                ),
                "fold_mixture_missing_mass": result["missing_mass"],
                "observed_contribution": result["observed_diff"],
                "lower": result["lower_bound"],
                "upper": result["upper_bound"],
                "width": result["width"],
                "support_decision": payload["verdict"],
                "observed_support_standardized_gap": fold_standardized_gap(
                    paired, target
                ),
            }
        )

    summary = {
        "target_name": target_name,
        "resolution": resolution,
        "n_target_cells": len(target),
        "registry_missing_mass": pair_rows[0]["registry_missing_mass"],
        "fold_mixture_missing_mass": pair_rows[0]["fold_mixture_missing_mass"],
        "resolved_pairs": len(graph["edges"]),
        "total_pairs": len(graph["comparisons"]),
        "resolution_rate": len(graph["edges"]) / len(graph["comparisons"]),
        "non_dominated_set": "|".join(graph["candidate_set"]),
        "unique_winner": graph["unique_winner"] or "",
    }
    return pair_rows, summary


def evaluate_brier_utility(
    target_name: str,
    resolution: str,
    target: dict,
    models: dict[str, pd.DataFrame],
    domain_column: str,
) -> list[dict]:
    """Evaluate additive utility u=1-(p-y)^2 in [0,1]."""
    target_string = {
        f"{domain}::{int(label)}": weight
        for (domain, label), weight in target.items()
    }
    rows: list[dict] = []
    names = sorted(models)
    for i, model_a in enumerate(names):
        for model_b in names[i + 1 :]:
            left = models[model_a][
                ["patient_id", "fold", "label", domain_column, "score"]
            ].copy()
            right = models[model_b][["patient_id", "fold", "label", "score"]].copy()
            paired = left.merge(
                right,
                on=["patient_id", "fold", "label"],
                how="inner",
                validate="one_to_one",
                suffixes=("_a", "_b"),
            )
            if len(paired) != len(left) or len(paired) != len(right):
                raise ValueError(f"incomplete Brier pairing for {model_a}, {model_b}")
            paired["cell"] = [
                f"{domain}::{int(label)}"
                for domain, label in zip(paired[domain_column], paired.label)
            ]
            paired["utility_a"] = 1.0 - (paired.score_a - paired.label) ** 2
            paired["utility_b"] = 1.0 - (paired.score_b - paired.label) ** 2
            paired["diff"] = paired.utility_a - paired.utility_b
            if not paired["diff"].between(-1.0, 1.0).all():
                raise AssertionError("bounded Brier utility contrast outside [-1,1]")
            bounds = fold_aggregated_pairwise_bounds(
                paired,
                target_string,
                cell_col="cell",
                fold_col="fold",
                weight_scheme="patient_count",
            )
            rows.append(
                {
                    "metric": "brier_utility_1_minus_squared_error",
                    "target_name": target_name,
                    "resolution": resolution,
                    "model_a": model_a,
                    "model_b": model_b,
                    "fold_mixture_missing_mass": bounds["missing_mass"],
                    "observed_contribution": bounds["observed_diff"],
                    "lower": bounds["lower_bound"],
                    "upper": bounds["upper_bound"],
                    "width": bounds["width"],
                    "support_decision": decide_pairwise(bounds, margin=MARGIN),
                }
            )
    return rows


def main() -> None:
    models, paths = load_models()
    base = models["MIL-A"][["patient_id", "domain", "label"]].copy()
    label_universe = [0, 1]

    raw_targets: list[tuple[str, str, dict]] = [
        ("Q_obs_raw", "raw_TSS", q_obs(base)),
        (
            "Q_siteweighted_label_balanced_raw",
            "raw_TSS",
            q_siteweighted(base, label_universe),
        ),
        ("Q_uniform_raw", "raw_TSS", q_uniform(base, label_universe)),
    ]
    for alpha in (0.25, 0.50, 0.75):
        raw_targets.append(
            (
                f"Q_alpha_{alpha:.2f}_raw",
                "raw_TSS",
                q_alpha(base, alpha, label_universe),
            )
        )

    mapping_path = SC / "results" / "revision_v3" / "source_mapping.csv"
    mapping = pd.read_csv(mapping_path)
    lung_map = mapping[mapping.task == "lung"].copy()
    tss_to_institution = dict(
        zip(
            lung_map.tss.astype(str).str.zfill(2),
            lung_map.source_site_d1_normalized.astype(str),
        )
    )
    for name, frame in models.items():
        frame["domain_raw"] = frame["domain"]
        frame["domain"] = frame.domain.map(tss_to_institution)
        if frame.domain.isna().any():
            missing = sorted(frame.loc[frame.domain.isna(), "domain_raw"].unique())
            raise ValueError(f"unmapped TSS values for {name}: {missing}")
    institution_base = models["MIL-A"][["patient_id", "domain", "label"]]
    institution_target = q_uniform(institution_base, label_universe)

    # Evaluate raw targets first, restoring raw domains for all models.
    for frame in models.values():
        frame["domain_institution"] = frame["domain"]
        frame["domain"] = frame["domain_raw"]

    pair_rows: list[dict] = []
    summaries: list[dict] = []
    for target_name, resolution, target in raw_targets:
        rows, summary = evaluate_target(target_name, resolution, target, models)
        pair_rows.extend(rows)
        summaries.append(summary)

    for frame in models.values():
        frame["domain"] = frame["domain_institution"]
    rows, summary = evaluate_target(
        "Q_uniform_institution", "institution_name", institution_target, models
    )
    pair_rows.extend(rows)
    summaries.append(summary)

    OUT.mkdir(parents=True, exist_ok=True)
    pair_path = OUT / "pairwise_target_sensitivity.csv"
    summary_path = OUT / "target_summary.csv"
    utility_path = OUT / "bounded_utility_sensitivity.csv"
    pd.DataFrame(pair_rows).to_csv(pair_path, index=False)
    pd.DataFrame(summaries).to_csv(summary_path, index=False)

    # Accuracy is the main application. This additional metric demonstrates
    # the same bounded-additive construction without claiming coverage of
    # non-additive metrics such as AUROC.
    for frame in models.values():
        frame["domain"] = frame["domain_raw"]
    utility_rows = evaluate_brier_utility(
        "Q_uniform_raw",
        "raw_TSS",
        next(target for name, _, target in raw_targets if name == "Q_uniform_raw"),
        models,
        "domain_raw",
    )
    utility_rows += evaluate_brier_utility(
        "Q_uniform_institution",
        "institution_name",
        institution_target,
        models,
        "domain_institution",
    )
    pd.DataFrame(utility_rows).to_csv(utility_path, index=False)

    manifest = {
        "status": "post-hoc sensitivity analysis; no model retraining or selection",
        "margin": MARGIN,
        "fold_weighting": "patient_count",
        "models": list(models),
        "targets": [row["target_name"] for row in summaries],
        "inputs_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in paths.values()},
        "mapping_sha256": sha256(mapping_path),
        "outputs_sha256": {
            pair_path.name: sha256(pair_path),
            summary_path.name: sha256(summary_path),
            utility_path.name: sha256(utility_path),
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(pd.DataFrame(pair_rows).to_string(index=False))
    print(pd.DataFrame(utility_rows).to_string(index=False))


if __name__ == "__main__":
    main()
