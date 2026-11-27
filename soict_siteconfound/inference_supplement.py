"""Supplementary reporting statistics requested by the pre-registered plan.

`experiment_plan.md` declares Holm correction within each hypothesis family,
patient-level uncertainty for every reported outcome, and explicit separation of
descriptive from inferential statements.  This module produces the numbers that
`analyze_oof_clustered.py` computes but does not surface, plus three diagnostics
that a reader needs in order to interpret them:

* absolute patient-level accuracy (the gaps alone do not say how good the models
  are, so a metadata-only baseline cannot be placed against them);
* the absolute confidence level, which turns out to be saturated near one;
* whether adaptive ECE carries information beyond the error rate under that
  saturation;
* whether unseen sites differ from seen sites in registry size, which would
  offer an alternative explanation for the accuracy gap.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .audit_metadata import TASKS, load_task
except ImportError:  # pragma: no cover
    from audit_metadata import TASKS, load_task


def patient_level_metadata_baseline(split_root: str) -> dict:
    """TSS -> majority-label lookup scored per patient, not per slide.

    The slide-level figure in the registry audit is not directly comparable with
    a patient-level model accuracy, so we recompute the adversary on the unit the
    models are scored on.
    """
    out = {}
    for task, cohorts in TASKS.items():
        scores = []
        for fold in range(5):
            frame = load_task(split_root, cohorts, fold)
            patients = frame[["patient_id", "tss", "label", "split"]].drop_duplicates(
                "patient_id"
            )
            train = patients[patients.split == "train"]
            test = patients[patients.split == "test"]
            mapping = train.groupby("tss").label.agg(
                lambda x: int(x.value_counts().index[0])
            )
            default = int(train.label.value_counts().index[0])
            prediction = test.tss.map(mapping).fillna(default).astype(int)
            scores.append(float((prediction == test.label).mean()))
        out[task] = {
            "fold_accuracies": scores,
            "mean_accuracy": float(np.mean(scores)),
            "sd_accuracy": float(np.std(scores, ddof=1)),
        }
    return out


def holm(pvalues: dict) -> dict:
    """Holm-Bonferroni step-down adjusted p-values within one family."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted, running = {}, 0.0
    for rank, (key, p) in enumerate(items):
        running = max(running, min(1.0, p * (m - rank)))
        adjusted[key] = running
    return adjusted


def accuracy_block(patients: pd.DataFrame) -> dict:
    seen, unseen = patients[patients.seen_tss], patients[~patients.seen_tss]
    return {
        "n_patients": int(len(patients)),
        "pooled_accuracy": float(patients.correct.mean()),
        "seen_accuracy": float(seen.correct.mean()),
        "unseen_accuracy": float(unseen.correct.mean()),
        "pooled_mean_confidence": float(patients.confidence.mean()),
        "seen_mean_confidence": float(seen.confidence.mean()),
        "unseen_mean_confidence": float(unseen.confidence.mean()),
        "fraction_confidence_above_0.99": float((patients.confidence > 0.99).mean()),
    }


def ece_is_degenerate(patients: pd.DataFrame, reported_aece: dict) -> dict:
    """Under confidence saturation, adaptive ECE collapses to (confidence - accuracy)."""
    out = {}
    for key, mask in (("seen", patients.seen_tss), ("unseen", ~patients.seen_tss)):
        group = patients[mask]
        surrogate = float(group.confidence.mean() - group.correct.mean())
        out[key] = {
            "adaptive_ece": float(reported_aece[key]["adaptive_ece"]),
            "mean_confidence_minus_accuracy": surrogate,
            "absolute_difference": float(
                abs(reported_aece[key]["adaptive_ece"] - surrogate)
            ),
            "error_rate": float(1.0 - group.correct.mean()),
        }
    return out


def site_size_check(patients: pd.DataFrame) -> dict:
    size = patients.groupby("tss").size()
    patients = patients.assign(site_size=patients.tss.map(size))
    seen, unseen = patients[patients.seen_tss], patients[~patients.seen_tss]
    return {
        "seen_site_size_mean": float(seen.site_size.mean()),
        "seen_site_size_median": float(seen.site_size.median()),
        "unseen_site_size_mean": float(unseen.site_size.mean()),
        "unseen_site_size_median": float(unseen.site_size.median()),
        "interpretation": (
            "Registry size of the site a patient belongs to, measured over all "
            "patients; a large seen/unseen difference would offer site size as "
            "an alternative explanation for the accuracy gap."
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="soict_siteconfound/results")
    ap.add_argument("--split-root", default="Meta_Ours/w8yi_suite/common/splits")
    ap.add_argument("--out", default="soict_siteconfound/results/inference_supplement.json")
    args = ap.parse_args()
    root = Path(args.results)
    with open(root / "oof_clustered_inference.json") as stream:
        clustered = json.load(stream)

    names = {"hier": "MIL-A", "ier": "MIL-B"}
    report = {
        "patient_level_metadata_only_baseline": patient_level_metadata_baseline(
            args.split_root
        ),
        "models": {},
        "multiplicity": {},
    }
    primary, secondary = {}, {}

    for method, name in names.items():
        patients = pd.read_csv(root / f"{method}_patient_oof.csv")
        inference = clustered[method]["inference"]
        report["models"][name] = {
            "accuracy": accuracy_block(patients),
            "adaptive_ece_diagnostic": ece_is_degenerate(
                patients, clustered[method]["calibration"]
            ),
            "site_size": site_size_check(patients),
            "secondary_outcomes_with_uncertainty": {
                outcome: {
                    "estimate": inference[outcome]["patient_bootstrap"]["estimate"],
                    "ci95": inference[outcome]["patient_bootstrap"]["ci95"],
                    "site_permutation_p": inference[outcome]["site_permutation"][
                        "p_two_sided"
                    ],
                }
                for outcome in ("confidence", "brier", "nll")
            },
        }
        primary[f"{name}:accuracy"] = inference["correct"]["site_permutation"][
            "p_two_sided"
        ]
        for outcome in ("confidence", "brier", "nll"):
            secondary[f"{name}:{outcome}"] = inference[outcome]["site_permutation"][
                "p_two_sided"
            ]

    lung_base = report["patient_level_metadata_only_baseline"]["lung"]["mean_accuracy"]
    report["margin_over_metadata_only"] = {
        name: {
            "model_pooled_accuracy": block["accuracy"]["pooled_accuracy"],
            "metadata_only_accuracy": lung_base,
            "margin": float(block["accuracy"]["pooled_accuracy"] - lung_base),
            "margin_accuracy_points": round(
                (block["accuracy"]["pooled_accuracy"] - lung_base) * 100, 1
            ),
        }
        for name, block in report["models"].items()
    }

    report["multiplicity"] = {
        "method": "Holm-Bonferroni, applied within each declared family",
        "primary_family": {
            "outcomes": sorted(primary),
            "raw": primary,
            "holm_adjusted": holm(primary),
        },
        "secondary_family": {
            "outcomes": sorted(secondary),
            "raw": secondary,
            "holm_adjusted": holm(secondary),
        },
    }

    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "w") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
