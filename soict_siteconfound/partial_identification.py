"""Worst-case (Manski-style) bounds on the site-standardized accuracy.

Proposition 1 says the site-standardized risk is not point-identified when the
target puts mass on unobserved site--label cells.  It is still *partially*
identified: cells that are observed contribute known accuracies, and each
unobserved cell can contribute anything in [0, 1].  This module turns the
positivity failure into a number an analyst can act on -- the width of the
interval the registry leaves open -- rather than a binary verdict.

The bound is computed at the observed cell accuracies and therefore ignores
sampling error *within* observed cells; accounting for it can only widen the
interval, so the reported width is a lower bound on the true uncertainty.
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


def uniform_target(sites, labels) -> dict:
    """Diagnostic reference target: uniform over observed sites x task labels."""
    weight = 1.0 / (len(sites) * len(labels))
    return {(s, y): weight for s in sites for y in labels}


def registry_bound(frame: pd.DataFrame) -> dict:
    """Model-free width of the identified interval for the declared target."""
    patients = frame[["patient_id", "tss", "label"]].drop_duplicates()
    sites = sorted(patients.tss.unique())
    labels = sorted(patients.label.unique())
    target = uniform_target(sites, labels)
    observed = set(map(tuple, patients[["tss", "label"]].drop_duplicates().to_numpy()))
    unobserved_mass = sum(w for cell, w in target.items() if cell not in observed)
    return {
        "n_sites": len(sites),
        "n_labels": len(labels),
        "n_target_cells": len(target),
        "n_observed_cells": len(observed),
        "target_mass_on_observed_cells": float(1.0 - unobserved_mass),
        "target_mass_on_unobserved_cells": float(unobserved_mass),
        "identified_interval_width": float(unobserved_mass),
    }


def model_bound(predictions: pd.DataFrame) -> dict:
    """Interval for the site-standardized accuracy of one fixed predictor.

    ``predictions`` must be patient-level with columns tss, label, correct.
    """
    sites = sorted(predictions.tss.unique())
    labels = sorted(predictions.label.unique())
    target = uniform_target(sites, labels)
    cell_accuracy = (
        predictions.groupby(["tss", "label"]).correct.mean().to_dict()
    )
    cell_n = predictions.groupby(["tss", "label"]).size().to_dict()
    lower = sum(target[cell] * accuracy for cell, accuracy in cell_accuracy.items())
    unobserved_mass = sum(w for cell, w in target.items() if cell not in cell_accuracy)
    thin = sum(1 for cell, n in cell_n.items() if n < 5)
    return {
        "pooled_patient_accuracy": float(predictions.correct.mean()),
        "site_standardized_lower_bound": float(lower),
        "site_standardized_upper_bound": float(lower + unobserved_mass),
        "identified_interval_width": float(unobserved_mass),
        "n_observed_cells": len(cell_accuracy),
        "n_target_cells": len(target),
        "n_observed_cells_with_fewer_than_5_patients": int(thin),
    }


def metadata_only_predictions(split_root: str, task: str) -> pd.DataFrame:
    """Patient-level out-of-fold predictions of the TSS -> majority-label lookup.

    Scored on the same unit and the same folds as the audited models, so its
    identified interval is comparable with theirs.
    """
    frames = []
    for fold in range(5):
        frame = load_task(split_root, TASKS[task], fold)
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
        frames.append(pd.DataFrame({
            "tss": test.tss.to_numpy(),
            "label": test.label.to_numpy(),
            "correct": (prediction.to_numpy() == test.label.to_numpy()).astype(float),
        }))
    return pd.concat(frames, ignore_index=True)


def overlap(first: dict, second: dict) -> dict:
    """Length of the intersection of two identified intervals."""
    low = max(first["site_standardized_lower_bound"],
              second["site_standardized_lower_bound"])
    high = min(first["site_standardized_upper_bound"],
               second["site_standardized_upper_bound"])
    length = max(0.0, high - low)
    reference = max(first["identified_interval_width"],
                    second["identified_interval_width"])
    return {
        "intersection": [float(low), float(high)],
        "length": float(length),
        "fraction_of_wider_interval": float(length / reference) if reference else 1.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-root", default="Meta_Ours/w8yi_suite/common/splits")
    ap.add_argument("--results", default="soict_siteconfound/results")
    ap.add_argument("--out", default="soict_siteconfound/results/partial_identification.json")
    args = ap.parse_args()
    results = Path(args.results)

    report = {
        "estimand": {
            "name": "full-site-label-standardized-accuracy",
            "target": "uniform over observed sites x task labels",
        },
        "note": (
            "Bounds use observed cell accuracies and ignore within-cell sampling "
            "error; the true interval is at least this wide."
        ),
        "registry": {},
        "models": {},
    }
    for task, cohorts in TASKS.items():
        report["registry"][task] = registry_bound(load_task(args.split_root, cohorts, 0))

    for method, name in (("hier", "MIL-A"), ("ier", "MIL-B")):
        path = results / f"{method}_patient_oof.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        report["models"][name] = model_bound(frame[["tss", "label", "correct"]])

    report["models"]["TSS-only"] = model_bound(
        metadata_only_predictions(args.split_root, "lung")
    )
    report["interval_overlap"] = {
        f"{a} vs {b}": overlap(report["models"][a], report["models"][b])
        for a, b in (("MIL-A", "TSS-only"), ("MIL-B", "TSS-only"), ("MIL-A", "MIL-B"))
        if a in report["models"] and b in report["models"]
    }

    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "w") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
