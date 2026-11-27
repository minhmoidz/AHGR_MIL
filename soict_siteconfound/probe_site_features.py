"""Patient-grouped linear probes for site information in slide embeddings."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def patient_permutation(labels: np.ndarray, patients: np.ndarray, rng) -> np.ndarray:
    table = pd.DataFrame({"patient": patients, "label": labels})
    if table.groupby("patient").label.nunique().gt(1).any():
        raise ValueError("site label changes within patient")
    unique = table.drop_duplicates("patient")
    permuted = rng.permutation(unique.label.to_numpy())
    mapping = dict(zip(unique.patient, permuted))
    return np.asarray([mapping[p] for p in patients])


def scores(y_true, probability, classes):
    prediction = classes[np.argmax(probability, axis=1)]
    k = min(5, len(classes))
    # Mean recall over classes represented in this test fold.  This is the
    # balanced-accuracy definition without sklearn's noisy warning when a
    # predicted class happens not to occur in a small null fold.
    recalls = [np.mean(prediction[y_true == label] == label)
               for label in np.unique(y_true)]
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(f1_score(y_true, prediction, average="macro")),
        "top5_accuracy": float(top_k_accuracy_score(
            y_true, probability, k=k, labels=classes
        )),
    }


def run_probe(x, labels, patients, folds, seed, shuffled=False, permutation=-1):
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    rng = np.random.default_rng(seed)
    fold_rows, predictions = [], []
    split_labels = patient_permutation(labels, patients, rng) if shuffled else labels
    for fold, (train, test) in enumerate(splitter.split(x, split_labels, patients)):
        if set(patients[train]) & set(patients[test]):
            raise AssertionError("patient overlap between probe train and test")
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000,
                               solver="lbfgs"),
        )
        model.fit(x[train], split_labels[train])
        classes = model[-1].classes_
        probability = model.predict_proba(x[test])
        metric = scores(split_labels[test], probability, classes)
        metric.update({"fold": fold, "shuffled": shuffled,
                       "permutation": permutation, "n_test": len(test)})
        fold_rows.append(metric)
        predictions.append(pd.DataFrame({
            "row_index": test, "fold": fold, "target_tss": split_labels[test],
            "predicted_tss": classes[np.argmax(probability, axis=1)],
            "correct": classes[np.argmax(probability, axis=1)] == split_labels[test],
            "shuffled": shuffled, "permutation": permutation,
        }))
    return fold_rows, pd.concat(predictions, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", default="soict_siteconfound/results/lung_mean_features.npz")
    ap.add_argument("--out-dir", default="soict_siteconfound/results")
    ap.add_argument("--min-patients-per-site", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20260902)
    ap.add_argument("--permutations", type=int, default=20)
    args = ap.parse_args()
    bundle = np.load(args.embeddings, allow_pickle=False)
    x = bundle["features"]
    meta = pd.DataFrame({k: bundle[k].astype(str) for k in
                         ("slide_id", "patient_id", "cohort", "tss")})
    output, prediction_frames, summary = [], [], {}
    for cohort, indices in meta.groupby("cohort").groups.items():
        part = meta.loc[indices]
        patient_site = part[["patient_id", "tss"]].drop_duplicates()
        support = patient_site.groupby("tss").size()
        eligible = support[support >= args.min_patients_per_site].index
        keep = part.tss.isin(eligible).to_numpy()
        selected = np.asarray(indices)[keep]
        cx, labels = x[selected], meta.loc[selected, "tss"].to_numpy()
        patients = meta.loc[selected, "patient_id"].to_numpy()
        if len(eligible) < 2:
            raise ValueError(f"{cohort}: fewer than two eligible sites")
        conditions = [(False, -1, args.seed)] + [
            (True, permutation, args.seed + permutation + 1)
            for permutation in range(args.permutations)
        ]
        for shuffled, permutation, condition_seed in conditions:
            rows, predictions = run_probe(
                cx, labels, patients, args.folds, condition_seed, shuffled,
                permutation,
            )
            for row in rows:
                row.update({"cohort": cohort, "n_sites": len(eligible),
                            "n_slides": len(selected),
                            "n_patients": len(np.unique(patients))})
            predictions["cohort"] = cohort
            predictions["slide_id"] = meta.loc[selected, "slide_id"].to_numpy()[
                predictions.row_index
            ]
            output.extend(rows)
            prediction_frames.append(predictions)
        real = [r["balanced_accuracy"] for r in output
                if r["cohort"] == cohort and not r["shuffled"]]
        null_fold_rows = [r for r in output
                          if r["cohort"] == cohort and r["shuffled"]]
        null = [
            float(np.mean([r["balanced_accuracy"] for r in null_fold_rows
                           if r["permutation"] == permutation]))
            for permutation in range(args.permutations)
        ]
        real_mean = float(np.mean(real))
        summary[cohort] = {
            "n_sites": int(len(eligible)), "n_slides": int(len(selected)),
            "n_patients": int(len(np.unique(patients))),
            "chance_top1": float(1 / len(eligible)),
            "mean_balanced_accuracy": real_mean,
            "fold_sd_balanced_accuracy": float(np.std(real, ddof=1)),
            "shuffled_mean_balanced_accuracy": float(np.mean(null)),
            "shuffled_sd_balanced_accuracy": float(np.std(null, ddof=1)),
            "permutation_p_upper_bound": float(
                (1 + np.sum(np.asarray(null) >= real_mean)) / (1 + len(null))
            ),
            "n_permutations": args.permutations,
        }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(output).to_csv(out / "site_probe_folds.csv", index=False)
    pd.concat(prediction_frames).to_csv(out / "site_probe_predictions.csv", index=False)
    with open(out / "site_probe_summary.json", "w") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
