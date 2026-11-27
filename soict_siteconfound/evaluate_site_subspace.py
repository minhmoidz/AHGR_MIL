"""Prototype within-label site-subspace removal under nested confounding.

Site identifiers are nested within labels in these tasks, so an ordinary site
adversary cannot distinguish site from diagnosis.  WISP estimates nuisance
directions only from *within-label* differences between training-site means.
Rank is selected on validation data and the test set is touched once.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
from sklearn.preprocessing import StandardScaler


def site_basis(z, labels, sites, patients, max_rank):
    rows, weights = [], []
    frame = pd.DataFrame({"label": labels, "site": sites, "patient": patients})
    for label in np.unique(labels):
        class_idx = np.flatnonzero(labels == label)
        class_mean = z[class_idx].mean(axis=0)
        class_frame = frame.iloc[class_idx]
        for site in class_frame.site.unique():
            idx = np.flatnonzero((labels == label) & (sites == site))
            n_patients = len(np.unique(patients[idx]))
            if n_patients >= 2:
                rows.append(z[idx].mean(axis=0) - class_mean)
                weights.append(np.sqrt(n_patients))
    if len(rows) < 2:
        raise ValueError("insufficient within-label site contrasts")
    contrasts = np.stack(rows) * np.asarray(weights)[:, None]
    _, _, vt = np.linalg.svd(contrasts, full_matrices=False)
    return vt[: min(max_rank, len(vt))]


def project(z, basis, rank):
    if rank == 0:
        return z
    selected = basis[:rank]
    return z - (z @ selected.T) @ selected


def fit_predict(train_x, train_y, eval_x):
    model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000,
                               solver="lbfgs")
    model.fit(train_x, train_y)
    return model.predict_proba(eval_x), model.classes_


def paired_patient_bootstrap(frame, left, right, reps=5000, seed=20260902):
    frame = frame.copy()
    frame["difference"] = frame[left].astype(float) - frame[right].astype(float)
    clusters = frame.groupby("patient_id").difference.agg(["sum", "count"])
    sums = clusters["sum"].to_numpy(); counts = clusters["count"].to_numpy()
    rng = np.random.default_rng(seed); n = len(clusters); draws = []
    for _ in range(reps):
        sampled = rng.integers(0, n, n)
        draws.append(float(sums[sampled].sum() / counts[sampled].sum()))
    estimate = float(frame.difference.mean())
    return {"difference": estimate,
            "ci95": [float(v) for v in np.percentile(draws, [2.5, 97.5])],
            "n_patients": int(n)}


def metric_row(y, probability, classes, sites, train_sites):
    prediction = classes[np.argmax(probability, axis=1)]
    seen = np.isin(sites, list(train_sites))
    result = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "macro_f1": float(f1_score(y, prediction, average="macro")),
        "nll": float(log_loss(y, probability, labels=classes)),
        "seen_fraction": float(seen.mean()),
    }
    for name, mask in (("seen", seen), ("unseen", ~seen)):
        result[f"n_{name}"] = int(mask.sum())
        result[f"accuracy_{name}"] = (
            float(accuracy_score(y[mask], prediction[mask])) if mask.any() else None
        )
        result[f"balanced_accuracy_{name}"] = (
            float(balanced_accuracy_score(y[mask], prediction[mask]))
            if mask.any() and len(np.unique(y[mask])) > 1 else None
        )
    if result["accuracy_seen"] is not None and result["accuracy_unseen"] is not None:
        result["seen_unseen_accuracy_gap"] = (
            result["accuracy_seen"] - result["accuracy_unseen"]
        )
    return result


def load_embeddings(path):
    bundle = np.load(path, allow_pickle=False)
    meta = pd.DataFrame({k: bundle[k].astype(str) for k in
                         ("slide_id", "patient_id", "cohort", "tss")})
    return bundle["features"], meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", default="soict_siteconfound/results/lung_mean_features.npz")
    ap.add_argument("--split-root", default="splits/canonical/TCGA-Lung")
    ap.add_argument("--out-dir", default="soict_siteconfound/results/site_subspace")
    ap.add_argument("--ranks", nargs="+", type=int,
                    default=[0, 1, 2, 4, 8, 16, 32, 48])
    args = ap.parse_args()
    x, meta = load_embeddings(args.embeddings)
    index_by_slide = pd.Series(np.arange(len(meta)), index=meta.slide_id)
    all_rows, selections, prediction_rows = [], [], []
    for fold in range(5):
        split = pd.read_csv(Path(args.split_root) / f"fold_{fold}.csv")
        if missing := set(split.slide_id) - set(index_by_slide.index):
            raise ValueError(f"fold {fold}: {len(missing)} slides lack embeddings")
        idx = index_by_slide.loc[split.slide_id].to_numpy()
        fold_x = x[idx]
        labels = split.label.to_numpy(dtype=int)
        sites = split.patient_id.astype(str).str.split("-").str[1].to_numpy()
        patients = split.patient_id.astype(str).to_numpy()
        roles = split.split.to_numpy()
        train = roles == "train"; val = roles == "val"; test = roles == "test"
        if set(patients[train]) & (set(patients[val]) | set(patients[test])):
            raise ValueError(f"fold {fold}: patient leakage")
        scaler = StandardScaler().fit(fold_x[train])
        z = scaler.transform(fold_x)
        basis = site_basis(z[train], labels[train], sites[train], patients[train],
                           max(args.ranks))
        train_sites = set(sites[train])
        candidates = []
        for rank in args.ranks:
            if rank > len(basis):
                continue
            probability, classes = fit_predict(
                project(z[train], basis, rank), labels[train],
                project(z[val], basis, rank),
            )
            metrics = metric_row(labels[val], probability, classes, sites[val], train_sites)
            score = metrics["balanced_accuracy_unseen"]
            if score is None:
                score = metrics["balanced_accuracy"]
            row = {"fold": fold, "partition": "val", "rank": rank, **metrics}
            all_rows.append(row); candidates.append((score, -rank, rank))
        selected_rank = max(candidates)[2]
        random_q, _ = np.linalg.qr(
            np.random.default_rng(20260902 + fold).normal(
                size=(z.shape[1], selected_rank)
            )
        )
        random_basis = random_q.T
        conditions = (
            (0, "raw", basis),
            (selected_rank, "wisp_selected", basis),
            (selected_rank, "random_projection", random_basis),
        )
        for rank, condition, condition_basis in conditions:
            probability, classes = fit_predict(
                project(z[train], condition_basis, rank), labels[train],
                project(z[test], condition_basis, rank),
            )
            metrics = metric_row(labels[test], probability, classes, sites[test], train_sites)
            all_rows.append({"fold": fold, "partition": "test", "rank": rank,
                             "condition": condition, **metrics})
            predicted = classes[np.argmax(probability, axis=1)]
            prediction_rows.append(pd.DataFrame({
                "fold": fold, "slide_id": split.loc[test, "slide_id"].to_numpy(),
                "patient_id": patients[test], "label": labels[test],
                "tss": sites[test], "seen_tss": np.isin(sites[test], list(train_sites)),
                "condition": condition, "correct": predicted == labels[test],
                "probability_class1": probability[:, list(classes).index(1)],
            }))
        selections.append({"fold": fold, "selected_rank": selected_rank,
                           "n_basis_vectors": int(len(basis))})
    output = Path(args.out_dir); output.mkdir(parents=True, exist_ok=True)
    rows = pd.DataFrame(all_rows)
    rows.to_csv(output / "fold_metrics.csv", index=False)
    pd.DataFrame(selections).to_csv(output / "selected_ranks.csv", index=False)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    predictions.to_csv(output / "predictions.csv", index=False)
    test_rows = rows[rows.partition == "test"]
    summary = {}
    for condition, group in test_rows.groupby("condition"):
        summary[condition] = {
            column: {"mean": float(group[column].mean()),
                     "sd": float(group[column].std(ddof=1))}
            for column in ("balanced_accuracy", "accuracy_seen", "accuracy_unseen",
                           "seen_unseen_accuracy_gap", "nll")
        }
    wide = predictions.pivot(
        index=["fold", "slide_id", "patient_id", "label", "tss", "seen_tss"],
        columns="condition", values="correct"
    ).reset_index()
    summary["paired_patient_bootstrap"] = {}
    for subset, group in (("all", wide), ("unseen_tss", wide[~wide.seen_tss])):
        summary["paired_patient_bootstrap"][subset] = {
            "wisp_minus_raw_accuracy": paired_patient_bootstrap(
                group, "wisp_selected", "raw"
            ),
            "wisp_minus_random_accuracy": paired_patient_bootstrap(
                group, "wisp_selected", "random_projection", seed=20260903
            ),
        }
    with open(output / "summary.json", "w") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps({"selected_ranks": selections, "test": summary}, indent=2))


if __name__ == "__main__":
    main()
