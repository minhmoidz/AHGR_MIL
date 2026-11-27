"""
ensemble_predictions.py — Aggregate multi-seed predictions for ensemble evaluation.

For each fold, loads predictions.csv from each seed run, averages the probability
vectors, and re-computes metrics (Accuracy, AUC, F1) on the ensembled predictions.

Usage:
    python ensemble_predictions.py \
        --results_base /path/to/results \
        --prefix "p3" \
        --seeds "42,123,456" \
        --n_folds 5 \
        --n_classes 3
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from sklearn.preprocessing import label_binarize


def ensemble_fold(results_base, prefix, seeds, fold, n_classes):
    """Average predictions across seeds for a single fold."""
    dfs = []
    for seed in seeds:
        pred_path = os.path.join(results_base, f"{prefix}_seed{seed}_fold{fold}", "predictions.csv")
        if not os.path.exists(pred_path):
            print(f"  [WARN] Missing: {pred_path}")
            continue
        dfs.append(pd.read_csv(pred_path))

    if not dfs:
        print(f"  [ERROR] No predictions found for fold {fold}")
        return None

    # Verify all seeds have the same slides
    ref = dfs[0]["slide_id"].tolist()
    for i, df in enumerate(dfs[1:], 1):
        if df["slide_id"].tolist() != ref:
            print(f"  [WARN] Slide order mismatch in seed {seeds[i]} fold {fold}, re-sorting...")
            dfs[i] = df.set_index("slide_id").loc[ref].reset_index()

    # Average probability columns
    prob_cols = [f"prob_{c}" for c in range(n_classes)]
    avg_probs = np.zeros((len(dfs[0]), n_classes))
    for df in dfs:
        avg_probs += df[prob_cols].values
    avg_probs /= len(dfs)

    # Create ensembled predictions
    preds = avg_probs.argmax(axis=1)
    labels = dfs[0]["label"].values

    # Compute metrics
    accuracy = float(accuracy_score(labels, preds))

    if n_classes == 2:
        auc = float(roc_auc_score(labels, avg_probs[:, 1]))
        f1 = float(f1_score(labels, preds, zero_division=0))
    else:
        classes = list(range(n_classes))
        labels_one_hot = label_binarize(labels, classes=classes)
        auc = float(roc_auc_score(labels_one_hot, avg_probs, average='macro', multi_class='ovr'))
        f1 = float(f1_score(labels, preds, average='macro', zero_division=0))

    metrics = {"accuracy": accuracy, "auc": auc, "f1": f1, "n_seeds": len(dfs)}

    # Also compute per-seed individual metrics for comparison
    per_seed_aucs = []
    for df in dfs:
        if n_classes == 2:
            per_seed_aucs.append(float(roc_auc_score(labels, df["prob_1"].values)))
        else:
            ps = df[prob_cols].values
            per_seed_aucs.append(float(roc_auc_score(labels_one_hot, ps, average='macro', multi_class='ovr')))
    metrics["per_seed_aucs"] = per_seed_aucs
    metrics["ensemble_gain"] = auc - np.mean(per_seed_aucs)

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Ensemble multi-seed predictions")
    parser.add_argument("--results_base", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--seeds", required=True, help="Comma-separated seed list")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--n_classes", type=int, default=3)
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    print(f"Ensemble aggregation: prefix={args.prefix}, seeds={seeds}, "
          f"n_folds={args.n_folds}, n_classes={args.n_classes}")
    print("=" * 70)

    all_metrics = {}
    for fold in range(args.n_folds):
        print(f"\nFold {fold}:")
        metrics = ensemble_fold(args.results_base, args.prefix, seeds, fold, args.n_classes)
        if metrics:
            all_metrics[fold] = metrics
            print(f"  Ensemble:   AUC={metrics['auc']:.4f}  Acc={metrics['accuracy']:.4f}  "
                  f"F1={metrics['f1']:.4f}  (n_seeds={metrics['n_seeds']})")
            print(f"  Per-seed:   AUCs={[f'{a:.4f}' for a in metrics['per_seed_aucs']]}")
            print(f"  Ens. gain:  {metrics['ensemble_gain']:+.4f}")

    if all_metrics:
        aucs = [all_metrics[f]["auc"] for f in sorted(all_metrics)]
        accs = [all_metrics[f]["accuracy"] for f in sorted(all_metrics)]
        f1s = [all_metrics[f]["f1"] for f in sorted(all_metrics)]

        print("\n" + "=" * 70)
        print(f"ENSEMBLE AVERAGE ({args.n_folds}-fold):")
        print(f"  AUC:      {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
        print(f"  Accuracy: {np.mean(accs):.4f} ± {np.std(accs):.4f}")
        print(f"  F1-Score: {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")

        # Save summary
        summary = {
            "ensemble_avg": {
                "auc": f"{np.mean(aucs):.4f}±{np.std(aucs):.4f}",
                "accuracy": f"{np.mean(accs):.4f}±{np.std(accs):.4f}",
                "f1": f"{np.mean(f1s):.4f}±{np.std(f1s):.4f}",
            },
            "per_fold": {str(f): m for f, m in all_metrics.items()},
        }
        out_path = os.path.join(args.results_base, f"{args.prefix}_ensemble_summary.json")
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved summary to {out_path}")


if __name__ == "__main__":
    main()
