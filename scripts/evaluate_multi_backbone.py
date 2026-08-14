import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss, accuracy_score, brier_score_loss

def compute_ece(probs, labels, n_bins=10):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels)

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(accuracy_in_bin - avg_confidence_in_bin) * prop_in_bin
    return ece

backbones = ["TransMIL", "DSMIL", "ACMIL"]
base_dir = "/home/minhtt/Gmmamba_ours/results/candidate_e/multi_backbone"

results = {}

for bb in backbones:
    results[bb] = {}
    for arm in ["CE", "LS"]:
        pred_path = os.path.join(base_dir, bb, "fold0", arm, "predictions.csv")
        if not os.path.exists(pred_path):
            print(f"Missing {pred_path}")
            continue
        df = pd.read_csv(pred_path)
        # Check column names
        if "prob_1" in df.columns:
            p1 = df["prob_1"].values
            p0 = 1.0 - p1 if "prob_0" not in df.columns else df["prob_0"].values
            labels = df["label"].values if "label" in df.columns else df["target"].values
        elif "probability" in df.columns:
            p1 = df["probability"].values
            p0 = 1.0 - p1
            labels = df["label"].values if "label" in df.columns else df["target"].values
        elif "prob" in df.columns:
            p1 = df["prob"].values
            p0 = 1.0 - p1
            labels = df["label"].values if "label" in df.columns else df["target"].values
        elif "y_prob" in df.columns:
            p1 = df["y_prob"].values
            p0 = 1.0 - p1
            labels = df["y_true"].values
        else:
            print(f"Unknown columns in {pred_path}: {df.columns.tolist()}")
            continue

        probs = np.column_stack([p0, p1])
        acc = accuracy_score(labels, np.argmax(probs, axis=1))
        auc = roc_auc_score(labels, p1)
        nll = log_loss(labels, probs, labels=[0, 1])
        brier = np.mean(np.sum((probs - np.eye(2)[labels])**2, axis=1))
        ece = compute_ece(probs, labels)

        results[bb][arm] = {
            "Accuracy": float(acc),
            "AUROC": float(auc),
            "NLL": float(nll),
            "Brier": float(brier),
            "ECE": float(ece)
        }

print(json.dumps(results, indent=2))
with open("/home/minhtt/Gmmamba_ours/results/candidate_e/multi_backbone_summary.json", "w") as f:
    json.dump(results, f, indent=2)
