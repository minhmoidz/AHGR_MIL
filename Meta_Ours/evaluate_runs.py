import os
import json
import pandas as pd
import numpy as np
import sys
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
    average_precision_score,
    brier_score_loss
)
from sklearn.preprocessing import label_binarize

# Prepend the paths for import
sys.path.append("/home/minhtt/Gmmamba_ours/Meta_Ours")
from utils.utils import calculate_extended_metrics_two, compute_ece

def compute_multiclass_ece(y_true, probs, n_bins=15):
    """Expected Calibration Error generalized to multi-class."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accuracies = (preds == y_true)
    
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc  = accuracies[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += mask.sum() * abs(bin_acc - bin_conf)
    return ece / len(y_true)

def compute_multiclass_brier(y_true, probs, n_classes):
    """Brier score generalized to multi-class."""
    classes = list(range(n_classes))
    y_one_hot = label_binarize(y_true, classes=classes)
    if n_classes == 2 and y_one_hot.shape[1] == 1:
        y_one_hot = np.hstack([1 - y_one_hot, y_one_hot])
    return np.mean(np.sum((probs - y_one_hot) ** 2, axis=1))

def evaluate_predictions_df(df, n_classes=2):
    """Flexible metrics evaluator supporting binary and multi-class datasets."""
    y_true = df["label"].values
    
    # Check if this is a multi-class prediction (has prob_0, prob_1, etc.)
    prob_cols = [f"prob_{c}" for c in range(n_classes)]
    has_multiclass_cols = all(col in df.columns for col in prob_cols)
    
    if n_classes > 2 and has_multiclass_cols:
        probs_all = df[prob_cols].values
        preds = df["pred"].values
        
        # Binarize labels
        classes = list(range(n_classes))
        y_true_one_hot = label_binarize(y_true, classes=classes)
        
        auc = roc_auc_score(y_true_one_hot, probs_all, average='macro', multi_class='ovr')
        auprc = average_precision_score(y_true_one_hot, probs_all, average='macro')
        f1 = f1_score(y_true, preds, average='macro', zero_division=0)
        ece = compute_multiclass_ece(y_true, probs_all)
        brier = compute_multiclass_brier(y_true, probs_all, n_classes)
    else:
        # Binary or fallback
        if "prob" not in df.columns:
            if "prob_1" in df.columns:
                probs = df["prob_1"].values
            else:
                probs = df["prob"].values
        else:
            probs = df["prob"].values
            
        metrics_dict = calculate_extended_metrics_two(y_true, probs)
        auc = metrics_dict["auc"]
        auprc = metrics_dict["auprc"]
        f1 = metrics_dict["f1"]
        ece = metrics_dict["ece"]
        brier = metrics_dict["brier"]
        
    return {
        "auc": auc,
        "auprc": auprc,
        "f1": f1,
        "ece": ece,
        "brier": brier
    }

def main():
    base_dir = "/home/minhtt/Gmmamba_ours/results/p1_baselines/TCGA-Lung"
    folds = [0, 1, 2, 3, 4]
    models = ["baseline", "ahgr", "ier", "hier"]
    
    results = []
    
    for fold in folds:
        for model in models:
            if fold == 0:
                dir_name = model
            else:
                dir_name = f"{model}_fold{fold}"
                
            dir_path = os.path.join(base_dir, dir_name)
            pred_path = os.path.join(dir_path, "predictions.csv")
            
            if not os.path.exists(pred_path):
                log_path = os.path.join(dir_path, "train_log.txt")
                status = "RUNNING" if os.path.exists(log_path) else "PENDING"
                results.append({
                    "Fold": fold,
                    "Model": model,
                    "AUROC": "-",
                    "AUPRC": "-",
                    "Macro-F1": "-",
                    "ECE": "-",
                    "Brier": "-",
                    "Status": status,
                    "Log": f"{dir_name}/train_log.txt" if status == "RUNNING" else "-"
                })
                continue
                
            try:
                df = pd.read_csv(pred_path)
                
                # Check for actual number of classes in columns
                prob_cols = [col for col in df.columns if col.startswith("prob_")]
                n_classes = len(prob_cols) if len(prob_cols) > 0 else 2
                
                # Extract test split
                if "split" in df.columns:
                    test_df = df[df["split"] == "test"]
                    if test_df.empty:
                        test_df = df
                else:
                    test_df = df
                
                metrics = evaluate_predictions_df(test_df, n_classes)
                
                results.append({
                    "Fold": fold,
                    "Model": model,
                    "AUROC": f"{metrics['auc']:.4f}",
                    "AUPRC": f"{metrics['auprc']:.4f}",
                    "Macro-F1": f"{metrics['f1']:.4f}",
                    "ECE": f"{metrics['ece']:.4f}",
                    "Brier": f"{metrics['brier']:.4f}",
                    "Status": "COMPLETED",
                    "Log": f"{dir_name}/train_log.txt"
                })
            except Exception as e:
                results.append({
                    "Fold": fold,
                    "Model": model,
                    "AUROC": "ERROR",
                    "AUPRC": "ERROR",
                    "Macro-F1": "ERROR",
                    "ECE": "ERROR",
                    "Brier": "ERROR",
                    "Status": f"ERROR: {str(e)}",
                    "Log": f"{dir_name}/train_log.txt"
                })
                
    # Print as Markdown table
    print("| Fold | Model | AUROC | AUPRC | Macro-F1 | ECE | Brier | Status | Log |")
    print("|------|-------|-------|-------|----------|-----|-------|--------|-----|")
    for r in results:
        status_symbol = "✅" if r["Status"] == "COMPLETED" else ("🟡" if r["Status"] == "RUNNING" else ("⬜" if r["Status"] == "PENDING" else "❌"))
        print(f"| {r['Fold']} | {r['Model']} | {r['AUROC']} | {r['AUPRC']} | {r['Macro-F1']} | {r['ECE']} | {r['Brier']} | {status_symbol} {r['Status']} | {r['Log']} |")

if __name__ == "__main__":
    main()
