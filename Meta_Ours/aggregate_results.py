import os
import pandas as pd
import numpy as np
import sys

sys.path.append("/home/minhtt/Gmmamba_ours/Meta_Ours")
from evaluate_runs import evaluate_predictions_df

def main():
    base_dir = "/home/minhtt/Gmmamba_ours/results/p1_baselines/TCGA-Lung"
    folds = [0, 1, 2, 3, 4]
    models = ["baseline", "ahgr", "ier", "hier"]
    
    # Store lists of metrics for each model
    # Key: model_name, Value: dict of lists for each metric
    metrics_by_model = {
        m: {"auc": [], "auprc": [], "f1": [], "ece": [], "brier": []}
        for m in models
    }
    
    for fold in folds:
        for model in models:
            if fold == 0:
                dir_name = model
            else:
                dir_name = f"{model}_fold{fold}"
                
            pred_path = os.path.join(base_dir, dir_name, "predictions.csv")
            if not os.path.exists(pred_path):
                print(f"Warning: {pred_path} does not exist!")
                continue
                
            df = pd.read_csv(pred_path)
            
            # Check for actual number of classes in columns
            prob_cols = [col for col in df.columns if col.startswith("prob_")]
            n_classes = len(prob_cols) if len(prob_cols) > 0 else 2
                
            if "split" in df.columns:
                test_df = df[df["split"] == "test"]
                if test_df.empty:
                    test_df = df
            else:
                test_df = df
                
            metrics = evaluate_predictions_df(test_df, n_classes)
            
            metrics_by_model[model]["auc"].append(metrics["auc"])
            metrics_by_model[model]["auprc"].append(metrics["auprc"])
            metrics_by_model[model]["f1"].append(metrics["f1"])
            metrics_by_model[model]["ece"].append(metrics["ece"])
            metrics_by_model[model]["brier"].append(metrics["brier"])
            
    # Calculate Mean ± Std and print as Markdown Table
    print("\n### Final Aggregate 5-Fold Cross-Validation Results (TCGA-Lung)\n")
    print("| Model | AUROC (Mean±Std) | AUPRC (Mean±Std) | Macro-F1 (Mean±Std) | ECE (Mean±Std) | Brier (Mean±Std) |")
    print("|---|---|---|---|---|---|")
    
    for model in models:
        row_str = f"| **{model.upper()}** "
        for metric in ["auc", "auprc", "f1", "ece", "brier"]:
            vals = np.array(metrics_by_model[model][metric])
            mean_val = np.mean(vals) * 100 if metric not in ["ece", "brier"] else np.mean(vals)
            std_val = np.std(vals) * 100 if metric not in ["ece", "brier"] else np.std(vals)
            
            if metric in ["ece", "brier"]:
                row_str += f"| {mean_val:.4f} ± {std_val:.4f} "
            else:
                row_str += f"| {mean_val:.2f}% ± {std_val:.2f} "
        row_str += "|"
        print(row_str)

if __name__ == "__main__":
    main()
