import os
import sys
import argparse
import numpy as np
import pandas as pd

# Resolve namespace conflict: prepend parent to sys.path and remove utils directory
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)
    
utils_dir = os.path.dirname(os.path.abspath(__file__))
while utils_dir in sys.path:
    sys.path.remove(utils_dir)

from evaluate_runs import evaluate_predictions_df

def main():
    ap = argparse.ArgumentParser(description="Evaluate 5-fold cross validation for Phase 2 champion configs")
    ap.add_argument("--config", choices=["abl1_parabola", "abl2_nowarmup"], required=True,
                    help="Name of the champion config to evaluate (abl1_parabola or abl2_nowarmup)")
    args = ap.parse_args()
    
    config = args.config
    
    fold0_dir = f"/home/minhtt/Gmmamba_ours/results/p2_ablations/TCGA-Lung/{config}"
    fold_1_4_base = "/home/minhtt/Gmmamba_ours/results/p2_5fold/TCGA-Lung"
    
    metrics_list = []
    
    # Check all 5 folds
    for fold in range(5):
        if fold == 0:
            pred_path = os.path.join(fold0_dir, "predictions.csv")
        else:
            pred_path = os.path.join(fold_1_4_base, f"{config}_fold{fold}", "predictions.csv")
            
        if not os.path.exists(pred_path):
            print(f"Warning: predictions.csv for fold {fold} is missing at {pred_path}. Skipping.")
            continue
            
        df = pd.read_csv(pred_path)
        prob_cols = [col for col in df.columns if col.startswith("prob_")]
        n_classes = len(prob_cols) if len(prob_cols) > 0 else 2
        
        if "split" in df.columns:
            test_df = df[df["split"] == "test"]
            if test_df.empty:
                test_df = df
        else:
            test_df = df
            
        metrics = evaluate_predictions_df(test_df, n_classes)
        metrics_list.append(metrics)
        print(f"Fold {fold}: AUROC={metrics['auc']:.4f}, AUPRC={metrics['auprc']:.4f}, F1={metrics['f1']:.4f}, ECE={metrics['ece']:.4f}, Brier={metrics['brier']:.4f}")
        
    if len(metrics_list) == 0:
        print("Error: No fold prediction files found.")
        sys.exit(1)
        
    # Aggregate and compute mean & std
    keys = ["auc", "auprc", "f1", "ece", "brier"]
    summary = {}
    for key in keys:
        vals = [m[key] for m in metrics_list]
        summary[key] = (np.mean(vals), np.std(vals))
        
    print("\n" + "="*72)
    print(f"5-FOLD AGGREGATED METRICS FOR CONFIG: {config.upper()}")
    print("="*72)
    print(f"AUROC    : {summary['auc'][0]:.4f} \u00b1 {summary['auc'][1]:.4f}")
    print(f"AUPRC    : {summary['auprc'][0]:.4f} \u00b1 {summary['auprc'][1]:.4f}")
    print(f"Macro-F1 : {summary['f1'][0]:.4f} \u00b1 {summary['f1'][1]:.4f}")
    print(f"ECE      : {summary['ece'][0]:.4f} \u00b1 {summary['ece'][1]:.4f}")
    print(f"Brier    : {summary['brier'][0]:.4f} \u00b1 {summary['brier'][1]:.4f}")
    print("="*72)
    
if __name__ == "__main__":
    main()
