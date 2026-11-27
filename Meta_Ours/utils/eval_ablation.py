import os
import sys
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
    if len(sys.argv) < 2:
        print("Usage: python eval_ablation.py <predictions_csv_path>")
        sys.exit(1)
        
    pred_path = sys.argv[1]
    if not os.path.exists(pred_path):
        print(f"Error: {pred_path} does not exist")
        sys.exit(1)
        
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
    
    # Print as a nice markdown row or formatted string
    name = os.path.basename(os.path.dirname(pred_path))
    print(f"| {name} | {metrics['auc']:.4f} | {metrics['auprc']:.4f} | {metrics['f1']:.4f} | {metrics['ece']:.4f} | {metrics['brier']:.4f} |")

if __name__ == "__main__":
    main()
