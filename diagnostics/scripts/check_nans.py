import pandas as pd

def check_nans_and_folds():
    df = pd.read_csv("diagnostics/data/all_results_raw.csv")
    metrics = ['auroc', 'auprc', 'acc', 'macro_f1', 'balanced_acc', 'ece', 'brier', 'nll']
    
    # 1. Count NaNs
    nan_counts = {}
    for metric in metrics:
        nan_df = df[df[metric].isna() | (df[metric] == '')]
        if not nan_df.empty:
            for _, row in nan_df.iterrows():
                key = (row['dataset'], row['mode'], metric)
                nan_counts[key] = nan_counts.get(key, 0) + 1
    
    print("NaN counts by (dataset, mode, metric):")
    for k, v in nan_counts.items():
        print(f"{k}: {v}")
        
    # 2. Check fold status summary
    # From earlier step we know TCGA-KIRC has val classes with 0 instances
    df_splits = pd.read_csv("diagnostics/data/split_audit.csv")
    bad_folds = df_splits[(df_splits['val_c0'] == 0) | (df_splits['val_c1'] == 0)]
    print("\nFolds with only 1 class in val/test:")
    for _, row in bad_folds.iterrows():
        print(f"{row['dataset']} fold {row['fold']}: val_c0={row['val_c0']}, val_c1={row['val_c1']}")
        
    # 3. Answer: Có phương pháp nào được tính mean trên số fold ít hơn phương pháp khác không?
    # Count number of valid (non-NaN) folds per method per dataset for AUROC
    valid_counts = df.dropna(subset=['auroc']).groupby(['dataset', 'mode']).size()
    print("\nValid folds per (dataset, mode) for AUROC:")
    print(valid_counts)

if __name__ == '__main__':
    check_nans_and_folds()
