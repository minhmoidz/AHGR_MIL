import os
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold

def generate_patient_kfold(manifest_df, cohort, k=5, seed=42, output_dir="/home/minhtt/Gmmamba_ours/Meta_Ours/w8yi_suite/common/splits"):
    """Generate k-fold splits for a specific cohort, ensuring they are patient-disjoint."""
    cohort_df = manifest_df[manifest_df["cohort"] == cohort].copy()
    if len(cohort_df) == 0:
        print(f"Cohort {cohort} not found in manifest.")
        return
        
    unique_patients = cohort_df["case_id"].unique()
    n_patients = len(unique_patients)
    
    if n_patients < k:
        print(f"Not enough unique patients ({n_patients}) in cohort {cohort} for {k}-fold split.")
        return
        
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    
    os.makedirs(os.path.join(output_dir, cohort), exist_ok=True)
    
    for fold, (train_idx, test_idx) in enumerate(kf.split(unique_patients)):
        train_patients = unique_patients[train_idx]
        test_patients = unique_patients[test_idx]
        
        # Split train_patients further to get a validation set (e.g. 10% of train)
        # To make it simple, we reserve 1 fold's worth of the train patients as validation
        val_size = max(1, len(train_patients) // (k - 1))
        val_patients = train_patients[:val_size]
        train_patients = train_patients[val_size:]
        
        # Map slides to splits
        cohort_df.loc[cohort_df["case_id"].isin(train_patients), "split"] = "train"
        cohort_df.loc[cohort_df["case_id"].isin(val_patients), "split"] = "val"
        cohort_df.loc[cohort_df["case_id"].isin(test_patients), "split"] = "test"
        
        # Label is the binary/multiclass target (default to 0/1 depending on the task, or keep from manifest if already labeled)
        # We write splits as Format-B CSV: slide_id, label, split, patient_id
        # For simplicity, we can include the parsed columns
        out_df = cohort_df[["slide_id", "case_id", "split"]].copy()
        out_df = out_df.rename(columns={"case_id": "patient_id"})
        
        # Assign dummy labels if task labels are not loaded yet
        # These can be updated later by task-specific scripts
        out_df["label"] = 0
        
        split_path = os.path.join(output_dir, cohort, f"fold_{fold}.csv")
        out_df.to_csv(split_path, index=False)
        
    print(f"Generated {k} patient-disjoint folds for cohort {cohort} under {os.path.join(output_dir, cohort)}")

def generate_loso_tss(manifest_df, cohort, min_slides=10, output_dir="/home/minhtt/Gmmamba_ours/Meta_Ours/w8yi_suite/common/splits"):
    """Generate Leave-One-TSS-Out splits for a specific cohort (Paper 3)."""
    cohort_df = manifest_df[manifest_df["cohort"] == cohort].copy()
    if len(cohort_df) == 0:
        print(f"Cohort {cohort} not found in manifest.")
        return
        
    tss_counts = cohort_df["tss"].value_counts()
    # Filter to TSS domains with at least min_slides to have reasonable test size
    valid_tss = tss_counts[tss_counts >= min_slides].index.tolist()
    
    if len(valid_tss) < 2:
        print(f"Cohort {cohort} has fewer than 2 TSS domains with >= {min_slides} slides. Cannot run LOSO-TSS.")
        return
        
    os.makedirs(os.path.join(output_dir, cohort, "loso_tss"), exist_ok=True)
    
    for test_tss in valid_tss:
        # Slides from this TSS are placed in test split
        cohort_df.loc[cohort_df["tss"] == test_tss, "split"] = "test"
        
        # Rest are split into train & val (patient-disjointly)
        train_val_df = cohort_df[cohort_df["tss"] != test_tss].copy()
        unique_patients = train_val_df["case_id"].unique()
        
        # Shuffle patients and split 90/10 for train/val
        np.random.seed(42)
        np.random.shuffle(unique_patients)
        split_pt = int(0.9 * len(unique_patients))
        train_patients = unique_patients[:split_pt]
        val_patients = unique_patients[split_pt:]
        
        cohort_df.loc[cohort_df["case_id"].isin(train_patients), "split"] = "train"
        cohort_df.loc[cohort_df["case_id"].isin(val_patients), "split"] = "val"
        
        out_df = cohort_df[["slide_id", "case_id", "split", "tss"]].copy()
        out_df = out_df.rename(columns={"case_id": "patient_id"})
        out_df["label"] = 0  # placeholder
        
        split_path = os.path.join(output_dir, cohort, "loso_tss", f"test_tss_{test_tss}.csv")
        out_df.to_csv(split_path, index=False)
        
    print(f"Generated {len(valid_tss)} Leave-One-TSS-Out splits for cohort {cohort} under {os.path.join(output_dir, cohort, 'loso_tss')}")

def main():
    parser = argparse.ArgumentParser(description="Generate patient-disjoint splits and LOSO-TSS splits for W8Yi suite.")
    parser.add_argument("--manifest", default="/home/minhtt/Gmmamba_ours/Meta_Ours/w8yi_suite/docs/logs/w8yi_raw_manifest.csv",
                        help="Path to raw manifest CSV")
    parser.add_argument("--cohorts", nargs="+", default=["TCGA-LUAD", "TCGA-LUSC", "TCGA-KICH", "TCGA-KIRC", "TCGA-KIRP"],
                        help="List of cohorts to split")
    parser.add_argument("--k", type=int, default=5, help="Number of folds")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    
    if not os.path.exists(args.manifest):
        print(f"Error: Manifest file {args.manifest} does not exist. Please run crawl_w8yi.py first.")
        return
        
    df = pd.read_csv(args.manifest)
    
    for cohort in args.cohorts:
        print(f"\nProcessing splits for cohort: {cohort}")
        generate_patient_kfold(df, cohort, k=args.k, seed=args.seed)
        # Generate LOSO splits (only relevant for Paper 3 cohorts)
        if cohort in ["TCGA-LUAD", "TCGA-LUSC", "TCGA-KIRC", "TCGA-BRCA_IDC", "TCGA-GBM", "TCGA-LGG"]:
            generate_loso_tss(df, cohort)

if __name__ == "__main__":
    main()
