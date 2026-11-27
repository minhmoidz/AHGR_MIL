import os
import pandas as pd
import sys

def check_leakage(split_dir):
    print(f"=== HIER-MIL Patient-Level Leakage Check ===")
    print(f"Split directory: {split_dir}\n")
    
    folds = [0, 1, 2, 3, 4]
    has_leakage = False
    
    for fold in folds:
        csv_name = f"fold_{fold}.csv"
        csv_path = os.path.join(split_dir, csv_name)
        
        if not os.path.exists(csv_path):
            print(f"[-] Fold {fold}: Split file {csv_path} not found.")
            continue
            
        df = pd.read_csv(csv_path)
        
        # Verify required columns exist
        required_cols = {"slide_id", "split"}
        missing = required_cols - set(df.columns)
        if missing:
            print(f"[-] Fold {fold}: Split file missing required columns: {missing}")
            has_leakage = True
            continue
            
        # Dynamically derive 12-character patient ID from slide barcode (e.g. TCGA-XX-XXXX)
        # This prevents silently passing leakage check if patient_id was set incorrectly
        df["derived_patient_id"] = df["slide_id"].apply(lambda x: str(x)[:12])
        
        # Group derived patient IDs by split
        train_patients = set(df[df["split"] == "train"]["derived_patient_id"].unique())
        val_patients = set(df[df["split"] == "val"]["derived_patient_id"].unique())
        test_patients = set(df[df["split"] == "test"]["derived_patient_id"].unique())
        
        # Find intersections
        train_val_intersect = train_patients.intersection(val_patients)
        train_test_intersect = train_patients.intersection(test_patients)
        val_test_intersect = val_patients.intersection(test_patients)
        
        print(f"[Fold {fold} Statistics]")
        print(f"  Total slides      : {len(df)}")
        print(f"  Unique patients   : {df['derived_patient_id'].nunique()}")
        print(f"  Train patients    : {len(train_patients)}")
        print(f"  Val patients      : {len(val_patients)}")
        print(f"  Test patients     : {len(test_patients)}")
        
        fold_leaked = False
        if train_val_intersect:
            print(f"  ❌ LEAKAGE: {len(train_val_intersect)} patients intersect between train and val!")
            print(f"     Examples: {list(train_val_intersect)[:5]}")
            fold_leaked = True
        if train_test_intersect:
            print(f"  ❌ LEAKAGE: {len(train_test_intersect)} patients intersect between train and test!")
            print(f"     Examples: {list(train_test_intersect)[:5]}")
            fold_leaked = True
        if val_test_intersect:
            print(f"  ❌ LEAKAGE: {len(val_test_intersect)} patients intersect between val and test!")
            print(f"     Examples: {list(val_test_intersect)[:5]}")
            fold_leaked = True
            
        if not fold_leaked:
            print(f"  ✅ Fold {fold}: Patient-level separation (disjoint derived TCGA patient IDs) is PERFECTLY CLEAN!")
        else:
            has_leakage = True
        print("-" * 65)
        
    if has_leakage:
        print("\n❌ OVERALL VERDICT: Patient-level leakage DETECTED in the splits!")
        sys.exit(1)
    else:
        print("\n✅ OVERALL VERDICT: No patient-level leakage detected! All folds are completely clean and patient-disjoint.")
        sys.exit(0)

if __name__ == "__main__":
    split_dir = "/home/minhtt/Gmmamba_ours/splits/TCGA-Lung"
    check_leakage(split_dir)
