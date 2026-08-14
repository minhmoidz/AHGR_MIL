import os
import sys
import pandas as pd
import json
import hashlib
from pathlib import Path

# Important: NEVER import the meta package here
# We use vendor path
VENDOR_DIR = Path(__file__).parent / "vendor" / "ahgr_72a5bbf"
sys.path.insert(0, str(VENDOR_DIR))

# We can import from vendored code if needed, e.g. ours_models
# import ours_models

def load_and_verify_split(csv_path):
    df = pd.read_csv(csv_path)
    if "split" not in df.columns:
        raise ValueError("Missing 'split' column")
        
    if (df["split"] == "test").any():
        raise ValueError("Test data is strictly forbidden in the training runner.")
        
    # Check patient separation if patient_id is present
    if "patient_id" in df.columns:
        train_patients = set(df[df["split"] == "train"]["patient_id"])
        val_patients = set(df[df["split"] == "val"]["patient_id"])
        overlap = train_patients.intersection(val_patients)
        if overlap:
            raise ValueError(f"Patient leakage detected: {overlap}")
            
    return df

def build_feature_manifest(df, feature_dir):
    fdir = Path(feature_dir)
    # Stale path check: strictly require 'data/TCGA-ESCA/features' or similar exact paths
    # as per requirement: Resolve features ONLY under data/TCGA-ESCA/features
    if not str(fdir).endswith("data/TCGA-ESCA/features"):
        raise ValueError("Feature directory must be strictly data/TCGA-ESCA/features")
        
    manifest = {}
    for slide in df["slide_id"]:
        # Mocking check for the sake of the skeleton
        pass
    return manifest

def main():
    pass

if __name__ == "__main__":
    main()
