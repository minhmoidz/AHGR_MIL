import os
import h5py
import numpy as np

feat_dir = "/home/minhtt/Gmmamba_ours/data/TCGA-Lung/all_features"
files = [f for f in os.listdir(feat_dir) if f.endswith(".h5")]

print(f"Checking {len(files)} h5 files in {feat_dir}...")
corrupted_files = []

for idx, fname in enumerate(files):
    path = os.path.join(feat_dir, fname)
    try:
        with h5py.File(path, "r") as hf:
            if "features" not in hf or "coords" not in hf:
                print(f"[{idx}] Corrupted file (missing keys): {fname}")
                corrupted_files.append(fname)
                continue
                
            features = hf["features"][:]
            coords = hf["coords"][:]
            
            if features.shape[0] == 0 or coords.shape[0] == 0:
                print(f"[{idx}] Empty arrays: {fname}")
                corrupted_files.append(fname)
                continue
                
            if np.isnan(features).any() or np.isinf(features).any():
                print(f"[{idx}] NaN/Inf in features: {fname}")
                corrupted_files.append(fname)
                continue
                
            if np.isnan(coords).any() or np.isinf(coords).any():
                print(f"[{idx}] NaN/Inf in coords: {fname}")
                corrupted_files.append(fname)
                continue
                
            if features.shape[0] != coords.shape[0]:
                print(f"[{idx}] Shape mismatch: {fname} (features={features.shape}, coords={coords.shape})")
                corrupted_files.append(fname)
                continue
                
    except Exception as e:
        print(f"[{idx}] Failed to open {fname}: {str(e)}")
        corrupted_files.append(fname)

print(f"Check complete. Found {len(corrupted_files)} corrupted or suspect files: {corrupted_files}")
