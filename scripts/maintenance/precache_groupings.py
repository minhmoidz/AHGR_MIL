"""
Pre-cache KMeans groupings for all ESCA slides so training doesn't recompute every epoch.
Cache saved at: {h5_path_without_ext}_{num_subbags}.pkl
"""
import sys, os
sys.path.insert(0, '/workspace/GMMamba/GMMamba')

import glob
import h5py
import torch
import joblib
import pandas as pd
from sklearn.cluster import KMeans
import numpy as np

NUM_SUBBAGS = 10
SPLITS_DIR = '/workspace/splits/TCGA-ESCA'
CACHED = 0
SKIPPED = 0

# Collect all unique slide paths from all 5 folds
all_paths = set()
for fold in range(5):
    csv = f'{SPLITS_DIR}/fold_{fold}.csv'
    df = pd.read_csv(csv)
    for _, row in df.iterrows():
        if 'path' in df.columns and pd.notna(row['path']):
            all_paths.add(row['path'])

print(f"Total unique slides: {len(all_paths)}", flush=True)

for h5_path in sorted(all_paths):
    cache_path = h5_path.replace('.h5', '') + f'_{NUM_SUBBAGS}.pkl'
    if os.path.exists(cache_path):
        SKIPPED += 1
        continue

    try:
        with h5py.File(h5_path, 'r') as f:
            features = torch.from_numpy(f['features'][:]).float()
            coords = torch.from_numpy(f['coords'][:])

        features = features.squeeze()
        coords = coords.squeeze()

        k = KMeans(n_clusters=NUM_SUBBAGS, random_state=0, n_init='auto').fit(coords.cpu().numpy())
        labels = k.labels_
        groups_num = len(set(labels))
        features_group = []
        for i in range(groups_num):
            idx = np.argwhere(labels == i).squeeze()
            temp = features[idx].unsqueeze(0)
            features_group.append(temp)

        joblib.dump({'features_group': features_group}, cache_path)
        CACHED += 1
        print(f'[{CACHED}] Cached: {os.path.basename(h5_path)}', flush=True)

    except Exception as e:
        print(f'ERROR {h5_path}: {e}', flush=True)

print(f'Done. Cached={CACHED}, Skipped(already exist)={SKIPPED}', flush=True)
