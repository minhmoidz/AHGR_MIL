#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PWD}/GMMamba/GMMamba:${PWD}/MambaMIL/MambaMIL:${PYTHONPATH:-}"

echo ">>> Running 2-epoch smoke test for hier fold0"
python Meta_Ours/run_ours.py \
  --fold 0 --split_csv splits/canonical/TCGA-Lung/fold_0.csv \
  --feature_dir data/TCGA-Lung/all_features \
  --output_dir results/smoke_test \
  --n_classes 2 --epoch 2 --seed 42 \
  --label_smoothing 0.0 \
  --use_ier_patch --use_ahgr --patch_aux_gamma 0.1 --group_aux_gamma 0.1 \
  --num_workers 0

echo ">>> Checking checkpoint signature"
python -c "
import torch
path = 'results/smoke_test/best_model.pth'
state_dict = torch.load(path, map_location='cpu', weights_only=True)
keys = list(state_dict['basedmodel'].keys())
b_keys = [k for k in keys if '_b' in k]
if b_keys:
    print('PASS: Found bidirectional keys, e.g.,', b_keys[:5])
else:
    print('FAIL: No bidirectional keys found.')
"
