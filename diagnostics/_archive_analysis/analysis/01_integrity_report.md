# Integrity report

Mục tiêu: loại bỏ hiệu ứng `np.nanmean` trên số fold khác nhau giữa các phương pháp (SỰ THẬT #5).

## TCGA-ESCA
- modes: ['ACMIL', 'DSMIL', 'TransMIL', 'ahgr', 'baseline', 'ier']
- tổng (seed,fold): 5
- **hợp lệ: 2**  |  loại: 3
  - loại seed=42 fold=2: thiếu mode: ['ahgr']
  - loại seed=42 fold=3: thiếu mode: ['ahgr']
  - loại seed=42 fold=4: thiếu mode: ['ahgr']

## TCGA-Lung
- modes: ['ACMIL', 'DSMIL', 'TransMIL', 'baseline', 'hier', 'uniform_ctrl']
- tổng (seed,fold): 15
- **hợp lệ: 1**  |  loại: 14
  - loại seed=42 fold=0: thiếu mode: ['uniform_ctrl']
  - loại seed=42 fold=2: thiếu mode: ['uniform_ctrl']
  - loại seed=42 fold=3: thiếu mode: ['uniform_ctrl']
  - loại seed=42 fold=4: thiếu mode: ['uniform_ctrl']
  - loại seed=123 fold=0: thiếu mode: ['ACMIL', 'DSMIL', 'TransMIL', 'baseline', 'uniform_ctrl']
  - loại seed=123 fold=1: thiếu mode: ['ACMIL', 'DSMIL', 'TransMIL', 'baseline', 'uniform_ctrl']
  - loại seed=123 fold=2: thiếu mode: ['ACMIL', 'DSMIL', 'TransMIL', 'baseline', 'uniform_ctrl']
  - loại seed=123 fold=3: thiếu mode: ['ACMIL', 'DSMIL', 'TransMIL', 'baseline', 'uniform_ctrl']
  - loại seed=123 fold=4: thiếu mode: ['ACMIL', 'DSMIL', 'TransMIL', 'baseline', 'uniform_ctrl']
  - loại seed=456 fold=0: thiếu mode: ['ACMIL', 'DSMIL', 'TransMIL', 'baseline', 'uniform_ctrl']
  - loại seed=456 fold=1: thiếu mode: ['ACMIL', 'DSMIL', 'TransMIL', 'baseline', 'uniform_ctrl']
  - loại seed=456 fold=2: thiếu mode: ['ACMIL', 'DSMIL', 'TransMIL', 'baseline', 'uniform_ctrl']
  - loại seed=456 fold=3: thiếu mode: ['ACMIL', 'DSMIL', 'TransMIL', 'baseline', 'uniform_ctrl']
  - loại seed=456 fold=4: thiếu mode: ['ACMIL', 'DSMIL', 'TransMIL', 'baseline', 'uniform_ctrl']
