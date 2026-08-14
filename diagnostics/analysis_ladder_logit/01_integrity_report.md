# Integrity report

Mục tiêu: loại bỏ hiệu ứng `np.nanmean` trên số fold khác nhau giữa các phương pháp (SỰ THẬT #5).

## TCGA-ESCA
- modes: ['baseline', 'ier', 'hier']
- tổng (seed,fold): 5
- **hợp lệ: 0**  |  loại: 5
  - loại seed=42 fold=0: thiếu mode: ['hier']
  - loại seed=42 fold=1: thiếu mode: ['hier']
  - loại seed=42 fold=2: thiếu mode: ['hier']
  - loại seed=42 fold=3: thiếu mode: ['hier']
  - loại seed=42 fold=4: thiếu mode: ['hier']

## TCGA-Lung
- modes: ['baseline', 'ier', 'hier']
- tổng (seed,fold): 5
- **hợp lệ: 5**  |  loại: 0
