# Integrity report

Mục tiêu: loại bỏ hiệu ứng `np.nanmean` trên số fold khác nhau giữa các phương pháp (SỰ THẬT #5).

## TCGA-ESCA
- modes: ['baseline', 'ier']
- tổng (seed,fold): 5
- **hợp lệ: 5**  |  loại: 0

## TCGA-Lung
- modes: ['baseline', 'ier']
- tổng (seed,fold): 15
- **hợp lệ: 0**  |  loại: 15
  - loại seed=42 fold=0: thiếu mode: ['ier']
  - loại seed=42 fold=1: thiếu mode: ['ier']
  - loại seed=42 fold=2: thiếu mode: ['ier']
  - loại seed=42 fold=3: thiếu mode: ['ier']
  - loại seed=42 fold=4: thiếu mode: ['ier']
  - loại seed=123 fold=0: thiếu mode: ['baseline', 'ier']
  - loại seed=123 fold=1: thiếu mode: ['baseline', 'ier']
  - loại seed=123 fold=2: thiếu mode: ['baseline', 'ier']
  - loại seed=123 fold=3: thiếu mode: ['baseline', 'ier']
  - loại seed=123 fold=4: thiếu mode: ['baseline', 'ier']
  - loại seed=456 fold=0: thiếu mode: ['baseline', 'ier']
  - loại seed=456 fold=1: thiếu mode: ['baseline', 'ier']
  - loại seed=456 fold=2: thiếu mode: ['baseline', 'ier']
  - loại seed=456 fold=3: thiếu mode: ['baseline', 'ier']
  - loại seed=456 fold=4: thiếu mode: ['baseline', 'ier']
