# Integrity report

Mục tiêu: loại bỏ hiệu ứng `np.nanmean` trên số fold khác nhau giữa các phương pháp (SỰ THẬT #5).

## TCGA-Lung
- modes: ['ier', 'hier']
- tổng (seed,fold): 5
- **hợp lệ: 4**  |  loại: 1
  - loại seed=42 fold=4: thiếu mode: ['hier']
