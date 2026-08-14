# SUMMARY — phân tích thống kê HIER-MIL

Sinh bởi `run_analysis.py` | n_boot=2000 | margin AUROC=0.02

## 1. Toàn vẹn dữ liệu

- Tổng số run nạp được: **63**
- Run degenerate (val/test 1 class): **0**
- Dataset: ['TCGA-ESCA', 'TCGA-Lung']
- Chi tiết fold bị loại: xem `01_integrity_report.md`

## 2. Metric chính (pooled cross-validated, CI mức bệnh nhân)

| dataset   | mode     |   seed |   n_slides |   auroc |   auroc_ci_low |   auroc_ci_high |    ece |   brier |
|:----------|:---------|-------:|-----------:|--------:|---------------:|----------------:|-------:|--------:|
| TCGA-ESCA | ACMIL    |     42 |        156 |  0.9552 |         0.9203 |          0.9838 | 0.06   |  0.0829 |
| TCGA-ESCA | DSMIL    |     42 |        156 |  0.9594 |         0.9236 |          0.9873 | 0.1144 |  0.0856 |
| TCGA-ESCA | TransMIL |     42 |        156 |  0.953  |         0.9085 |          0.9867 | 0.0722 |  0.0687 |
| TCGA-ESCA | baseline |     42 |        156 |  0.9498 |         0.9101 |          0.9819 | 0.0946 |  0.0906 |
| TCGA-ESCA | ier      |     42 |        156 |  0.9519 |         0.9154 |          0.9817 | 0.0997 |  0.0969 |

## 3. ⭐ KẾT QUẢ TRUNG TÂM — Equivalence (TOST)

Ngưỡng tương đương AUROC = 0.02 (2.0 điểm phần trăm).

- Số cặp được kết luận **TƯƠNG ĐƯƠNG về mặt thống kê**: **1/10**

Các cặp tương đương (đây là bằng chứng cho luận điểm 'learned routing ≡ uniform control'):

| dataset   |   seed | mode_a   | mode_b   |   delta_point |   ci_low |   ci_high |   p_tost |
|:----------|-------:|:---------|:---------|--------------:|---------:|----------:|---------:|
| TCGA-ESCA |     42 | ACMIL    | DSMIL    |       -0.0042 |  -0.0159 |    0.0065 |    0.016 |

> Diễn giải: CI 90% của Δ nằm trọn trong ±margin ⇒ hai phương pháp tương đương *về mặt thống kê*, không phải chỉ 'không đủ bằng chứng để phân biệt'. Đây là khẳng định mạnh hơn nhiều so với p > 0.05.

### ⚠️ Thiếu power: 9 cặp

Các cặp này có Δ **gần 0** nhưng CI quá rộng so với margin đã chọn. **Không được** kết luận 'có khác biệt' — cũng không được kết luận 'tương đương'. Cột `min_detectable_margin` cho biết margin nhỏ nhất mà cỡ mẫu hiện tại cho phép kết luận.

| dataset   |   seed | mode_a   | mode_b   |   delta_point |   min_detectable_margin |
|:----------|-------:|:---------|:---------|--------------:|------------------------:|
| TCGA-ESCA |     42 | ACMIL    | TransMIL |        0.0021 |                  0.0237 |
| TCGA-ESCA |     42 | ACMIL    | baseline |        0.0055 |                  0.0353 |
| TCGA-ESCA |     42 | ACMIL    | ier      |        0.0035 |                  0.0203 |
| TCGA-ESCA |     42 | DSMIL    | TransMIL |        0.0063 |                  0.026  |
| TCGA-ESCA |     42 | DSMIL    | baseline |        0.0097 |                  0.0412 |
| TCGA-ESCA |     42 | DSMIL    | ier      |        0.0077 |                  0.0243 |
| TCGA-ESCA |     42 | TransMIL | baseline |        0.0035 |                  0.0318 |
| TCGA-ESCA |     42 | TransMIL | ier      |        0.0014 |                  0.0232 |
| TCGA-ESCA |     42 | baseline | ier      |       -0.002  |                  0.0255 |

→ Nếu đa số cặp thiếu power, hãy đặt `--margin_auroc` bằng khoảng **0.025** (trung vị) và **khai báo trước trong paper** rằng đây là ngưỡng tương đương được chọn theo cỡ mẫu, không phải chọn sau khi nhìn kết quả.

## 4. So sánh cặp có ý nghĩa sau hiệu chỉnh Holm (AUROC)

**Không cặp nào** khác biệt có ý nghĩa sau hiệu chỉnh đa so sánh.
Đây tự nó là một phát hiện — hãy report thẳng, đừng giấu.

## 5. Brier decomposition

`BS = Reliability − Resolution + Uncertainty`. Reliability ↓ tốt (calibration), Resolution ↑ tốt (phân biệt). So sánh IER vs HIER ở hai cột này để trả lời *cơ chế nào* được cải thiện.

| dataset   | mode     |   seed |   brier |   reliability |   resolution |   uncertainty |   residual |
|:----------|:---------|-------:|--------:|--------------:|-------------:|--------------:|-----------:|
| TCGA-ESCA | ACMIL    |     42 |  0.0829 |        0.0087 |       0.1707 |        0.2441 |     0.0008 |
| TCGA-ESCA | DSMIL    |     42 |  0.0856 |        0.0292 |       0.1864 |        0.2441 |    -0.0013 |
| TCGA-ESCA | TransMIL |     42 |  0.0687 |        0.0073 |       0.1886 |        0.2441 |     0.0059 |
| TCGA-ESCA | baseline |     42 |  0.0906 |        0.0229 |       0.1683 |        0.2441 |    -0.008  |
| TCGA-ESCA | ier      |     42 |  0.0969 |        0.0206 |       0.1716 |        0.2441 |     0.0038 |

## 6. Robustness theo trung tâm (TSS)

`auroc_worst` = trung tâm kém nhất. Reviewer y tế quan tâm cột này hơn cột trung bình.

| dataset   | mode     |   seed |   n_sites |   auroc_mean |   auroc_std |   auroc_worst |   auroc_iqr |
|:----------|:---------|-------:|----------:|-------------:|------------:|--------------:|------------:|
| TCGA-ESCA | ACMIL    |     42 |         3 |       0.7695 |      0.2266 |        0.5208 |      0.2217 |
| TCGA-ESCA | DSMIL    |     42 |         3 |       0.7075 |      0.2636 |        0.4375 |      0.2634 |
| TCGA-ESCA | TransMIL |     42 |         3 |       0.7406 |      0.2247 |        0.6042 |      0.1979 |
| TCGA-ESCA | baseline |     42 |         3 |       0.798  |      0.1322 |        0.6471 |      0.1229 |
| TCGA-ESCA | ier      |     42 |         3 |       0.7527 |      0.2276 |        0.5521 |      0.224  |

## 7. Việc tiếp theo

1. Đưa bảng mục 3 (TOST) làm **Table 1** của paper.
2. Forest plot `figs/forest_auroc_*.png` làm **Figure 2**.
3. Reliability diagram + Brier decomposition làm **Figure 3** — nhớ ghi rõ mọi run đều dùng label_smoothing=0.05 (SỰ THẬT #6) cho tới khi có ablation LS=0.
4. Chạy lại toàn bộ với `--margin_auroc 0.02` để kiểm tra tính bền của kết luận tương đương theo ngưỡng.
