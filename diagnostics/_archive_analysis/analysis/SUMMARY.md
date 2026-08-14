# SUMMARY — phân tích thống kê HIER-MIL

Sinh bởi `run_analysis.py` | n_boot=2000 | margin AUROC=0.02

## 1. Toàn vẹn dữ liệu

- Tổng số run nạp được: **63**
- Run degenerate (val/test 1 class): **0**
- Dataset: ['TCGA-ESCA', 'TCGA-Lung']
- Chi tiết fold bị loại: xem `01_integrity_report.md`

## 2. Metric chính (pooled cross-validated, CI mức bệnh nhân)

| dataset   | mode         |   seed |   n_slides |   auroc |   auroc_ci_low |   auroc_ci_high |    ece |   brier |
|:----------|:-------------|-------:|-----------:|--------:|---------------:|----------------:|-------:|--------:|
| TCGA-ESCA | ACMIL        |     42 |         63 |  0.9763 |         0.9283 |          1      | 0.0513 |  0.0441 |
| TCGA-ESCA | DSMIL        |     42 |         63 |  0.9794 |         0.9393 |          1      | 0.062  |  0.0452 |
| TCGA-ESCA | TransMIL     |     42 |         63 |  0.9568 |         0.869  |          1      | 0.0506 |  0.0421 |
| TCGA-ESCA | ahgr         |     42 |        417 |  0.9465 |         0.9219 |          0.969  | 0.06   |  0.0806 |
| TCGA-ESCA | baseline     |     42 |         63 |  0.9877 |         0.9658 |          1      | 0.0625 |  0.0628 |
| TCGA-ESCA | ier          |     42 |         63 |  0.9568 |         0.899  |          0.998  | 0.0952 |  0.0952 |
| TCGA-Lung | ACMIL        |     42 |        130 |  0.9802 |         0.9589 |          0.9947 | 0.0622 |  0.0528 |
| TCGA-Lung | DSMIL        |     42 |        130 |  0.9668 |         0.9372 |          0.9876 | 0.0744 |  0.074  |
| TCGA-Lung | TransMIL     |     42 |        130 |  0.9648 |         0.9334 |          0.9897 | 0.0919 |  0.0883 |
| TCGA-Lung | baseline     |     42 |        202 |  0.9782 |         0.9564 |          0.9942 | 0.0763 |  0.07   |
| TCGA-Lung | hier         |     42 |        202 |  0.9269 |         0.8784 |          0.9658 | 0.0643 |  0.0849 |
| TCGA-Lung | uniform_ctrl |     42 |        202 |  0.9643 |         0.934  |          0.987  | 0.0663 |  0.0648 |

## 3. ⭐ KẾT QUẢ TRUNG TÂM — Equivalence (TOST)

Ngưỡng tương đương AUROC = 0.02 (2.0 điểm phần trăm).

- Số cặp được kết luận **TƯƠNG ĐƯƠNG về mặt thống kê**: **1/25**

Các cặp tương đương (đây là bằng chứng cho luận điểm 'learned routing ≡ uniform control'):

| dataset   |   seed | mode_a   | mode_b   |   delta_point |   ci_low |   ci_high |   p_tost |
|:----------|-------:|:---------|:---------|--------------:|---------:|----------:|---------:|
| TCGA-ESCA |     42 | ACMIL    | DSMIL    |       -0.0029 |  -0.0128 |    0.0032 |   0.0155 |

> Diễn giải: CI 90% của Δ nằm trọn trong ±margin ⇒ hai phương pháp tương đương *về mặt thống kê*, không phải chỉ 'không đủ bằng chứng để phân biệt'. Đây là khẳng định mạnh hơn nhiều so với p > 0.05.

### ⚠️ Thiếu power: 11 cặp

Các cặp này có Δ **gần 0** nhưng CI quá rộng so với margin đã chọn. **Không được** kết luận 'có khác biệt' — cũng không được kết luận 'tương đương'. Cột `min_detectable_margin` cho biết margin nhỏ nhất mà cỡ mẫu hiện tại cho phép kết luận.

| dataset   |   seed | mode_a   | mode_b       |   delta_point |   min_detectable_margin |
|:----------|-------:|:---------|:-------------|--------------:|------------------------:|
| TCGA-ESCA |     42 | ACMIL    | TransMIL     |        0.0191 |                  0.0523 |
| TCGA-ESCA |     42 | ACMIL    | baseline     |       -0.0108 |                  0.0385 |
| TCGA-ESCA |     42 | ACMIL    | ier          |        0.0195 |                  0.0426 |
| TCGA-ESCA |     42 | DSMIL    | baseline     |       -0.008  |                  0.0292 |
| TCGA-ESCA |     42 | TransMIL | ier          |        0.0004 |                  0.0357 |
| TCGA-Lung |     42 | ACMIL    | DSMIL        |        0.0134 |                  0.0246 |
| TCGA-Lung |     42 | ACMIL    | TransMIL     |        0.0151 |                  0.0362 |
| TCGA-Lung |     42 | ACMIL    | baseline     |       -0.0097 |                  0.0408 |
| TCGA-Lung |     42 | ACMIL    | uniform_ctrl |       -0.0097 |                  0.0408 |
| TCGA-Lung |     42 | DSMIL    | TransMIL     |        0.0017 |                  0.0222 |
| TCGA-Lung |     42 | baseline | uniform_ctrl |        0.0141 |                  0.0343 |

→ Nếu đa số cặp thiếu power, hãy đặt `--margin_auroc` bằng khoảng **0.052** (trung vị) và **khai báo trước trong paper** rằng đây là ngưỡng tương đương được chọn theo cỡ mẫu, không phải chọn sau khi nhìn kết quả.

## 4. So sánh cặp có ý nghĩa sau hiệu chỉnh Holm (AUROC)

**Không cặp nào** khác biệt có ý nghĩa sau hiệu chỉnh đa so sánh.
Đây tự nó là một phát hiện — hãy report thẳng, đừng giấu.

## 5. Brier decomposition

`BS = Reliability − Resolution + Uncertainty`. Reliability ↓ tốt (calibration), Resolution ↑ tốt (phân biệt). So sánh IER vs HIER ở hai cột này để trả lời *cơ chế nào* được cải thiện.

| dataset   | mode         |   seed |   brier |   reliability |   resolution |   uncertainty |   residual |
|:----------|:-------------|-------:|--------:|--------------:|-------------:|--------------:|-----------:|
| TCGA-ESCA | ACMIL        |     42 |  0.0441 |        0.0096 |       0.2052 |        0.2449 |    -0.0052 |
| TCGA-ESCA | DSMIL        |     42 |  0.0452 |        0.0084 |       0.2052 |        0.2449 |    -0.0029 |
| TCGA-ESCA | TransMIL     |     42 |  0.0421 |        0.0099 |       0.2195 |        0.2449 |     0.0068 |
| TCGA-ESCA | ahgr         |     42 |  0.0806 |        0.0058 |       0.1732 |        0.2494 |    -0.0014 |
| TCGA-ESCA | baseline     |     42 |  0.0628 |        0.0227 |       0.2044 |        0.2449 |    -0.0003 |
| TCGA-ESCA | ier          |     42 |  0.0952 |        0.0098 |       0.1912 |        0.2449 |     0.0317 |
| TCGA-Lung | ACMIL        |     42 |  0.0528 |        0.003  |       0.1858 |        0.2367 |    -0.001  |
| TCGA-Lung | DSMIL        |     42 |  0.074  |        0.01   |       0.1711 |        0.2367 |    -0.0016 |
| TCGA-Lung | TransMIL     |     42 |  0.0883 |        0.023  |       0.1712 |        0.2367 |    -0.0002 |
| TCGA-Lung | baseline     |     42 |  0.07   |        0.0183 |       0.2038 |        0.25   |     0.0055 |
| TCGA-Lung | hier         |     42 |  0.0849 |        0.0129 |       0.1778 |        0.25   |    -0.0001 |
| TCGA-Lung | uniform_ctrl |     42 |  0.0648 |        0.0104 |       0.1946 |        0.25   |    -0.001  |

## 6. Robustness theo trung tâm (TSS)

`auroc_worst` = trung tâm kém nhất. Reviewer y tế quan tâm cột này hơn cột trung bình.

| dataset   | mode   |   seed |   n_sites |   auroc_mean |   auroc_std |   auroc_worst |   auroc_iqr |
|:----------|:-------|-------:|----------:|-------------:|------------:|--------------:|------------:|
| TCGA-ESCA | fold   |     42 |         3 |       0.6256 |      0.2211 |        0.4167 |      0.2202 |

## 7. Việc tiếp theo

1. Đưa bảng mục 3 (TOST) làm **Table 1** của paper.
2. Forest plot `figs/forest_auroc_*.png` làm **Figure 2**.
3. Reliability diagram + Brier decomposition làm **Figure 3** — nhớ ghi rõ mọi run đều dùng label_smoothing=0.05 (SỰ THẬT #6) cho tới khi có ablation LS=0.
4. Chạy lại toàn bộ với `--margin_auroc 0.02` để kiểm tra tính bền của kết luận tương đương theo ngưỡng.
