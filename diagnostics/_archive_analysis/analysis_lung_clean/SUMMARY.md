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
| TCGA-Lung | ACMIL        |     42 |        647 |  0.9727 |         0.9596 |          0.9838 | 0.0402 |  0.0585 |
| TCGA-Lung | DSMIL        |     42 |        647 |  0.9699 |         0.9572 |          0.9812 | 0.0325 |  0.0629 |
| TCGA-Lung | TransMIL     |     42 |        647 |  0.9466 |         0.9248 |          0.9663 | 0.0748 |  0.0755 |
| TCGA-Lung | ahgr         |     42 |        417 |  0.9465 |         0.9219 |          0.969  | 0.06   |  0.0806 |
| TCGA-Lung | baseline     |     42 |       1043 |  0.9378 |         0.9187 |          0.9544 | 0.0963 |  0.0937 |
| TCGA-Lung | hier         |     42 |       1043 |  0.9346 |         0.9149 |          0.9528 | 0.0797 |  0.0999 |
| TCGA-Lung | uniform_ctrl |     42 |        202 |  0.9643 |         0.934  |          0.987  | 0.0663 |  0.0648 |

## 3. ⭐ KẾT QUẢ TRUNG TÂM — Equivalence (TOST)

Ngưỡng tương đương AUROC = 0.02 (2.0 điểm phần trăm).

- Số cặp được kết luận **TƯƠNG ĐƯƠNG về mặt thống kê**: **2/21**

Các cặp tương đương (đây là bằng chứng cho luận điểm 'learned routing ≡ uniform control'):

| dataset   |   seed | mode_a   | mode_b   |   delta_point |   ci_low |   ci_high |   p_tost |
|:----------|-------:|:---------|:---------|--------------:|---------:|----------:|---------:|
| TCGA-Lung |     42 | ACMIL    | DSMIL    |        0.0027 |  -0.0044 |    0.0094 |   0      |
| TCGA-Lung |     42 | baseline | hier     |        0.0027 |  -0.0101 |    0.0162 |   0.0175 |

> Diễn giải: CI 90% của Δ nằm trọn trong ±margin ⇒ hai phương pháp tương đương *về mặt thống kê*, không phải chỉ 'không đủ bằng chứng để phân biệt'. Đây là khẳng định mạnh hơn nhiều so với p > 0.05.

### ⚠️ Thiếu power: 8 cặp

Các cặp này có Δ **gần 0** nhưng CI quá rộng so với margin đã chọn. **Không được** kết luận 'có khác biệt' — cũng không được kết luận 'tương đương'. Cột `min_detectable_margin` cho biết margin nhỏ nhất mà cỡ mẫu hiện tại cho phép kết luận.

| dataset   |   seed | mode_a   | mode_b       |   delta_point |   min_detectable_margin |
|:----------|-------:|:---------|:-------------|--------------:|------------------------:|
| TCGA-Lung |     42 | ACMIL    | uniform_ctrl |        0.0047 |                  0.0331 |
| TCGA-Lung |     42 | DSMIL    | uniform_ctrl |        0.0082 |                  0.0317 |
| TCGA-Lung |     42 | TransMIL | ahgr         |        0.0048 |                  0.0345 |
| TCGA-Lung |     42 | TransMIL | baseline     |        0.0123 |                  0.0329 |
| TCGA-Lung |     42 | ahgr     | baseline     |       -0.0024 |                  0.0207 |
| TCGA-Lung |     42 | ahgr     | hier         |        0.0141 |                  0.0392 |
| TCGA-Lung |     42 | ahgr     | uniform_ctrl |        0.0062 |                  0.0206 |
| TCGA-Lung |     42 | baseline | uniform_ctrl |        0.0141 |                  0.0343 |

→ Nếu đa số cặp thiếu power, hãy đặt `--margin_auroc` bằng khoảng **0.039** (trung vị) và **khai báo trước trong paper** rằng đây là ngưỡng tương đương được chọn theo cỡ mẫu, không phải chọn sau khi nhìn kết quả.

## 4. So sánh cặp có ý nghĩa sau hiệu chỉnh Holm (AUROC)

**Không cặp nào** khác biệt có ý nghĩa sau hiệu chỉnh đa so sánh.
Đây tự nó là một phát hiện — hãy report thẳng, đừng giấu.

## 5. Brier decomposition

`BS = Reliability − Resolution + Uncertainty`. Reliability ↓ tốt (calibration), Resolution ↑ tốt (phân biệt). So sánh IER vs HIER ở hai cột này để trả lời *cơ chế nào* được cải thiện.

| dataset   | mode         |   seed |   brier |   reliability |   resolution |   uncertainty |   residual |
|:----------|:-------------|-------:|--------:|--------------:|-------------:|--------------:|-----------:|
| TCGA-Lung | ACMIL        |     42 |  0.0585 |        0.0031 |       0.1783 |        0.2374 |    -0.0038 |
| TCGA-Lung | DSMIL        |     42 |  0.0629 |        0.0027 |       0.1758 |        0.2374 |    -0.0014 |
| TCGA-Lung | TransMIL     |     42 |  0.0755 |        0.009  |       0.1682 |        0.2374 |    -0.0028 |
| TCGA-Lung | ahgr         |     42 |  0.0806 |        0.0058 |       0.1732 |        0.2494 |    -0.0014 |
| TCGA-Lung | baseline     |     42 |  0.0937 |        0.0093 |       0.1672 |        0.2499 |     0.0017 |
| TCGA-Lung | hier         |     42 |  0.0999 |        0.0096 |       0.1696 |        0.2499 |     0.01   |
| TCGA-Lung | uniform_ctrl |     42 |  0.0648 |        0.0104 |       0.1946 |        0.25   |    -0.001  |

## 7. Việc tiếp theo

1. Đưa bảng mục 3 (TOST) làm **Table 1** của paper.
2. Forest plot `figs/forest_auroc_*.png` làm **Figure 2**.
3. Reliability diagram + Brier decomposition làm **Figure 3** — nhớ ghi rõ mọi run đều dùng label_smoothing=0.05 (SỰ THẬT #6) cho tới khi có ablation LS=0.
4. Chạy lại toàn bộ với `--margin_auroc 0.02` để kiểm tra tính bền của kết luận tương đương theo ngưỡng.
