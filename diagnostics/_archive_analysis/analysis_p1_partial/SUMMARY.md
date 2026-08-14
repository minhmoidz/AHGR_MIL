# SUMMARY — phân tích thống kê HIER-MIL

Sinh bởi `run_analysis.py` | n_boot=500 | margin AUROC=0.02

## 1. Toàn vẹn dữ liệu

- Tổng số run nạp được: **9**
- Run degenerate (val/test 1 class): **0**
- Dataset: ['TCGA-Lung']
- Chi tiết fold bị loại: xem `01_integrity_report.md`

## 2. Metric chính (pooled cross-validated, CI mức bệnh nhân)

| dataset   | mode   |   seed |   n_slides |   auroc |   auroc_ci_low |   auroc_ci_high |    ece |   brier |
|:----------|:-------|-------:|-----------:|--------:|---------------:|----------------:|-------:|--------:|
| TCGA-Lung | hier   |     42 |        833 |  0.9298 |         0.9102 |          0.9489 | 0.0926 |  0.0925 |
| TCGA-Lung | ier    |     42 |        833 |  0.9291 |         0.9075 |          0.9501 | 0.0991 |  0.098  |

## 3. ⭐ KẾT QUẢ TRUNG TÂM — Equivalence (TOST)

Ngưỡng tương đương AUROC = 0.02 (2.0 điểm phần trăm).

- Số cặp được kết luận **TƯƠNG ĐƯƠNG về mặt thống kê**: **1/1**

Các cặp tương đương (đây là bằng chứng cho luận điểm 'learned routing ≡ uniform control'):

| dataset   |   seed | mode_a   | mode_b   |   delta_point |   ci_low |   ci_high |   p_tost |
|:----------|-------:|:---------|:---------|--------------:|---------:|----------:|---------:|
| TCGA-Lung |     42 | hier     | ier      |        0.0006 |   -0.011 |    0.0118 |    0.002 |

> Diễn giải: CI 90% của Δ nằm trọn trong ±margin ⇒ hai phương pháp tương đương *về mặt thống kê*, không phải chỉ 'không đủ bằng chứng để phân biệt'. Đây là khẳng định mạnh hơn nhiều so với p > 0.05.

## 4. So sánh cặp có ý nghĩa sau hiệu chỉnh Holm (AUROC)

**Không cặp nào** khác biệt có ý nghĩa sau hiệu chỉnh đa so sánh.
Đây tự nó là một phát hiện — hãy report thẳng, đừng giấu.

## 5. Brier decomposition

`BS = Reliability − Resolution + Uncertainty`. Reliability ↓ tốt (calibration), Resolution ↑ tốt (phân biệt). So sánh IER vs HIER ở hai cột này để trả lời *cơ chế nào* được cải thiện.

| dataset   | mode   |   seed |   brier |   reliability |   resolution |   uncertainty |   residual |
|:----------|:-------|-------:|--------:|--------------:|-------------:|--------------:|-----------:|
| TCGA-Lung | hier   |     42 |  0.0925 |        0.0095 |       0.172  |          0.25 |     0.0051 |
| TCGA-Lung | ier    |     42 |  0.098  |        0.0073 |       0.1664 |          0.25 |     0.007  |

## 7. Việc tiếp theo

1. Đưa bảng mục 3 (TOST) làm **Table 1** của paper.
2. Forest plot `figs/forest_auroc_*.png` làm **Figure 2**.
3. Reliability diagram + Brier decomposition làm **Figure 3** — nhớ ghi rõ mọi run đều dùng label_smoothing=0.05 (SỰ THẬT #6) cho tới khi có ablation LS=0.
4. Chạy lại toàn bộ với `--margin_auroc 0.02` để kiểm tra tính bền của kết luận tương đương theo ngưỡng.
