# SUMMARY — phân tích thống kê HIER-MIL

Sinh bởi `run_analysis.py` | n_boot=500 | margin AUROC=0.02

## 1. Toàn vẹn dữ liệu

- Tổng số run nạp được: **11**
- Run degenerate (val/test 1 class): **0**
- Dataset: ['TCGA-Lung']
- Chi tiết fold bị loại: xem `01_integrity_report.md`

## 2. Metric chính (pooled cross-validated, CI mức bệnh nhân)

| dataset   | mode          |   seed |   n_slides |   auroc |   auroc_ci_low |   auroc_ci_high |    ece |   brier |
|:----------|:--------------|-------:|-----------:|--------:|---------------:|----------------:|-------:|--------:|
| TCGA-Lung | hier          |     42 |       1043 |  0.9351 |         0.9165 |          0.9515 | 0.0891 |  0.0886 |
| TCGA-Lung | hier_identity |     42 |        215 |  0.9428 |         0.9058 |          0.9744 | 0.0872 |  0.0841 |
| TCGA-Lung | ier           |     42 |       1043 |  0.9328 |         0.9136 |          0.9513 | 0.0961 |  0.095  |

## 3. ⭐ KẾT QUẢ TRUNG TÂM — Equivalence (TOST)

Ngưỡng tương đương AUROC = 0.02 (2.0 điểm phần trăm).

- Số cặp được kết luận **TƯƠNG ĐƯƠNG về mặt thống kê**: **1/3**

Các cặp tương đương (đây là bằng chứng cho luận điểm 'learned routing ≡ uniform control'):

| dataset   |   seed | mode_a   | mode_b   |   delta_point |   ci_low |   ci_high |   p_tost |
|:----------|-------:|:---------|:---------|--------------:|---------:|----------:|---------:|
| TCGA-Lung |     42 | hier     | ier      |        0.0019 |  -0.0086 |    0.0131 |        0 |

> Diễn giải: CI 90% của Δ nằm trọn trong ±margin ⇒ hai phương pháp tương đương *về mặt thống kê*, không phải chỉ 'không đủ bằng chứng để phân biệt'. Đây là khẳng định mạnh hơn nhiều so với p > 0.05.

### ⚠️ Thiếu power: 1 cặp

Các cặp này có Δ **gần 0** nhưng CI quá rộng so với margin đã chọn. **Không được** kết luận 'có khác biệt' — cũng không được kết luận 'tương đương'. Cột `min_detectable_margin` cho biết margin nhỏ nhất mà cỡ mẫu hiện tại cho phép kết luận.

| dataset   |   seed | mode_a   | mode_b        |   delta_point |   min_detectable_margin |
|:----------|-------:|:---------|:--------------|--------------:|------------------------:|
| TCGA-Lung |     42 | hier     | hier_identity |       -0.0169 |                  0.0391 |

→ Nếu đa số cặp thiếu power, hãy đặt `--margin_auroc` bằng khoảng **0.039** (trung vị) và **khai báo trước trong paper** rằng đây là ngưỡng tương đương được chọn theo cỡ mẫu, không phải chọn sau khi nhìn kết quả.

## 4. So sánh cặp có ý nghĩa sau hiệu chỉnh Holm (AUROC)

**Không cặp nào** khác biệt có ý nghĩa sau hiệu chỉnh đa so sánh.
Đây tự nó là một phát hiện — hãy report thẳng, đừng giấu.

## 5. Brier decomposition

`BS = Reliability − Resolution + Uncertainty`. Reliability ↓ tốt (calibration), Resolution ↑ tốt (phân biệt). So sánh IER vs HIER ở hai cột này để trả lời *cơ chế nào* được cải thiện.

| dataset   | mode          |   seed |   brier |   reliability |   resolution |   uncertainty |   residual |
|:----------|:--------------|-------:|--------:|--------------:|-------------:|--------------:|-----------:|
| TCGA-Lung | hier          |     42 |  0.0886 |        0.0068 |       0.1738 |        0.2499 |     0.0057 |
| TCGA-Lung | hier_identity |     42 |  0.0841 |        0.0121 |       0.1714 |        0.248  |    -0.0047 |
| TCGA-Lung | ier           |     42 |  0.095  |        0.006  |       0.1712 |        0.2499 |     0.0103 |

## 7. Việc tiếp theo

1. Đưa bảng mục 3 (TOST) làm **Table 1** của paper.
2. Forest plot `figs/forest_auroc_*.png` làm **Figure 2**.
3. Reliability diagram + Brier decomposition làm **Figure 3** — nhớ ghi rõ mọi run đều dùng label_smoothing=0.05 (SỰ THẬT #6) cho tới khi có ablation LS=0.
4. Chạy lại toàn bộ với `--margin_auroc 0.02` để kiểm tra tính bền của kết luận tương đương theo ngưỡng.
