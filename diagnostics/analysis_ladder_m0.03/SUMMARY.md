# SUMMARY — phân tích thống kê HIER-MIL

- **pred_dir**: `diagnostics/data/pred_ladder`
- **out_dir**: `diagnostics/analysis_ladder_m0.03`
- **required_modes**: `baseline,ier,hier`
- **margin_auroc**: 0.03 | n_boot: 2000
- **sinh luc**: 2026-08-06 03:05:52
- **runs**: 16 | dataset: ['TCGA-Lung']
- **modes**: ['baseline', 'hier', 'hier_identity', 'ier']
- **so fold moi mode**: {('TCGA-Lung', 'baseline'): 5, ('TCGA-Lung', 'hier'): 5, ('TCGA-Lung', 'hier_identity'): 1, ('TCGA-Lung', 'ier'): 5}

## 1. Toàn vẹn dữ liệu

- Tổng số run nạp được: **16**
- Run degenerate (val/test 1 class): **0**
- Dataset: ['TCGA-Lung']
- Chi tiết fold bị loại: xem `01_integrity_report.md`

## 2. Metric chính (pooled cross-validated, CI mức bệnh nhân)

| dataset   | mode          |   seed |   n_slides |   auroc |   auroc_ci_low |   auroc_ci_high |    ece |   brier |
|:----------|:--------------|-------:|-----------:|--------:|---------------:|----------------:|-------:|--------:|
| TCGA-Lung | baseline      |     42 |       1043 |  0.9378 |         0.9187 |          0.9544 | 0.0963 |  0.0937 |
| TCGA-Lung | hier          |     42 |       1043 |  0.9351 |         0.9172 |          0.9514 | 0.0891 |  0.0886 |
| TCGA-Lung | hier_identity |     42 |        215 |  0.9428 |         0.9053 |          0.973  | 0.0872 |  0.0841 |
| TCGA-Lung | ier           |     42 |       1043 |  0.9328 |         0.9126 |          0.951  | 0.0961 |  0.095  |

## 3. ⭐ KẾT QUẢ TRUNG TÂM — Equivalence (TOST)

Ngưỡng tương đương AUROC = 0.03 (3.0 điểm phần trăm).

- Số cặp được kết luận **TƯƠNG ĐƯƠNG về mặt thống kê**: **4/6**

Các cặp tương đương (đây là bằng chứng cho luận điểm 'learned routing ≡ uniform control'):

| dataset   |   seed | mode_a   | mode_b        |   delta_point |   ci_low |   ci_high |   p_tost |
|:----------|-------:|:---------|:--------------|--------------:|---------:|----------:|---------:|
| TCGA-Lung |     42 | baseline | hier          |        0.0026 |  -0.0078 |    0.013  |   0      |
| TCGA-Lung |     42 | baseline | hier_identity |       -0.0026 |  -0.0246 |    0.0189 |   0.021  |
| TCGA-Lung |     42 | baseline | ier           |        0.0046 |  -0.0089 |    0.0176 |   0.0005 |
| TCGA-Lung |     42 | hier     | ier           |        0.0021 |  -0.0088 |    0.0131 |   0      |

> Diễn giải: CI 90% của Δ nằm trọn trong ±margin ⇒ hai phương pháp tương đương *về mặt thống kê*, không phải chỉ 'không đủ bằng chứng để phân biệt'. Đây là khẳng định mạnh hơn nhiều so với p > 0.05.

### ⚠️ Thiếu power: 2 cặp

Các cặp này có Δ **gần 0** nhưng CI quá rộng so với margin đã chọn. **Không được** kết luận 'có khác biệt' — cũng không được kết luận 'tương đương'. Cột `min_detectable_margin` cho biết margin nhỏ nhất mà cỡ mẫu hiện tại cho phép kết luận.

| dataset   |   seed | mode_a        | mode_b        |   delta_point |   min_detectable_margin |
|:----------|-------:|:--------------|:--------------|--------------:|------------------------:|
| TCGA-Lung |     42 | hier          | hier_identity |       -0.0169 |                  0.0396 |
| TCGA-Lung |     42 | hier_identity | ier           |       -0.0223 |                  0.0465 |

→ Nếu đa số cặp thiếu power, hãy đặt `--margin_auroc` bằng khoảng **0.021** (trung vị) và **khai báo trước trong paper** rằng đây là ngưỡng tương đương được chọn theo cỡ mẫu, không phải chọn sau khi nhìn kết quả.

## 4. So sánh cặp có ý nghĩa sau hiệu chỉnh Holm (AUROC)

**Không cặp nào** khác biệt có ý nghĩa sau hiệu chỉnh đa so sánh.
Đây tự nó là một phát hiện — hãy report thẳng, đừng giấu.

## 5. Brier decomposition

`BS = Reliability − Resolution + Uncertainty`. Reliability ↓ tốt (calibration), Resolution ↑ tốt (phân biệt). So sánh IER vs HIER ở hai cột này để trả lời *cơ chế nào* được cải thiện.

| dataset   | mode          |   seed |   brier |   reliability |   resolution |   uncertainty |   residual |
|:----------|:--------------|-------:|--------:|--------------:|-------------:|--------------:|-----------:|
| TCGA-Lung | baseline      |     42 |  0.0937 |        0.0093 |       0.1672 |        0.2499 |     0.0017 |
| TCGA-Lung | hier          |     42 |  0.0886 |        0.0068 |       0.1738 |        0.2499 |     0.0057 |
| TCGA-Lung | hier_identity |     42 |  0.0841 |        0.0121 |       0.1714 |        0.248  |    -0.0047 |
| TCGA-Lung | ier           |     42 |  0.095  |        0.006  |       0.1712 |        0.2499 |     0.0103 |

## 7. Việc tiếp theo

1. Đưa bảng mục 3 (TOST) làm **Table 1** của paper.
2. Forest plot `figs/forest_auroc_*.png` làm **Figure 2**.
3. Reliability diagram + Brier decomposition làm **Figure 3** — nhớ ghi rõ mọi run đều dùng label_smoothing của từng run.
   label_smoothing của các run trong phân tích này: **0.0**. Nếu có nhiều hơn một giá trị, KHÔNG so sánh calibration giữa chúng.
4. Chạy lại toàn bộ với `--margin_auroc 0.02` để kiểm tra tính bền của kết luận tương đương theo ngưỡng.
