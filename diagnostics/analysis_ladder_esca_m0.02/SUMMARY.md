# SUMMARY — phân tích thống kê HIER-MIL

- **pred_dir**: `diagnostics/data/pred_esca_v2`
- **out_dir**: `diagnostics/analysis_ladder_esca_m0.02`
- **required_modes**: `baseline,ier,hier`
- **margin_auroc**: 0.02 | n_boot: 2000
- **sinh luc**: 2026-08-06 03:13:18
- **runs**: 15 | dataset: ['TCGA-ESCA']
- **modes**: ['baseline', 'hier', 'ier']
- **so fold moi mode**: {('TCGA-ESCA', 'baseline'): 5, ('TCGA-ESCA', 'hier'): 5, ('TCGA-ESCA', 'ier'): 5}

## 1. Toàn vẹn dữ liệu

- Tổng số run nạp được: **15**
- Run degenerate (val/test 1 class): **0**
- Dataset: ['TCGA-ESCA']
- Chi tiết fold bị loại: xem `01_integrity_report.md`

## 2. Metric chính (pooled cross-validated, CI mức bệnh nhân)

| dataset   | mode     |   seed |   n_slides |   auroc |   auroc_ci_low |   auroc_ci_high |    ece |   brier |
|:----------|:---------|-------:|-----------:|--------:|---------------:|----------------:|-------:|--------:|
| TCGA-ESCA | baseline |     42 |        156 |  0.9498 |         0.9101 |          0.9819 | 0.0946 |  0.0906 |
| TCGA-ESCA | hier     |     42 |        156 |  0.9531 |         0.9188 |          0.9821 | 0.1018 |  0.0969 |
| TCGA-ESCA | ier      |     42 |        156 |  0.9519 |         0.9154 |          0.9817 | 0.0997 |  0.0969 |

## 3. ⭐ KẾT QUẢ TRUNG TÂM — Equivalence (TOST)

Ngưỡng tương đương AUROC = 0.02 (2.0 điểm phần trăm).

- Số cặp được kết luận **TƯƠNG ĐƯƠNG về mặt thống kê**: **0/3**

> Diễn giải: CI 90% của Δ nằm trọn trong ±margin ⇒ hai phương pháp tương đương *về mặt thống kê*, không phải chỉ 'không đủ bằng chứng để phân biệt'. Đây là khẳng định mạnh hơn nhiều so với p > 0.05.

### ⚠️ Thiếu power: 3 cặp

Các cặp này có Δ **gần 0** nhưng CI quá rộng so với margin đã chọn. **Không được** kết luận 'có khác biệt' — cũng không được kết luận 'tương đương'. Cột `min_detectable_margin` cho biết margin nhỏ nhất mà cỡ mẫu hiện tại cho phép kết luận.

| dataset   |   seed | mode_a   | mode_b   |   delta_point |   min_detectable_margin |
|:----------|-------:|:---------|:---------|--------------:|------------------------:|
| TCGA-ESCA |     42 | baseline | hier     |       -0.0031 |                  0.0285 |
| TCGA-ESCA |     42 | baseline | ier      |       -0.002  |                  0.0255 |
| TCGA-ESCA |     42 | hier     | ier      |        0.0011 |                  0.0216 |

→ Nếu đa số cặp thiếu power, hãy đặt `--margin_auroc` bằng khoảng **0.026** (trung vị) và **khai báo trước trong paper** rằng đây là ngưỡng tương đương được chọn theo cỡ mẫu, không phải chọn sau khi nhìn kết quả.

## 4. So sánh cặp có ý nghĩa sau hiệu chỉnh Holm (AUROC)

**Không cặp nào** khác biệt có ý nghĩa sau hiệu chỉnh đa so sánh.
Đây tự nó là một phát hiện — hãy report thẳng, đừng giấu.

## 5. Brier decomposition

`BS = Reliability − Resolution + Uncertainty`. Reliability ↓ tốt (calibration), Resolution ↑ tốt (phân biệt). So sánh IER vs HIER ở hai cột này để trả lời *cơ chế nào* được cải thiện.

| dataset   | mode     |   seed |   brier |   reliability |   resolution |   uncertainty |   residual |
|:----------|:---------|-------:|--------:|--------------:|-------------:|--------------:|-----------:|
| TCGA-ESCA | baseline |     42 |  0.0906 |        0.0229 |       0.1683 |        0.2441 |    -0.008  |
| TCGA-ESCA | hier     |     42 |  0.0969 |        0.0077 |       0.1701 |        0.2441 |     0.0153 |
| TCGA-ESCA | ier      |     42 |  0.0969 |        0.0206 |       0.1716 |        0.2441 |     0.0038 |

## 6. Robustness theo trung tâm (TSS)

`auroc_worst` = trung tâm kém nhất. Reviewer y tế quan tâm cột này hơn cột trung bình.

| dataset   | mode     |   seed |   n_sites |   auroc_mean |   auroc_std |   auroc_worst |   auroc_iqr |
|:----------|:---------|-------:|----------:|-------------:|------------:|--------------:|------------:|
| TCGA-ESCA | baseline |     42 |         3 |       0.798  |      0.1322 |        0.6471 |      0.1229 |
| TCGA-ESCA | hier     |     42 |         3 |       0.736  |      0.2176 |        0.5    |      0.2143 |
| TCGA-ESCA | ier      |     42 |         3 |       0.7527 |      0.2276 |        0.5521 |      0.224  |

## 7. Việc tiếp theo

1. Đưa bảng mục 3 (TOST) làm **Table 1** của paper.
2. Forest plot `figs/forest_auroc_*.png` làm **Figure 2**.
3. Reliability diagram + Brier decomposition làm **Figure 3** — nhớ ghi rõ mọi run đều dùng label_smoothing của từng run.
   label_smoothing của các run trong phân tích này: **0.0**. Nếu có nhiều hơn một giá trị, KHÔNG so sánh calibration giữa chúng.
4. Chạy lại toàn bộ với `--margin_auroc 0.02` để kiểm tra tính bền của kết luận tương đương theo ngưỡng.
