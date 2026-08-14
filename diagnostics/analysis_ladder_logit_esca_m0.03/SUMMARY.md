# SUMMARY — phân tích thống kê HIER-MIL

- **pred_dir**: `diagnostics/data/pred_logits_repro`
- **out_dir**: `diagnostics/analysis_ladder_logit_esca_m0.03`
- **required_modes**: `baseline,ier`
- **margin_auroc**: 0.03 | n_boot: 2000
- **sinh luc**: 2026-08-06 12:26:59
- **runs**: 25 | dataset: ['TCGA-ESCA', 'TCGA-Lung']
- **modes**: ['baseline', 'hier', 'ier']
- **so fold moi mode**: {('TCGA-ESCA', 'baseline'): 5, ('TCGA-ESCA', 'ier'): 5, ('TCGA-Lung', 'baseline'): 5, ('TCGA-Lung', 'hier'): 5, ('TCGA-Lung', 'ier'): 5}

## 1. Toàn vẹn dữ liệu

- Tổng số run nạp được: **25**
- Run degenerate (val/test 1 class): **0**
- Dataset: ['TCGA-ESCA', 'TCGA-Lung']
- Chi tiết fold bị loại: xem `01_integrity_report.md`

## 2. Metric chính (pooled cross-validated, CI mức bệnh nhân)

| dataset   | mode     |   seed |   n_slides |   auroc |   auroc_ci_low |   auroc_ci_high |    ece |   brier |
|:----------|:---------|-------:|-----------:|--------:|---------------:|----------------:|-------:|--------:|
| TCGA-ESCA | baseline |     42 |        156 |  0.9465 |         0.9031 |          0.9819 | 0.0946 |  0.0906 |
| TCGA-ESCA | ier      |     42 |        156 |  0.9532 |         0.9179 |          0.982  | 0.0997 |  0.0969 |
| TCGA-Lung | baseline |     42 |       1043 |  0.9393 |         0.9203 |          0.9557 | 0.0963 |  0.0937 |
| TCGA-Lung | hier     |     42 |       1043 |  0.9413 |         0.9241 |          0.9567 | 0.0891 |  0.0886 |
| TCGA-Lung | ier      |     42 |       1043 |  0.9317 |         0.9112 |          0.9504 | 0.0961 |  0.095  |

## 3. ⭐ KẾT QUẢ TRUNG TÂM — Equivalence (TOST)

Ngưỡng tương đương AUROC = 0.03 (3.0 điểm phần trăm).

- Số cặp được kết luận **TƯƠNG ĐƯƠNG về mặt thống kê**: **3/4**

Các cặp tương đương (đây là bằng chứng cho luận điểm 'learned routing ≡ uniform control'):

| dataset   |   seed | mode_a   | mode_b   |   delta_point |   ci_low |   ci_high |   p_tost |
|:----------|-------:|:---------|:---------|--------------:|---------:|----------:|---------:|
| TCGA-Lung |     42 | baseline | hier     |       -0.0023 |  -0.0137 |    0.0086 |   0      |
| TCGA-Lung |     42 | baseline | ier      |        0.0072 |  -0.0069 |    0.0214 |   0.005  |
| TCGA-Lung |     42 | hier     | ier      |        0.0096 |  -0.0006 |    0.0202 |   0.0005 |

> Diễn giải: CI 90% của Δ nằm trọn trong ±margin ⇒ hai phương pháp tương đương *về mặt thống kê*, không phải chỉ 'không đủ bằng chứng để phân biệt'. Đây là khẳng định mạnh hơn nhiều so với p > 0.05.

### ⚠️ Thiếu power: 1 cặp

Các cặp này có Δ **gần 0** nhưng CI quá rộng so với margin đã chọn. **Không được** kết luận 'có khác biệt' — cũng không được kết luận 'tương đương'. Cột `min_detectable_margin` cho biết margin nhỏ nhất mà cỡ mẫu hiện tại cho phép kết luận.

| dataset   |   seed | mode_a   | mode_b   |   delta_point |   min_detectable_margin |
|:----------|-------:|:---------|:---------|--------------:|------------------------:|
| TCGA-ESCA |     42 | baseline | ier      |       -0.0066 |                  0.0328 |

→ Nếu đa số cặp thiếu power, hãy đặt `--margin_auroc` bằng khoảng **0.021** (trung vị) và **khai báo trước trong paper** rằng đây là ngưỡng tương đương được chọn theo cỡ mẫu, không phải chọn sau khi nhìn kết quả.

## 4. So sánh cặp có ý nghĩa sau hiệu chỉnh Holm (AUROC)

**Không cặp nào** khác biệt có ý nghĩa sau hiệu chỉnh đa so sánh.
Đây tự nó là một phát hiện — hãy report thẳng, đừng giấu.

## 5. Brier decomposition

`BS = Reliability − Resolution + Uncertainty`. Reliability ↓ tốt (calibration), Resolution ↑ tốt (phân biệt). So sánh IER vs HIER ở hai cột này để trả lời *cơ chế nào* được cải thiện.

| dataset   | mode     |   seed |   brier |   reliability |   resolution |   uncertainty |   residual |
|:----------|:---------|-------:|--------:|--------------:|-------------:|--------------:|-----------:|
| TCGA-ESCA | baseline |     42 |  0.0906 |        0.0233 |       0.1687 |        0.2441 |    -0.008  |
| TCGA-ESCA | ier      |     42 |  0.0969 |        0.0216 |       0.1725 |        0.2441 |     0.0038 |
| TCGA-Lung | baseline |     42 |  0.0937 |        0.0095 |       0.1674 |        0.2499 |     0.0017 |
| TCGA-Lung | hier     |     42 |  0.0886 |        0.0069 |       0.174  |        0.2499 |     0.0057 |
| TCGA-Lung | ier      |     42 |  0.095  |        0.0061 |       0.1713 |        0.2499 |     0.0103 |

## 6. Robustness theo trung tâm (TSS)

`auroc_worst` = trung tâm kém nhất. Reviewer y tế quan tâm cột này hơn cột trung bình.

| dataset   | mode     |   seed |   n_sites |   auroc_mean |   auroc_std |   auroc_worst |   auroc_iqr |
|:----------|:---------|-------:|----------:|-------------:|------------:|--------------:|------------:|
| TCGA-ESCA | baseline |     42 |         3 |        0.798 |      0.1322 |        0.6471 |      0.1229 |
| TCGA-ESCA | ier      |     42 |         3 |        0.77  |      0.2056 |        0.6042 |      0.1979 |

## 7. Việc tiếp theo

1. Đưa bảng mục 3 (TOST) làm **Table 1** của paper.
2. Forest plot `figs/forest_auroc_*.png` làm **Figure 2**.
3. Reliability diagram + Brier decomposition làm **Figure 3** — nhớ ghi rõ mọi run đều dùng label_smoothing của từng run.
   label_smoothing của các run trong phân tích này: **0.0**. Nếu có nhiều hơn một giá trị, KHÔNG so sánh calibration giữa chúng.
4. Chạy lại toàn bộ với `--margin_auroc 0.02` để kiểm tra tính bền của kết luận tương đương theo ngưỡng.
