# F4 — Vì sao bỏ phân rã Brier & ECE khỏi claim chính

Ngày: 2026-08-06 | nguồn: `diagnostics/data/brier_bin_sensitivity.csv` (script `diagnostics/scripts/bin_sensitivity.py`, `strategy=uniform`)

## Bảng độ nhạy số bin (Reliability, 5 fold pooled)

**TCGA-Lung**

| mode | @10 | @15 | @20 | @30 | @50 |
|---|---|---|---|---|---|
| baseline | 0.0160 | 0.0148 | 0.0155 | 0.0158 | 0.0166 |
| hier | 0.0091 | 0.0086 | 0.0092 | 0.0099 | 0.0102 |
| ier | 0.0117 | 0.0118 | 0.0126 | 0.0128 | 0.0134 |

**TCGA-ESCA**

| mode | REL_b10 | b15 | b20 | b30 | b50 |
|---|---|---|---|---|---|
| baseline | 0.0109 | 0.0110 | 0.0110 | 0.0163 | 0.0163 |
| hier | 0.0229 | 0.0269 | 0.0269 | 0.0269 | 0.0269 |
| ier | 0.0122 | 0.0124 | 0.0124 | 0.0177 | 0.0177 |

## Quan sát
- **Không hội tụ:** REL thay đổi theo số bin và không tiến về một giá trị ổn định. ESCA ier: 0.0122 (b10) → 0.0177 (b30/50) — lệch **45%**; ESCA baseline: 0.0110 (b15/20) → 0.0163 (b30/50).
- **Thứ hạng giữa các mode thay đổi theo số bin.** Lung: ở b15 hier (0.0086) tốt nhất, ier (0.0118) tệ nhất; mức chênh giữa các mode co/giãn theo bin (hier 0.0086→0.0102, ier 0.0117→0.0134). ESCA: hier b10 = 0.0229 (kém nhất) nhưng b15+ giữ 0.0269 trong khi ier b10/b15 = 0.0122-0.0124 rồi nhảy lên 0.0177 — khoảng cách giữa các mode co giãn tới 2× tuỳ bin.
- Nói chung: REL phụ thuộc mạnh vào lựa chọn bin (và cả chiến lược bin), nên **bất kỳ kết luận nào dựa trên trị tuyệt đối hoặc thứ hạng của REL đều có thể đảo ngược** chỉ bằng cách đổi n_bins.

## Kết luận
- **Phân rã Brier (Reliability/Resolution) KHÔNG dùng làm claim chính** do thiên lệch theo bin. Thay thế bằng **Cox recalibration** (slope + citl) — không phân bin, không tham số tuỳ chọn (xem `F_calibration.md`).
- **ECE** cũng dùng cùng cơ chế phân bin → **hạ xuống metric phụ**, luôn ghi kèm `n_bins` đã dùng (mặc định 15); không so sánh ECE giữa các run nếu khác `n_bins`.
- Code phân rã Brier **GIỮ NGUYÊN** (`mil_stats.brier_decomposition`, vẫn ghi `06_brier_decomposition.csv`) — chỉ dừng dùng cho claim.

*Đoạn này sẽ nằm trong Supplementary của paper: cho thấy nhóm đã kiểm tra độ nhạy bin rồi mới chuyển phương pháp.*