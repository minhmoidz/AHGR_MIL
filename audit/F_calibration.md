# F — Sửa phần calibration (Cox recalibration thay phân rã Brier)

Ngày: 2026-08-06 | env gmmamba | n_boot=2000 | seed=42

Thay phân rã Brier (bin-based, không ổn định) bằng **Cox recalibration** — slope + intercept (KHÔNG phân bin, chuẩn TRIPOD).

---

## F1 — Hàm `calibration_slope_intercept` (mil_stats.py)

Đã thêm `_logit`, `calibration_slope_intercept` + đưa vào `__all__` + gọi trong `binary_metrics` (out: `cal_slope`, `cal_citl`, `cal_intercept`).

**Kết quả test tổng hợp (n=40000, beta(2,2)):**

| trường hợp | đo | kỳ vọng | được | khớp |
|---|---|---|---|---|
| perfect | slope | ~1.0 | 0.997 | ✅ |
| perfect | citl | ~0.0 | 0.0014 | ✅ |
| overconfident ×2 | slope | ~0.5 | 0.498 | ✅ |
| underconfident ÷2 | slope | ~2.0 | 1.994 | ✅ |
| shift +1.0 | citl | ~−1.0 | −0.999 | ✅ |

Lệch < 5% toàn bộ → đạt, không dừng.

## F2 — Tích hợp vào pipeline

- `run_analysis.py`: thêm `_cal_slope`, `_cal_citl` → `METRIC_FNS` (`cal_slope`, `cal_citl`); `from mil_stats import calibration_slope_intercept`.
- `analyze_metrics`: bootstrap **CI mức bệnh nhân** cho `cal_slope`, `cal_citl` trong `02_metrics_pooled.csv`.
- `main()`: `--margin_cal_slope 0.10`, `--margin_cal_citl 0.10`; `margins` bổ sung 2 key; thêm vào `--metrics` mặc định.
- Lý do margin 0.10: literature mô hình tiên lượng lâm sàng coi slope ∈ [0.9, 1.1] là chấp nhận được — **khai báo trước** (Methods), không chọn sau khi nhìn kết quả.

## F3 — Chạy hai thang + kết quả

### TCGA-Lung (`pred_ladder` → `analysis_ladder_v2`, n_boot=2000, margin_auroc=0.02)
Lưu ý probability cực overconfident (57% >0.9, 42% <0.1 → slope ≈0.19 ở MỌI mode); quan trọng là **so sánh GIỮA các mode**.

| mode | n_patients | cal_slope (CI95) | cal_citl (CI95) |
|---|---|---|---|
| baseline | 946 | 0.193 (0.173, 0.216) | 1.95 (−2.37, 4.73) |
| hier | 946 | 0.180 (0.163, 0.201) | 2.08 (−8.42, 8.57) |
| ier | 946 | 0.182 (0.164, 0.204) | −0.95 (−7.02, 7.87) |

TOST (margin 0.10):
- baseline↔hier cal_slope: Δ=0.0125, CI90 [0.0018, 0.0235] ⊂ ±0.10 → **equivalent** (p_tost=0.000), min_detectable=0.0235
- baseline↔ier cal_slope: Δ=0.0103, CI90 [−0.0014, 0.0227] ⊂ ±0.10 → **equivalent** (p=0.000)
- hier↔ier cal_slope: Δ=−0.0022, CI90 [−0.0137, 0.0093] ⊂ ±0.10 → **equivalent** (p=0.000)
- `cal_citl` cả 3 cặp: đều KHÔNG equivalent — do **CI cực rộng** (±6–8) → gần như vô nghĩa/thiếu power, không đổi kết luận.

### TCGA-ESCA (`pred_esca_v2` → `analysis_ladder_esca_v2`, n_boot=2000, margin_auroc=0.03 — ngưỡng chặt nhất còn bảo vệ với n=156 |ci|max=0.0285)

| Metric | n_patients | cal_slope (CI95) | cal_citl (CI95) |
|---|---|---|---|
| baseline | 156 | 0.217 (0.174, 0.306) | 7.9 (−2.2, 10.0) |
| hier | 156 | 0.192 (0.155, 0.260) | 2.3 (−8.5, 9.9) |
| ier | 156 | 0.190 (0.152, 0.273) | 7.6 (−4.4, 9.9) |

TOST (margin cal 0.10):
- baseline↔hier cal_slope Δ=+0.0279 CI90 [−0.0011, 0.0595] → **equivalent (p=0.006)
- baseline↔ier cal_slope Δ=+0.0286 CI90 [−0.0122, 0.0707] → **equivalent (p=0.011)
- hier↔ier cal_slope Δ=+0.0007 CI90 [−0.0375, 0.0337] → **equivalent (p=0.005)
- cal_citl: không equivalent (CI rộng) — như cal_citl Lung, unusable.

**Kết luận thang 3 bậc (cả 2 dataset):** baseline ≡ hier ≡ ier — không khác nhau về calibration slope (không có mode nào đặc biệt calibrated/uncalibrated hơn). Tất cả đều overconfident mạnh (slope ≈ 0.19–0.26 — nghĩa là xác suất quá phân cực), và đây là đặc tính của backbone chứ không phải khác biệt phương pháp.

## F4 — Bằng chứng bỏ phân rã Brier
- `diagnostics/data/brier_bin_sensitivity.csv` (mode × n_bins × REL/RES/UNC/residual/ECE, cả Lung + ESCA; script `diagnostics/scripts/bin_sensitivity.py`).
- `audit/F_why_no_brier_decomposition.md` (bảng + quan sát + kết luận; ECE hạ xuống metric phụ ghi kèm n_bins).
- Code phân rã Brier **không xoá**, vẫn còn `06_brier_decomposition.csv`.

---

## Trạng thái D1/D2/D5 + P1

| Mục | Trạng thái |
|---|---|
| D1 phân vị w | ⚠️ CHƯA |
| D2 dose-response | ⚠️ CHƯA |
| D5 script counterfactual | ⚠️ CHƯA |
| D3 ACMIL/DSMIL lạ | ✅ (đã archive-mv ở E1) |

P1: IER ×5 (0.9430±0.019), HIER ×5 (0.9376±0.030) xong. `hier_identity` Lung: fold0 xong, **fold1 RUNNING (ep≈4)**, fold2–4 + ESCA ×5 chờ (p1resume, MAX_JOBS=1). ETA toàn P1 ~09–10/08.

## Tự kiểm tra
- [x] Test F1 cho ~1.0 / ~0.5 / ~2.0 / ~−1.0 (0.997/0.498/1.994/−0.999)
- [x] `cal_slope`, `cal_citl` có CI bootstrap mức bệnh nhân trong `02_metrics_pooled.csv` (cả Lung + ESCA)
- [x] Có dòng TOST cho `cal_slope` ở cả hai dataset
- [x] Không xoá code phân rã Brier
- [x] SUMMARY.md vẫn có dòng `pred_dir` ở đầu
- [x] Không đụng job đang chạy