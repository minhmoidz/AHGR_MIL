# P1 — Token Economy: How Many Tiles Do You Really Need?

> **Một câu:** W8Yi là release duy nhất giữ **toàn bộ** tissue tile; bài này hỏi "có cần tất cả không"
> và đưa ra một **method chọn token budget-aware** giữ gần nguyên hiệu năng ở 5–20% tile.

Trục: **Efficiency** · Venue: COMPAYL / MILLanD (MICCAI WS) · Rủi ro: **Thấp** · Thứ tự: **làm trước (validate pipeline)**

---

## 1. Vấn đề & vì sao chỉ W8Yi làm được
Release UNI2-h chính thức (MahmoodLab) đã subsample tile. W8Yi giữ **all detected tissue tiles**
→ lần đầu có thể trả lời sạch câu hỏi: *với full-coverage bag, phần token nào thực sự mang tín hiệu
slide-level, và ta có thể bỏ bao nhiêu mà không mất hiệu năng?* Đây là câu hỏi **data-centric** gắn
chặt đúng điểm khác biệt của dataset → reviewer không hỏi được "sao không dùng release chính thức".

## 2. Đóng góp (rõ ràng)
1. **Nghiên cứu token-budget hệ thống đầu tiên** trên một full-coverage public foundation-feature release,
   trên cả task binary (NSCLC) lẫn multi-class (RCC), với 3 backbone MIL.
2. **Budget-aware token selection** mới: kết hợp **spatial coverage** (farthest-point trên `coords`)
   + **feature diversity** (k-center / DPP-lite trên embedding) + tuỳ chọn **attention warm-start**.
   Mục tiêu: thắng random / uniform-spatial / attention-only ở budget 5–20%.
3. **Token-economy curve + khuyến nghị thực dụng**: budget khuyến nghị theo loại task + lợi ích
   memory/throughput (số liệu FLOPs/peak-mem/throughput cụ thể).

## 3. Method
- **Backbone**: ABMIL, CLAM, TransMIL (cùng feature 1536-d, cùng split, cùng tuning budget).
- **Chiến lược chọn token** (so sánh):
  - `random` (baseline yếu)
  - `uniform-spatial` (lưới đều trên `coords`)
  - `attention-warmstart` (train full → chọn top-attention → retrain ở budget)
  - `fps-coords` (farthest-point sampling phủ không gian)
  - `kcenter-feat` (k-center trên embedding, phủ đa dạng đặc trưng)
  - **`hybrid` (đề xuất)**: coverage không gian + đa dạng đặc trưng (+ stratify theo mật độ mô)
- **Stratified sampling theo tissue density** để tránh làm class imbalance nặng thêm (pitfall đã biết).

## 4. Dữ liệu
- **NSCLC**: LUAD (531) + LUSC (512) — binary subtype. *(Đã có pipeline từ HIER-MIL → khởi động nhanh nhất.)*
- **RCC**: KICH (109) + KIRC (519) + KIRP (296) — 3-class.
- Split patient-level k-fold. Chỉ dùng `features` + `coords`.

## 5. Metric & tiêu chí thành công
- **Chính**: AUROC, AUPRC, macro-F1, ECE vs budget {5, 10, 20, 50, 100%}.
- **Efficiency**: peak GPU mem, throughput (slides/s), FLOPs ở mỗi budget.
- **Thành công nếu**: giữ **≥95% AUROC** của full-bag khi dùng **≤15%** token, **và** `hybrid` vượt
  `random` ≥1–2 điểm AUC ở budget thấp (paired bootstrap, CI không chồng 0).

## 6. Ablation & sanity
- Budget 5/10/20/50/100%; ≥3 seed (variance band).
- Có/không stratify theo density.
- Coverage-only vs diversity-only vs hybrid (tách đóng góp từng nhánh).
- LUAD/LUSC trước → RCC để kiểm tra tổng quát hoá sang multi-class.

## 7. Rủi ro & giảm thiểu
| Rủi ro | Giảm thiểu |
|---|---|
| Bị xem "benchmark thuần" | `hybrid` **phải thắng** + finding crisp ("≤15% token đủ"); đóng góp method nằm ở sampler. |
| Subtype dễ → bão hoà ở 100% | Thêm RCC; báo cáo cả ECE (calibration thường xấu đi ở budget thấp → câu chuyện hay). |
| Sampling làm lệch lớp | Stratified token sampling theo density. |

## 8. Figure chủ lực
- Token-economy curve (AUROC vs % token, từng strategy).
- Overlay minh hoạ token được chọn bởi `hybrid` vs `random` (dùng QC overlay).
- Bảng efficiency (mem/throughput/FLOPs).
