# P2 — Pan-cancer Hierarchical + Open-set · CHECKLIST (phase-gated)

Thứ tự suite: **#4 (cuối)** · Rủi ro: **CAO (mỏng nhất)** · Framing chốt: *safe-abstention pan-cancer 33-class*
— **open-set rejection + calibration là LÕI**, hierarchy chỉ là cơ chế phụ (PathTree đã chiếm hierarchy).

> ⚠️ **Ứng viên BỎ nếu lịch căng.** Chỉ bắt đầu khi P1/P3/P4 đã ổn. Tiền đề: **TẦNG-0 = PASS**.

---

## P2.0 — Data ready
- [ ] Toàn bộ 33 thư mục; split patient-level stratified theo leaf label.
- [ ] Taxonomy organ→family→project; **dual-protocol BRCA** (giữ split repo / gộp BRCA chuẩn GDC).
- [ ] Quyết định sample-type `11 normal`/`06 metastatic`: loại hay giữ làm OOD/auxiliary.
> **GATE P2.0:** taxonomy + mapping table công khai; split sạch; phân bố lớp (kể cả lớp hiếm) được log.

## P2.1 — Baseline sanity (flat)
- [ ] Flat CLAM, flat TransMIL, mean-pool linear; + (nếu được) linear/few-shot head trên TITAN/CHIEF-like embeddings.
> **GATE P2.1:** flat baseline đạt macro-F1 hợp lý pan-cancer; FM head chạy được để so calibration sau.

## P2.2 — ★ KILL-SWITCH (an toàn có cải thiện không?)
- [ ] Leave-family-out OOD trên 1 setup: **energy reject vs softmax confidence** (open-set AUROC, FPR@95).
- [ ] Temp-scaling: ECE trước/sau.
> **GATE P2.2 (sống/chết):**
> - Energy reject **vượt softmax** ở open-set AUROC/FPR@95 (CI không chồng) **VÀ** calibration cải thiện được (ECE giảm).
> - **CONTINGENCY (fail):** nếu energy ≈ softmax **và** calibration không nhúc nhích → **BỎ P2** (đã là bài yếu nhất),
>   hoặc hạ thành mục phụ "safe abstention" trong bài khác. Không chạy full nếu kill-switch fail.

## P2.3 — Main method + full runs
- [ ] Dual-head hierarchical (parent+leaf) + consistency loss + prototype reg + open-set head + calibration. ≥3 seed.
> **GATE P2.3:** hierarchical+reject+calib **thắng flat** ở macro-F1 (lớp hiếm) **VÀ** open-set AUROC **VÀ** ECE — phải đủ CẢ BA, không chỉ accuracy.

## P2.4 — Ablation + thống kê
- [ ] flat vs hierarchical; no-proto vs proto; softmax vs energy vs evidential; có/không calib loss; dual-protocol BRCA.
> **GATE P2.4:** mỗi đòn bẩy (hierarchy/reject/calib) đóng góp đo được; kết luận bền qua dual-protocol BRCA.

## P2.5 — OOD protocols
- [ ] ≥3 protocol: leave-family-out; sample-type ≠ 01 làm OOD; cross-family holdout. Risk-coverage curve.
> **GATE P2.5:** giảm số ca overconfident-wrong so với flat softmax rõ rệt trên các protocol.

## P2.6 — Figures + viết + repro
- [ ] Family confusion (flat vs hier); risk-coverage/FPR@95; reliability diagram; prototype lớp hiếm.
- [ ] Workshop trustworthy/OOD/uncertainty (DART fallback nếu đóng khung robustness).
> **GATE P2.6:** gói đủ hierarchy+reject+calib, không mỏng; sẵn sàng nộp — HOẶC quyết định chính thức BỎ và ghi lý do.
