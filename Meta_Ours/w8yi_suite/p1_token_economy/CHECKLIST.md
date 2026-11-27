# P1 — Token Economy · CHECKLIST (phase-gated)

Thứ tự suite: **#1** · Rủi ro: Thấp · Framing chốt: *budget-retention benchmark trên full-coverage bags*
(KHÔNG bán "selector mới"). Xem `../docs/NOVELTY_VERDICTS.md`.

> Tiền đề: **TẦNG-0 = PASS**. Chuẩn toàn cục: `../docs/EXECUTION_ROADMAP.md §3`.

---

## P1.0 — Data ready
- [ ] Chọn cohort: **NSCLC (LUAD/LUSC)** trước → **RCC (KICH/KIRC/KIRP)** sau.
- [ ] Split patient-level k-fold; chỉ dùng `features`+`coords`; (tùy chọn lọc sample-type `01`).
- [ ] Histogram bag-size N/slide (từ T0.2) — để định nghĩa budget tuyệt đối vs tỉ lệ.
> **GATE P1.0:** split sạch; N-distribution có sẵn; ≥1 cohort sẵn sàng.

## P1.1 — Baseline sanity (full-bag)
- [ ] Full-bag CLAM, TransMIL, mean-pool linear trên NSCLC, ≥3 seed.
> **GATE P1.1:** full-bag AUROC NSCLC > **0.92** (mức quen thuộc); nếu thấp → debug pipeline trước khi đi tiếp.

## P1.2 — ★ KILL-SWITCH
- [ ] Trên NSCLC, vẽ budget curve sơ bộ cho **random** vs **k-center/FPS** vs **attention top-k** ở {10, 20, 50%}.
> **GATE P1.2 (sống/chết):**
> - Hiện tượng tồn tại: ở budget thấp (10–20%), **có ít nhất 1 chiến lược thông minh vượt random ≥1 AUC** (paired bootstrap, CI không chồng 0); **HOẶC** random đã giữ ≥95% full-bag (→ câu chuyện "ít token là đủ" vẫn publishable dạng benchmark).
> - **CONTINGENCY (fail):** nếu mọi chiến lược ≈ nhau VÀ tụt mạnh ở budget thấp → không có method story:
>   xoay sang **pure benchmark/protocol paper** (đóng góp = protocol + finding), bỏ phần "selector học được".

## P1.3 — Main method + full runs
- [ ] Learned selector (coverage + diversity + teacher-fidelity KL) trên NSCLC + RCC, full budget sweep {5,10,20,50,100%}, ≥3 seed.
- [ ] Đo efficiency: peak-mem, throughput, FLOPs theo budget.
> **GATE P1.3:** selector **≥ chiến lược tốt nhất ở P1.2** tại budget 10–20% (stat sig); giữ **≥95% full-bag AUROC ở ≤15% token** trên ≥1 cohort.

## P1.4 — Ablation + thống kê
- [ ] Tách: coverage-only / diversity-only / +teacher-fidelity; fixed-K vs tỉ lệ ρN; có/không stratify density.
- [ ] Paired bootstrap mọi cặp; report mean±std + CI.
> **GATE P1.4:** mỗi thành phần đóng góp đo được; không có thành phần nào làm xấu mà vẫn giữ.

## P1.5 — Robustness
- [ ] Stress: drop ngẫu nhiên 10–30% token; rare-region masking; fairness theo quartile của N.
- [ ] Calibration (ECE) theo budget.
> **GATE P1.5:** không sụp ở stress; báo cáo trade-off rõ; ECE không xấu bất thường ở budget thấp (hoặc giải thích được).

## P1.6 — Figures + viết + repro
- [ ] Token-economy curve; overlay chọn-token (smart vs random); bảng efficiency.
- [ ] Repro pack; review nội bộ; chọn workshop (pathology/efficient-WSI; DART fallback).
> **GATE P1.6:** bản nháp đủ đóng góp rõ + số + figure; sẵn sàng nộp.
