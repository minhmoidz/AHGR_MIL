# P3 — Leave-One-TSS-Out DG · CHECKLIST (phase-gated)

Thứ tự suite: **#2** · Rủi ro: Vừa · Framing chốt: *public LOSO-TSS benchmark trên UNI2-h + DG baselines
+ calibration-drift theo site* (KHÔNG bán "phát hiện site bias"). Venue: **DART**.

> Tiền đề: **TẦNG-0 = PASS** (đặc biệt cần TSS histogram T0.2). ⚠️ **Verify Howard et al. 2021 trước khi viết related work.**

---

## P3.0 — Data ready
- [ ] Từ TSS histogram, chọn cohort đủ đa dạng site: GBM, LGG, BRCA_IDC, KIRC, LUAD, LUSC, UCEC, THCA.
- [ ] Loại/gộp TSS quá hiếm; định nghĩa môi trường (environment) rõ ràng; split leave-one-TSS-out + patient-disjoint.
> **GATE P3.0:** mỗi cohort chọn có **≥4–5 site đủ support** để LOSO có nghĩa; bảng support/site được log.

## P3.1 — Baseline sanity (ERM)
- [ ] ERM + CLAM/TransMIL, split patient-random (in-domain), ≥3 seed.
> **GATE P3.1:** in-domain AUROC hợp lý (≈ mức P1 cùng cohort).

## P3.2 — ★ KILL-SWITCH (site shift có THẬT sự hại?)
- [ ] (a) **Site probe:** train classifier dự đoán TSS từ slide-embedding → đo accuracy (site signal tồn tại?).
- [ ] (b) **DG gap:** ERM với split patient-random vs split leave-one-TSS-out, cùng cohort.
> **GATE P3.2 (sống/chết):**
> - Site probe **> chance** rõ rệt (embedding có encode site); **VÀ** DG gap (random − LOSO) **≥ 2 điểm AUROC HOẶC calibration drift rõ** (ECE tăng đáng kể ở unseen site).
> - **CONTINGENCY (fail):** nếu DG gap ≈ 0 **và** ECE không drift → không có vấn đề để giải:
>   (a) thử cohort khác khó hơn; (b) nếu vẫn 0 → **GỘP optimism-gap vào P1/P2** như một mục robustness, **BỎ P3 độc lập**.

## P3.3 — Main method + full runs
- [ ] DG methods: DANN, IRM, (CORAL/GroupDRO), + tùy chọn spatial-smooth. LOSO đầy đủ, ≥3 seed.
> **GATE P3.3:** ít nhất 1 method cải thiện **worst-site accuracy** so với ERM (paired bootstrap, CI không chồng 0), không mất nhiều in-domain.

## P3.4 — Ablation + thống kê
- [ ] So sánh ERM/DANN/IRM/CORAL; cường độ λ/β; số môi trường train; có/không spatial-smooth.
> **GATE P3.4:** trade-off worst-site gain vs average drop được báo cáo rõ; method thắng có ý nghĩa thống kê.

## P3.5 — Calibration-drift (endpoint NỔI BẬT của bài)
- [ ] ECE/Brier theo từng unseen site; embedding viz theo site trước/sau DG; site-probe yếu đi sau DG.
> **GATE P3.5:** chứng minh được calibration drift + (lý tưởng) method giảm drift; site-probe accuracy giảm sau invariance.

## P3.6 — Figures + viết + repro
- [ ] Optimism-gap bar (slide/patient/site split); worst-site theo method; UMAP theo site trước/sau.
- [ ] Related work CÓ Howard et al.; định vị rõ "site proxy", không claim scanner truth.
> **GATE P3.6:** đóng góp viết hẹp & sạch; related work đầy đủ; sẵn sàng nộp DART.
