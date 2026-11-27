# P4 — Region-Prototype Retrieval + Atlas · CHECKLIST (phase-gated)

Thứ tự suite: **#3** · Rủi ro: Vừa · Framing chốt: *retrieval-first + region-prototype grounding ("vì sao giống")
+ atlas là sản phẩm phụ* (KHÔNG bán "atlas" đơn thuần — HPL chiếm; KHÔNG bán "retrieval" thuần — Yottixel/SISH/RetCCL chiếm).

> Tiền đề: **TẦNG-0 = PASS**. Tái dùng slide-encoder train ở P1. Hook động lực: retrieval pathology CHƯA solved
> (Alfasly top-5 F1 ~27–42%; study 2026 ~68% best).

---

## P4.0 — Data ready
- [ ] Gallery pan-cancer + benchmark family-fine (kidney/lung/breast). Định nghĩa positive/negative theo project/family.
- [ ] Split patient-level TUYỆT ĐỐI; loại mọi slide cùng participant khỏi gallery khi query (chống leakage retrieval).
> **GATE P4.0:** retrieval protocol patient-disjoint; nhãn nhiều mức (organ/family/project) sẵn sàng.

## P4.1 — Baseline sanity (retrieval)
- [ ] Mean-pool UNI2-h cosine; nearest centroid; **zero-shot FM retrieval**; (Yottixel-style nếu tái hiện).
> **GATE P4.1:** baseline tái hiện mức gần literature (top-5 F1 ~30–45% range), pipeline retrieval/ANN chạy đúng.

## P4.2 — ★ KILL-SWITCH (prototype có hơn không?)
- [ ] Trên 1 family (vd kidney triad), so region-prototype retrieval vs mean-pool cosine vs zero-shot FM.
> **GATE P4.2 (sống/chết):**
> - Region-prototype **vượt mean-pool cosine VÀ zero-shot FM** ở Recall@5/mAP (paired bootstrap, CI không chồng 0).
> - **CONTINGENCY (fail):** nếu prototype không hơn → (a) thử multi-prototype/hard-negative; (b) nếu vẫn thua →
>   xoay sang **interpretability paper thuần** (prototype-MIL diễn giải, bỏ retrieval làm trục chính) hoặc hạ P4 xuống sau P2.

## P4.3 — Main method + full runs
- [ ] ProtoSearch-MIL: prototype bank + region assignment + dual-head (slide + region) + metric learning + ANN index.
- [ ] Hard-negative theo family gần (LUAD/LUSC, KIRC/KIRP/KICH). ≥3 seed.
> **GATE P4.3:** vượt **tất cả** baseline ở Recall@1/5/10 + mAP + nDCG trên pan-cancer + ≥2 family (stat sig).

## P4.4 — Ablation + thống kê
- [ ] Có/không prototype bank; single vs multi-prototype; organ-specific vs pan-cancer; số prototype K.
> **GATE P4.4:** đóng góp từng thành phần đo được; chọn K có cơ sở.

## P4.5 — Grounding + Atlas (đóng góp diễn giải)
- [ ] Prototype purity theo nhãn; spatial compactness; stability qua 5 seed; case study top-k với overlay grounding.
- [ ] Atlas 2D (UMAP) theo organ family; kiểm prototype không bám artifact (overlay + nearest tiles).
> **GATE P4.5:** explainability proxy định lượng được (purity/stability); ≥3 case study "vì sao giống" thuyết phục.

## P4.6 — Figures + viết + repro
- [ ] Top-k retrieval + overlay (định tính ăn hình); prototype gallery; bảng Recall@k vs zero-shot FM; atlas UMAP.
- [ ] Repro pack (index code + protocol). Workshop pathology/retrieval (DART fallback).
> **GATE P4.6:** retrieval-first story rõ + số vượt baseline + grounding thuyết phục; sẵn sàng nộp.
