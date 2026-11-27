# W8Yi Suite — Master Execution Roadmap

Ngày: 2026-06-01 · Branch: `w8yi-suite` · Mô hình: phase-gated (giống HIER-MIL roadmap)

> **Luật chơi:** mỗi phase có **HARD GATE**. Không đạt gate → KHÔNG mở khóa phase sau.
> Mỗi bài có **KILL-SWITCH sớm** (phase thấp): nếu kill-switch fail → dừng/xoay ngay, đừng đổ full compute.
> Chạy theo thứ tự ưu tiên: **TẦNG-0 → P1 → P3 → P4 → P2**.

---

## §0. Cách dùng
- Tick `[x]` khi xong. Mỗi GATE phải log bằng chứng (file trong `docs/logs/` hoặc JSON) — không tick chay.
- "PASS" = đạt **tất cả** tiêu chí gate. "PARTIAL" → đọc CONTINGENCY.
- Một bài chỉ được sang phase tiếp khi phase hiện tại = PASS.

## §1. Master tracker

| | Bài | Trạng thái | Phase đang ở | Kill-switch |
|---|---|---|---|---|
| TẦNG-0 | Data audit + infra | ⬜ chưa bắt đầu | T0.1 | — |
| 1 | P1 Token Economy | 🔒 khóa (chờ T0) | — | P1.2 |
| 2 | P3 LOSO-TSS DG | 🔒 khóa | — | P3.2 |
| 3 | P4 Retrieval + Atlas | 🔒 khóa | — | P4.2 |
| 4 | P2 Pan-cancer Open-set | 🔒 khóa | — | P2.2 |

Cập nhật bảng này mỗi lần đổi trạng thái.

---

## §2. TẦNG-0 — Data audit + hạ tầng (GATE chung, mở khóa MỌI bài)

**Không bài nào chạy được nếu TẦNG-0 chưa PASS.**

- [ ] **T0.1** Crawl toàn bộ H5 filename của W8Yi → bảng số THẬT (không tin README).
- [ ] **T0.2** Parse barcode: `case=[:12]`, `TSS=[5:7]`, `sample_type=[13:15]`. Xuất:
  unique-patient count/cohort, **TSS histogram/cohort (cho P3)**, sample-type dist, **bag-size N dist (cho P1)**.
- [ ] **T0.3** Sinh split patient-level k-fold (mọi bài) + leave-one-TSS-out (P3). Mọi split patient-disjoint.
- [ ] **T0.4** Port `common/eval/` (AUROC/AUPRC/macro-F1/ECE/Brier + bootstrap + DeLong) từ HIER-MIL — copy, không import.
- [ ] **T0.5** Baseline zoo chạy được: CLAM, TransMIL (+ ABMIL). Smoke trên 1 cohort.

> **HARD GATE T0:**
> - Leakage check = **0 vi phạm** mọi cohort × fold (patient-disjoint) — log bắt buộc.
> - Số slide đếm thực khớp crawl; số patient < số slide (xác nhận multi-slide/case).
> - Baseline sanity: ≥1 cohort cho AUROC hợp lý (NSCLC > 0.90).
> - **CONTINGENCY:** nếu cohort thiếu TSS đa dạng → loại khỏi P3 danh sách; nếu README sai lệch lớn so với crawl → ghi vào "data audit" của mọi paper.

---

## §3. Chuẩn chất lượng toàn cục (áp cho cả 4, kiểm ở mỗi gate liên quan)
- Split **patient-level**, công khai file split.
- **≥3 seed**, report mean±std + **bootstrap 95% CI**.
- So sánh thống kê: **paired bootstrap / DeLong**; KHÔNG tuyên bố "thắng" nếu CI chồng 0.
- **Luôn báo ECE + Brier** (calibration).
- Baseline cùng feature / cùng split / cùng tuning budget.
- Ablation chứng minh từng thành phần.
- Repro pack: code + splits + configs + raw JSON.

## §4. Template phase chung (mỗi bài cụ thể hóa trong CHECKLIST riêng)
```
Pn.0 Data ready (subset + label của bài)        GATE: split sạch, phân bố hợp lệ
Pn.1 Baseline sanity                            GATE: baseline reproduce mức kỳ vọng
Pn.2 KILL-SWITCH (tín hiệu sống/chết sớm)       GATE: hiện tượng cốt lõi tồn tại → mới đi tiếp
Pn.3 Main method / full runs                    GATE: vượt baseline mạnh nhất (stat sig)
Pn.4 Ablation + thống kê                        GATE: mỗi thành phần đóng góp, CI không chồng
Pn.5 Robustness / calibration / paper-specific  GATE: đạt endpoint phụ
Pn.6 Figures + viết + repro pack + review nội bộ GATE: sẵn sàng nộp
```

## §5. Kill-switch — triết lý
Mỗi bài có **một câu hỏi sống/chết** trả lời được bằng compute nhỏ (1 cohort, baseline). Nếu fail:
- **P1:** smart-selection ≈ random ở mọi budget → không có method story.
- **P3:** DG gap ≈ 0 (site không hại) → không có vấn đề để giải.
- **P4:** prototype-retrieval không vượt mean-pool cosine + zero-shot FM → không có đóng góp.
- **P2:** open-set energy không vượt softmax VÀ calibration không cải thiện → bài chết (vốn đã mỏng nhất).

→ Fail kill-switch = **dừng hoặc xoay góc**, không chạy full. Xem CONTINGENCY trong từng CHECKLIST.

## §6. Thứ tự & lý do
1. **P1 trước** — rẻ, validate toàn bộ harness tầng-0.
2. **P3** — tái dùng split, kill-switch rẻ (probe TSS + ERM LOSO).
3. **P4** — tái dùng encoder P1, kill-switch là retrieval baseline.
4. **P2 cuối** — mỏng nhất; chỉ làm khi 3 bài kia ổn, sẵn sàng BỎ nếu lịch căng.

Checklist chi tiết: `p1_token_economy/CHECKLIST.md`, `p3_domain_generalization/CHECKLIST.md`,
`p4_prototype_retrieval/CHECKLIST.md`, `p2_pancancer_openset/CHECKLIST.md`.
