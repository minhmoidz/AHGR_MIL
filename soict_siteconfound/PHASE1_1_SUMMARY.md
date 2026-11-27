# PHASE 1.1 — SUMMARY (trước / sau)

Ngày: 2026-09-13. Phạm vi: đóng 8 lỗi còn sót sau Phase 1 (P11–P18) + 1 hệ quả phát sinh
trong lúc sửa (P19, tràn trang). **Không** triển khai Phase 2 / Phase 2A.
Chi tiết từng mục: `PHASE1_1_TRACKER.md`.

---

## 1. Bảng trước / sau (số đo, không phải mô tả)

| Hạng mục | Trước (snapshot `pre_phase1_1_20260913`) | Sau | Ghi chú |
|---|---|---|---|
| `manuscript/paper.tex` | 32 880 ký tự | 33 466 | +586; 584 dòng khác |
| `manuscript/theory_revised.tex` | 8 445 | 10 303 | +1 858; 145 dòng khác |
| `manuscript/abstract_revised.tex` | 2 308 | 2 454 | +146; 2 dòng khác |
| `PROOFS.md` | không có | 9 762 ký tự | chứng minh đầy đủ cho Prop. 1 / Thm. `thm:pairwise` |
| `pairwise_bounds_engine.py` | — | 224 dòng khác | thêm `fold_aggregated_pairwise_bounds` |
| `run_pilot_study.py` | — | 66 dòng khác | đổi sang estimand theo fold + xuất audit |
| `run_extended_experiments.py` | — | 63 dòng khác | đồng bộ estimand |
| Unit test | 142 pass | **150 pass** (0 fail) | +8 test mới |
| PDF | 15 trang, nội dung chính hết trang 12 | 15 trang, nội dung chính hết trang 12 | giữ nguyên tuân thủ |
| `??` trong `paper.log` / PDF | 0 | 0 | |

**8 test mới** (tất cả trong `test_pairwise_bounds.py`):
`test_fold_aggregated_bounds_combine_per_fold_envelopes`,
`test_fold_aggregated_bounds_require_a_fold_column`,
`test_fold_assignment_disagreement_fails_closed`,
`test_pairwise_envelope_width_is_twice_the_missing_mass`,
`test_diagonal_achievable_set_already_attains_both_endpoints`,
`test_per_cell_disagreement_need_not_break_identification`,
`test_pairwise_fold_audit_artifact_is_self_consistent`,
`test_all_four_graph_entrants_share_one_evaluation_registry`.

---

## 2. Con số **có** thay đổi trong bài

Chỉ một nhóm: các biên pairwise của TCGA-Lung, do thống nhất estimand (P11).
Trước: estimand gộp (pooled), ω = 0.5000, width 1.0000.
Sau: estimand theo fold $\Delta=\sum_k \pi_k \Delta_{Q,k}(A_k,B_k)$, ω = 0.627938, width 1.2559.

| Cặp | trước: $\bar\Delta$ / $[L,U]$ | sau: $\bar\Delta$ / $[L,U]$ |
|---|---|---|
| MIL-A vs MIL-B | +0.0015 / [−0.4985, +0.5015] | −0.0013 / [−0.6292, +0.6266] |
| MIL-A vs Mean-Logistic | +0.0163 / [−0.4837, +0.5163] | +0.0091 / [−0.6189, +0.6370] |
| MIL-A vs TSS-Only (OOF) | +0.0284 / [−0.4716, +0.5284] | +0.0037 / [−0.6242, +0.6316] |
| MIL-B vs Mean-Logistic | +0.0148 / [−0.4852, +0.5148] | +0.0103 / [−0.6176, +0.6383] |
| MIL-B vs TSS-Only (OOF) | +0.0269 / [−0.4731, +0.5269] | +0.0050 / [−0.6230, +0.6329] |
| Mean-Logistic vs TSS-Only | +0.0121 / [−0.4879, +0.5121] | −0.0054 / [−0.6333, +0.6226] |

**Kết luận khoa học không đổi:** cả sáu cặp vẫn `UNRESOLVED` ở δ = 0.01, và ω = 0.627938
nay trùng khớp với con số đơn-model đã báo ở §7.1 (trước đây hai đại lượng lệch nhau).

---

## 3. Con số **không** thay đổi (đã kiểm lại từ artifact sau khi sửa)

- Encoder: Phikon 0.965 / 0.964 / 0.962 vs ImageNet ResNet-50 0.948 / 0.911 / 0.932.
- Mô phỏng: ρ = 0 → 100% "Tied", cả ba quy tắc 4% FSR, regret 0.0012;
  ρ ≥ 0.4 → pooled 100% FSR, regret tối đa 0.2085; Standardized/Support-aware 0% FSR, regret ≤ 0.0006.
- Bảng hệ quả: MIL-A 0.906, MIL-B 0.897, TSS-only 0.883; seen/unseen 0.937/0.811 và 0.930/0.798;
  envelope [0.338, 0.965] và [0.339, 0.967]; điểm giữa 0.628; site-only exact 0.500.
- PathoROB-Camelyon: khoảng cách +0.053; 427 mask, 100% `UNRESOLVED`, 0% FSR, 100% coverage;
  pooled/standardized mâu thuẫn ground truth tới 11.9% và 21.0% ở k = 5.
- AUWBC: 16 điều kiện; Missing-first hoà ở 4 (đúng `mask_size = 1`), thấp nhất chặt ở 12.

---

## 4. Phát biểu đã sửa (ngôn ngữ, không phải số)

| Trước | Sau |
|---|---|
| envelope pairwise "of width ω" | width **2ω** (mỗi model có thể lệch ω, và lệch ngược chiều nhau) |
| "sharp exactly when 𝒮 = [−1,1]^m" | sharp **iff** 𝒮 chứa điểm δ ≡ +1 và điểm δ ≡ −1 trên 𝒩; 𝒮 = [−1,1]^m chỉ là **điều kiện đủ** (đường chéo {t·1} cũng thoả) |
| ô khuyết ⇒ không định danh (mệnh đề đảo) | khuyết support là **cần nhưng không đủ**; đóng góp từ các ô khác nhau có thể triệt tiêu (phản ví dụ (0,1)/(1,0)) |
| 4% FSR ở ρ = 0 "chỉ là nhiễu Monte-Carlo" | near-tie + **hai** nguồn sai số (oracle hữu hạn SE 0.0048 **và** sai số lấy mẫu đánh giá), có tính đến việc hai model chấm trên cùng đơn vị (ghép cặp) |
| khối lượng dư + mới-hỗ-trợ "không cộng lại bằng ω gốc" | **phân hoạch**: lung 0.500000 = 0.102941 + 0.397059; kidney 0.666667 = 0.375758 + 0.290909 |
| "certify" cho envelope | "certificate" chỉ là tên hiện vật hỗ trợ; envelope **không** mang xác suất phủ |
| phạm vi Phase-2 mô tả rải rác | §8 tách rõ ba phạm vi (a)(b)(c) + nêu tường minh khoảng trống: mô phỏng có support **cố ý khuyết**, "not run here" |

Các hedge bắt buộc vẫn còn nguyên văn trong PDF: "unassessed, not absent";
"nested collections, not conflicting counts"; "representation evidence, not a leaderboard or
clinical-generalization claim"; "a containment fact, not statistical indistinguishability";
"an oracle diagnostic, not a baseline"; "not a claim of equivalence".

---

## 5. Vấn đề trang (P19) — cách giải quyết và **những gì KHÔNG bị cắt**

Sau khi thêm nội dung sửa P11–P18, nội dung chính tràn sang trang 13
(`test_paper_pdf_compliance.py` fail: "conclusion/disclosure on page 13, limit 12").

Cách xử lý: **nén biên tập thuần tuý** — diệt widow-line (rút ngắn đoạn văn đúng bằng độ dài
dòng cuối, ≈25 ký tự nguồn cho mỗi dòng typeset bị loại), ~70 lần viết lại không mất nội dung.
Đo bằng `pdftotext -layout` + bộ đếm độ dài dòng.

**Không cắt bất kỳ thứ gì sau đây** (đều là hạng mục reviewer đã yêu cầu ở Phase 1):
AUWBC budgeted audit (§7.3), kiểm tra hiệu chuẩn hữu hạn mẫu (§5.2), tách seen/unseen (§7.2),
mọi bảng số, mọi trích dẫn, mọi câu hedge.

Cách **đã thử và bỏ** (ghi lại để không lặp): `\sloppy` (nội dung trang 13 *tăng*
2774 → 2936 ký tự); đổi float `[t]`→`[tb]` và nới `\topfraction`/`\bottomfraction`/
`\textfraction`/`\floatpagefraction` (không cải thiện); siết thêm float/display skip
(preamble đã ở `\textfloatsep 6pt`, `\floatsep 4pt`, `\intextsep 4pt`,
`\abovedisplayskip`/`\belowdisplayskip 5pt`).

**Hai hiện vật vẫn ở trạng thái `\iffalse … \fi`** (giữ trong nguồn, không in ra PDF vì giới hạn
12 trang): hình `fig:cabv_overview` và bảng fold-audit đầy đủ `tab:oof-fold-audit`.
Đây là lựa chọn trình bày, không phải xoá bằng chứng — cả hai vẫn tái lập được từ artifact.

Trạng thái cuối: PDF 15 trang; nội dung chính (kể cả toàn bộ Conclusion và mục
`\discintname`) kết thúc **trang 12** (39 dòng, dòng cuối "Disclosure of Interests…");
References bắt đầu **trang 13**.

---

## 6. Blocker còn lại và **đầu vào chính xác cần từ tác giả**

Không có blocker kỹ thuật nào chặn Phase 1.1 — mọi mục P11–P19 đã đóng và verify.
Hai mục cần **quyết định của tác giả**, không phải của tôi:

1. **Nội dung `\discintname`.** Hiện là placeholder "To be completed by the authors before
   submission." Cần câu công bố xung đột lợi ích thật trước khi nộp.
2. **Nếu ban tổ chức siết thêm trang** (hoặc thêm nội dung mới ở Phase 2): nén biên tập đã
   gần cạn. Khi đó cần tác giả chỉ định **cắt cái gì**, và lựa chọn rẻ nhất theo thứ tự tôi
   đề xuất là: (a) §7.3 đoạn AUWBC 3 câu cuối → 1 câu (giữ bảng artifact),
   (b) §5.2 kiểm tra hiệu chuẩn → 1 câu dẫn về `tables/tab_inference.tex`,
   (c) §6.1 đoạn phân hoạch D0→D1 → 2 câu. **Tôi không tự cắt** vì cả ba đều là hạng mục
   reviewer yêu cầu tường minh (`REVIEW_RESPONSE.md:192-200` cho AUWBC).

---

## 7. Lệnh xác minh lại (tái lập được)

```bash
cd /mnt/data/minhtt/Gmmamba_ours/soict_siteconfound
/opt/anaconda3/bin/python -m pytest -q                 # 150 passed
cd manuscript && /opt/anaconda3/bin/tectonic paper.tex # paper.pdf
grep -c '??' paper.log                                  # 0
/usr/bin/pdftotext -layout paper.pdf - | grep -n References | head -1
```

Snapshot tiền-sửa (bất biến, để so sánh):
`/mnt/data/minhtt/Gmmamba_ours/snapshots/pre_phase1_1_20260913/` + `MANIFEST.sha256`.
