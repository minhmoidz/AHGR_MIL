# PHASE 1.1 — Closure Audit Tracker

Mở: 2026-09-13. Phạm vi: đóng các lỗi còn sót sau Phase 1 (đánh giá độc lập phát hiện).
Không triển khai Phase 2 / Phase 2A trong vòng này.

---

## BƯỚC 1 — CHỐT BASELINE

### 1.1 Tài liệu hướng dẫn

**KHÔNG tồn tại `AGENTS.md`** ở bất kỳ đâu trong repo:

```
$ find /mnt/data/minhtt/Gmmamba_ours -maxdepth 3 -name 'AGENTS.md'
(không có kết quả)
```

Hướng dẫn thực tế nằm ở:

| File | Vai trò |
|---|---|
| `/home/minhtt/.claude/CLAUDE.md` → `RTK.md` | CLI proxy, không liên quan nội dung khoa học |
| `.claude/CLAUDE.md` (project) | Research OS, compiler tectonic, quy tắc TODO markers |
| `.claude/research-os/13_ANTI_HALLUCINATION_RULES.md` | 15 quy tắc chống bịa (đã đọc) |
| `.claude/research-os/02_RESEARCH_WORKFLOW.md` | 26 stage |
| `.claude/research-os/12_SESSION_PROTOCOL.md` | Session protocol |

Ghi nhận rõ ràng: tôi **không** đọc `AGENTS.md` vì file đó không tồn tại. Các ràng buộc
được áp dụng lấy từ `.claude/CLAUDE.md` + `13_ANTI_HALLUCINATION_RULES.md`.

### 1.2 Snapshot / manifest

`snapshots/pre_phase1_1_20260913/` (tạo trước mọi thay đổi Phase 1.1), gồm nguồn + PDF
tiền-sửa + `MANIFEST.sha256`:

```
32b66e756bf1076e1b4336c8dcbdcea613e881c7919ad9c75bc924b4a625b84c  abstract_revised.tex
24078b3de7f96df6638553996c7bbda287025ccfd9e1ff62b90da3dfee94e6b5  FIX_SUMMARY.md
4d3147d77866199395e293f5bbc18499cb89dc0a659964271f23f6128ca43e10  FIX_TRACKER.md
1f50a3653269c2f9da41c35af800b82c7668cfc1646432273b432cc3029edde3  pairwise_bounds_engine.py
e88779a0492947dac88c0cf7b7cb7b70e8474e5c0064c9a3afc76618066da352  paper.pdf
6a3344c87f30619843ab7f2793cf49d5f0136a5b9ba68f0aeabd718debd5c398  paper.tex
38eeac6bde2d772bca2122394cba0a8acd3f6aa08dd68281acb12386e9ef25e4  theory_revised.tex (53d6f... xem manifest)
...
```

(bản đầy đủ: `snapshots/pre_phase1_1_20260913/MANIFEST.sha256`)

PDF tiền-sửa được giữ nguyên tại `snapshots/pre_phase1_1_20260913/paper.pdf`
(15 trang, nội dung chính kết thúc trang 12).

### 1.3 Trạng thái kế thừa từ Phase 1

- 142 test pass.
- PDF 15 trang, main content hết trang 12, không còn `??`, bảng đánh số 1–4.

---

## BẢNG VẤN ĐỀ (issue → vị trí → cách xác minh → cách sửa → test → trạng thái)

| # | Vấn đề | Vị trí | Xác minh | Sửa | Test | Trạng thái |
|---|---|---|---|---|---|---|
| P11 | Pairwise dùng estimand gộp (pooled) ω=0.500 trong khi đoạn văn ngay trước định nghĩa estimand theo fold ω=0.627938 | `run_pilot_study.py`, `pairwise_bounds_engine.py`, `paper.tex` §7.1 | Tính lại cả hai estimand trên cùng 4 model | Thêm `fold_aggregated_pairwise_bounds`, nối vào dominance graph, xuất audit theo fold | `test_pairwise_bounds.py` | **CLOSED** |
| P12 | Mệnh đề đảo về không-định-danh sai (hai ô khuyết có thể triệt tiêu nhau) | `theory_revised.tex` prop:support | Phản ví dụ (0,1) vs (1,0) | Viết lại điều kiện + chứng minh đầy đủ | — (thay đổi văn bản) | **CLOSED** |
| P13 | Điều kiện sharp của `thm:pairwise` phát biểu "exactly when" quá mạnh | `theory_revised.tex` thm:pairwise | Phản ví dụ đường chéo `{t·1}` | Hạ xuống điều kiện **đủ**, sửa lập luận inf/sup | — | **CLOSED** |
| P14 | "width ω" trong khi envelope pairwise rộng 2ω | `abstract_revised.tex`, `paper.tex:548` | Đọc engine: `width = upper - lower = 2·missing_mass` | Sửa toàn bộ prose + docstring | `test_pairwise_bounds.py` | **CLOSED** |
| P15 | Quy kết 4% FSR ở ρ=0 chỉ do nhiễu Monte-Carlo | `paper.tex` §5.1, `FIX_SUMMARY.md` | Đọc lại nguồn sai số | Ghi cả sai số lấy mẫu lẫn xấp xỉ oracle; nêu yêu cầu ghép cặp | — | **CLOSED** |
| P16 | `FIX_SUMMARY.md` nói khối lượng dư + khối lượng mới "không cộng lại bằng ω gốc" — artifact cho thấy CÓ | `FIX_SUMMARY.md:141-142`, `paper.tex` §6.1 | `results/revision_v3/domain_resolution_audit.csv` | Xoá/sửa câu sai | `test_revision_v6_audits.py` (bổ sung) | **CLOSED** |
| P17 | `"certify"` dùng lỏng lẻo cho một envelope không mang xác suất phủ | `paper.tex` nhiều dòng | Đọc từng chỗ | Giữ ngôn ngữ near-tie/finite-oracle/sign-error, bỏ "certify" ở chỗ sai | — | **CLOSED** |
| P18 | Mô tả khoảng trống Phase-2 và phạm vi giới hạn chưa nhất quán | `paper.tex` §8, `FIX_SUMMARY.md` | Đối chiếu ba loại phát biểu | Viết lại | — | **CLOSED** |
| P19 | Sau khi thêm các đoạn sửa P11–P18, nội dung chính tràn sang trang 13 (giới hạn SoICT: 12 trang không kể references) | `manuscript/paper.tex`, `theory_revised.tex` | `pdftotext -layout` + đếm dòng từng trang | Nén biên tập (diệt widow-line), **không cắt thí nghiệm/bảng/số/trích dẫn nào** | `test_paper_pdf_compliance.py` | **CLOSED** |

---

## BẰNG CHỨNG ĐÃ THU THẬP TRƯỚC KHI SỬA

### E1 — Căn chỉnh dự đoán giữa 4 thí sinh (BƯỚC 2.2), đo thực, không giả định

```
hier_patient_oof.csv       946 dòng
ier_patient_oof.csv        946 dòng
revision_v3/models/mean_logistic/patient_oof.csv  946 dòng
tập patient_id: giống hệt nhau trên cả ba
lệch fold: 0 | lệch label: 0 | lệch TSS: 0
TSS-Only (OOF) accuracy = 0.8826638477801269
kích thước test-fold = {0:190, 1:190, 2:190, 3:188, 4:188}
```

### E2 — Xác nhận bằng số lệch estimand pooled vs fold (BƯỚC 2)

δ = 0.01, 4 model, 6 cặp. Cột trái: estimand gộp hiện hành (ω = 0.5000, width 1.0000).
Cột phải: estimand theo fold (ω = 0.627938, width 1.2559).

| Cặp | pooled d | pooled [L,U] | fold d | fold [L,U] |
|---|---|---|---|---|
| MIL-A vs MIL-B | +0.0015 | [−0.4985, +0.5015] | −0.0013 | [−0.6292, +0.6266] |
| MIL-A vs Mean-Logistic | +0.0163 | [−0.4837, +0.5163] | +0.0091 | [−0.6189, +0.6370] |
| MIL-A vs TSS-Only (OOF) | +0.0284 | [−0.4716, +0.5284] | +0.0037 | [−0.6242, +0.6316] |
| MIL-B vs Mean-Logistic | +0.0148 | [−0.4852, +0.5148] | +0.0103 | [−0.6176, +0.6383] |
| MIL-B vs TSS-Only (OOF) | +0.0269 | [−0.4731, +0.5269] | +0.0050 | [−0.6230, +0.6329] |
| Mean-Logistic vs TSS-Only | +0.0121 | [−0.4879, +0.5121] | −0.0054 | [−0.6333, +0.6226] |

ω theo fold = 0.627938 **trùng khớp chính xác** con số đơn-model đã báo trong §7.1,
xác nhận hai estimand nay cùng một đối tượng. Cả sáu cặp vẫn `UNRESOLVED` →
kết luận khoa học không đổi, chỉ các con số công bố thay đổi.

### E3 — Kiểm tra cộng khối lượng khuyết (BƯỚC 6.3)

Từ `results/revision_v3/domain_resolution_audit.csv`:

```
lung  : gốc 0.500000 = dư 0.102941 + mới-được-hỗ-trợ 0.397059
kidney: gốc 0.666667 = dư 0.375758 + mới-được-hỗ-trợ 0.290909
```

Chúng **cộng đúng**. Câu trong `FIX_SUMMARY.md` nói ngược lại là sai và phải bỏ.

### E4 — Kiểm tra width trong engine

`compute_pairwise_bounds` trả `width = upper - lower = 2 · missing_mass · rho`.
Engine **đúng**; lỗi nằm ở prose (`abstract_revised.tex`, `paper.tex:548`).

---

## TRẠNG THÁI ĐÓNG — BẰNG CHỨNG TỪNG MỤC (xác minh lại ngày 2026-09-13, sau khi sửa)

Mỗi dòng dưới đây được kiểm tra lại **trên cây mã hiện tại**, không lấy từ trí nhớ.

| # | Bằng chứng đóng (đường dẫn : dòng / lệnh) |
|---|---|
| P11 | `pairwise_bounds_engine.py:247` định nghĩa `fold_aggregated_pairwise_bounds`, nối vào dominance graph tại `:463`; docstring `:16` nêu rõ hai estimand. Test: `test_pairwise_bounds.py:15,250,278`. `paper.tex` §7.1 công bố ω theo fold `0.628`; abstract ghi cả `0.500` (registry) lẫn `0.628` (fold-aggregated OOF). Cả 6 cặp vẫn `UNRESOLVED` → kết luận không đổi. |
| P12 | `theory_revised.tex:39` — "necessary but **not sufficient** for non-identification: contributions from different missing cells can cancel"; phản ví dụ hai ô (0,1)/(1,0) tại `:49`. Chứng minh đầy đủ: `PROOFS.md`. |
| P13 | `theory_revised.tex:104-109` — điều kiện sharp giữ dạng **iff** trên tập đạt được 𝒮 (có điểm δ≡+1 và điểm δ≡−1 trên 𝒩); còn **joint unrestrictedness** 𝒮=[−1,1]^… bị hạ xuống "**sufficient** but far from necessary", nêu rõ đường chéo `{t·1 : t∈[−1,1]}` cũng thoả. Abstract nói "necessary-and-sufficient condition for sharpness" → khớp với dạng iff trên 𝒮, không phải với joint unrestrictedness. |
| P14 | Engine: `width = upper − lower = 2·missing_mass·rho`. Prose đã sửa: `abstract_revised.tex` ("of width *twice* the target mass ω"), `paper.tex:119` và `paper.tex:539` ("width $2\omega$, not ω"), `theory_revised.tex:101` ("of width $2\omega$ --- twice the single-model width"). Test: `test_pairwise_bounds.py`. |
| P15 | `paper.tex:262-267` — 4% FSR ở ρ=0 được quy cho **near-tie** (mean oracle contrast −0.0028, trong δ=0.01) và **hai** nguồn sai số, không quy cho riêng nguồn nào: (i) oracle contrast là xấp xỉ Monte Carlo hữu hạn (SE 0.0048), (ii) ba quy tắc chấm trên **cùng** đơn vị oracle nên mọi phát biểu phương sai phải tính đến ghép cặp. |
| P16 | `FIX_SUMMARY.md:163` phát biểu lại thành **phân hoạch** ("must be stated as a *partition*, not as a failure to add up"). Artifact xác nhận cộng đúng: lung 0.500000 = 0.102941 + 0.397059; kidney 0.666667 = 0.375758 + 0.290909 (`results/revision_v3/domain_resolution_audit.csv`). |
| P17 | `grep -oin "certif[a-z]*" manuscript/paper.tex` → 14 lần, **toàn bộ** là danh từ artifact "certificate/certificates/Certificate" (tên hiện vật hỗ trợ), không còn động từ "certify" gán xác suất phủ cho envelope. `paper.tex:530` nói rõ "the certificate is about support and estimands, not clinical generalization…". |
| P18 | `paper.tex:520-528` — ba phạm vi tách rời: (a) support-awareness trên collection tham chiếu cố định, (b) ρ-sweep có oracle đã biết và **support đầy đủ** nên "says nothing about missing support", (c) sampling uncertainty/coverage chỉ do module Clopper–Pearson cung cấp, **không bao giờ** do envelope. Khoảng trống Phase-2 nêu tường minh: mô phỏng có support **cố ý khuyết**, "not run here". |
| P19 | `pdftotext -layout` trên PDF mới: **15 trang**, nội dung chính (kể cả Conclusion và `\discintname`) kết thúc **trang 12** (39 dòng, dòng cuối "Disclosure of Interests. To be completed by the authors before submission."), References bắt đầu **trang 13**. `test_paper_pdf_compliance.py` (`PAGE_LIMIT_EXCL_REFERENCES = 12`) pass. Không cắt bất kỳ thí nghiệm, bảng, con số, trích dẫn hay câu hedge nào. |

### Kiểm tra cuối (chạy lại toàn bộ)

```
$ /opt/anaconda3/bin/python -m pytest -q      # trong soict_siteconfound/
150 passed in 12.57s

$ /opt/anaconda3/bin/tectonic paper.tex
paper.pdf (154.20 KiB)
$ grep -c '??' paper.log   → 0        (không có tham chiếu chưa định nghĩa)
$ pdftotext -layout paper.pdf         → 15 trang; main content hết trang 12; References trang 13
```

### Hạng mục nhỏ đóng kèm (không nằm trong P11–P19)

- §7.3 liệt kê bốn chính sách audit theo **đúng thứ tự cột** của file sinh tự động
  `tables/tab_v5_audit.tex` (Missing-first, Uniform-cell, Target-weighted, Uniform-group);
  trước đó prose liệt kê một thứ tự khác. File bảng **không** bị sửa tay
  (do `revision_v5/build_paper_tables_v5.py` sinh).
- Khẳng định AUWBC trong §7.3 được kiểm lại trực tiếp trên
  `results/revision_v5/e8_aggregated_final/aggregate_summary.csv`: 16 điều kiện
  (4 mask-size × 4 tổ hợp target/weighting); Missing-first **hoà** ở 4 điều kiện
  (đúng các điều kiện `mask_size=1`) và **thấp nhất chặt** ở 12 điều kiện còn lại,
  không lần nào không-cực-tiểu → khớp câu trong bài.
