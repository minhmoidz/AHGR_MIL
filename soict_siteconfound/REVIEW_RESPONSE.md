# Response to Reviewers — Revision v6, plus the Phase-1 correctness pass

**Manuscript Title:** When Patient-Disjoint Is Not Site-Independent: Certifying Empirical Support in Foundation-Feature Pathology Benchmarks  
**Venue:** The 15th International Symposium on Information and Communication Technology (SoICT 2026)  
**Revision v6 date:** September 11, 2026  
**Phase-1 correctness pass:** September 12, 2026  
**Phase-1.1 closure audit:** September 13, 2026

---

## Phase 1 — correctness and reproducibility pass (supersedes conflicting statements below)

A separate audit after revision v6 found that several v6 claims were not supported by the
artifacts they cited. This section records what changed. Where it disagrees with Part 1–N
below, **this section is authoritative**; the older text is kept so the history of the claim
is auditable. The full issue-by-issue ledger, including the items that remain unresolved,
is `FIX_TRACKER.md`, and the narrative is `FIX_SUMMARY.md`.

### What was wrong, and what it is now

| # | v6 claim | What the artifacts actually show | Now |
|---|---|---|---|
| F1 | Camelyon pilot pairs ResNet and Phikon predictions, gap $+0.212$ | The pilot joined `results/revision_v4/external_predictions.parquet` (5,528 rows, 25 slides) to the v5 Phikon file on `patch_id` alone. `patch_id` is **not** unique across slides, so the engine silently `drop_duplicates`-ed to 1,207 pairs, of which 427 crossed slides and 211 crossed labels. | The correct counterpart is `results/revision_v4_round4/external_predictions.parquet`; joining on the composite key `(slide_id, patch_id)` pairs all **5,459** reference patches and gives a uniform-target gap of **$+0.053373$**. The engine now fails closed on a non-unique key, on disagreeing metadata, and on unmatched rows. |
| F2 | "TSS-only OOF baseline" scores 0.883 | All 68/68 lung TSS codes are label-pure, so a lookup fitted on the whole registry scores **1.000** — it was reading the labels it was scored against. | The graph entrant is refit inside each fold on that fold's *training* patients only (unseen codes fall back to the training-majority label), reproducing **0.882664**. The registry-wide lookup is retained under the separate name `tss_lookup_oracle_diagnostic` and is **excluded from the dominance graph**. |
| F3 | The pairwise envelope is "sharp" | If $A\equiv B$ the identified region is $\{0\}$ for every $K$, so a generic $[-\omega,+\omega]$ cannot be sharp for every fixed pair. The theorem also conflated the sample cell mean $\bar D_c$ with the population contrast $\delta_c$, and an interval produced by missing support is not a confidence interval. | Theorem 2 is restated as an **outer** envelope, sharp only when the missing-cell contrasts are jointly unrestricted; $\Delta_{\mathcal O}$ and $\bar\Delta_{\mathcal O}$ are separated; the no-coverage caveat and the $\mathrm{Cov}_c(A,B)>0$ condition on the pairing-variance claim are stated explicitly. |
| F4 | "Support-aware ranking eliminates false superiority (0.0%)" | The paper's own generated table already printed SA FSR of 50% at $\rho=0$ and 22% at $\rho=0.2$; the code used `margin=0.0` while the text declared $\delta=0.01$, and built a 4,000-observation oracle while the text said 16,000. | Protocol declared **before** re-running ($\delta=0.01$, $8\times2{,}000=16{,}000$-patient oracle, 50 seeds, 6 $\rho$ levels), not tuned to the result. Pooled FSR 0.04/0.34/1.00/1.00/1.00/1.00; standardized and SA both 0.04/0.02/0/0/0/0. FSD, regret and the abstention convention are defined in code. |
| F4b | The simulation demonstrates the value of support-awareness | That design draws every $8\times2$ cell, so $\omega\approx0$ and the SA envelope **collapses to the standardized estimate** — the two rules agree on 100% of trials. | The manuscript now attributes that gain to **standardization**, and says plainly that support-awareness is exercised only where $\omega>0$: the registry audits ($\omega=0.500$ on TCGA-Lung, $\omega\ge0.10$ under Camelyon masking). |
| F5 | Coarsening drives the interval width to 0.000 and yields a "spurious win" | The coarsening used `f"grp_{hash(s) % 14}"`. Python's string `hash()` is salted per process unless `PYTHONHASHSEED` is pinned, so the result was not reproducible and the 14 groups were not institutions. | Coarsening now uses the documented GDC Source Site map (`results/revision_v3/source_mapping.csv`): 41 lung source sites, $\omega=0.170732$, width $1.000 \to 0.341$, verdict still **UNRESOLVED**. |
| F8 | "12 pages of main body text" | Page 12 held only the Conclusion heading and two lines; the rest of the conclusion and the Disclosure of Interests sat on page 13. | The whole conclusion and the disclosure now close on page 12; page 13 begins with `References`. Asserted by `test_paper_pdf_compliance.py`, which checks the last content page index rather than looking for the word "Conclusion". |
| F9 | Abstract claimed "decisively resolves foundation model superiority", "eliminate false superiority (0.0%)", a 22,402-patch evaluation, and an "equivalence-margin decision rule" | None survived F1–F5. The evaluation set is the 5,459-patch reference split, and the rule applies a **superiority** margin — it makes no equivalence decision. | The abstract now reports the $+0.053$ gap, abstention with 100% coverage, pooled/standardized contradiction rates of 11.9%/21.0%, and the standardization-vs-support-awareness distinction. The phrase "equivalence" is gone. |

### Two findings that came out *sharper* than the audit brief expected

1. The registry-wide TSS lookup does not score 0.883 — it scores **1.000**, because every one
   of the 68 lung source sites is label-pure. The pilot was comparing out-of-fold models
   against an oracle.
2. The manuscript already contained its own contradiction: `tab_v5_encoders.tex` printed
   $0.964$ vs $0.911$ (a $+0.053$ gap) while the prose claimed $+0.212$, and
   `tab_simulation_comparison.tex` printed SA FSR of 50%/22% under a caption asserting 0.0%.
   No new data were needed to detect either.

### What we did *not* do

- We did not tune $\delta$ to make the simulation look better. The margin was declared at
  $0.01$ to match the manuscript and then left alone.
- We did not score abstention as regret 0 by default. Abstention is charged under an
  explicitly declared coin-flip deferral convention, and abstention rates are reported
  separately so a reader can apply a different convention.
- We did not convert "cannot be verified" into "does not exist". The UNI2-h checkpoint
  identity and Camelyon16 patient grouping are reported as **unassessed** (see U1, U2 in
  `FIX_TRACKER.md`).
- We did not extend the research. No new experiment, model or dataset was introduced; every
  number in the manuscript comes from an artifact that already existed or from re-running an
  existing script under a declared protocol.

### Current state

- `pytest soict_siteconfound/` — **142 passed**.
- `manuscript/paper.pdf` — 15 pages; main content ends on page 12; references on 13–15; no
  `??` references.
- Six items remain unresolved and are listed with reasons in `FIX_TRACKER.md`.

**Caveat that must not be dropped:** the 142 passing tests constrain the bounds engine, the
manuscript's headline numbers and the declared protocols. They do **not** certify the
training and inference code upstream of the stored prediction artifacts.

---

## Phase 1.1 — closure audit (supersedes the Phase-1 section above where they disagree)

An independent review of the Phase-1 output found eight residual problems (P11–P18); fixing
them pushed the main content onto page 13, which became a ninth item (P19). All nine are now
closed, each with an artifact-level check recorded in `PHASE1_1_TRACKER.md`; the before/after
figures are in `PHASE1_1_SUMMARY.md`.

| # | Residual problem after Phase 1 | Now |
|---|---|---|
| P11 | The pairwise audit used a **pooled** estimand ($\omega=0.500$) in the same subsection that defined a fold-specific one ($\omega=0.627938$) | One estimand throughout: $\Delta=\sum_k\pi_k\Delta_{Q,k}(A_k,B_k)$, implemented as `fold_aggregated_pairwise_bounds` and wired into the dominance graph. All six TCGA-Lung pairs remain `UNRESOLVED`; only the published widths move (1.0000 → 1.2559) |
| P12 | The non-identification statement asserted a false converse | Missing support is **necessary but not sufficient**: contributions from different missing cells can cancel (two-cell $(0,1)$ / $(1,0)$ counterexample) |
| P13 | "Sharp exactly when the achievable set is $[-1,1]^m$" | The iff is stated on $\mathcal S$ (a point with $\delta\equiv+1$ and one with $\delta\equiv-1$ on $\mathcal N$); **joint unrestrictedness is sufficient, not necessary** — the diagonal $\{t\mathbf 1\}$ already meets the condition |
| P14 | Prose said the pairwise envelope has width $\omega$ | Width is $2\omega$ (each model may move by $\omega$, in opposite directions); the engine already returned $2\omega$, the error was in the text |
| P15 | The $4\%$ FSR at $\rho=0$ was attributed to oracle Monte-Carlo noise alone | Attributed to a near-tie (mean oracle contrast $-0.0028$, inside $\delta=0.01$) arising from **two** sources — a finite oracle (SE $0.0048$) *and* evaluation sampling error — with the pairing (same oracle units for all rules) stated explicitly |
| P16 | `FIX_SUMMARY.md` said the residual and newly-supported masses "do not sum to the original $\omega$" | They do, and it is now stated as a **partition**: lung $0.500000=0.102941+0.397059$; kidney $0.666667=0.375758+0.290909$ |
| P17 | "Certify" used loosely for an envelope that carries no coverage probability | Every remaining occurrence is the artifact noun "certificate"; the manuscript states the certificate is about support and estimands, not coverage, generalization or causality |
| P18 | Scope statements and the Phase-2 gap were described inconsistently | §8 separates three scopes (fixed reference collection / complete-support $\rho$ sweep / sampling uncertainty via Clopper–Pearson only) and names the open gap: a controlled simulation with **deliberately missing** support, "not run here" |
| P19 | The added text pushed main content to page 13 | Closed by **editorial compression only** (widow-line removal). No experiment, table, number, citation or hedge was cut. Main content, including the whole Conclusion and the Disclosure of Interests, ends on page 12; references start on page 13 |

### Current state (Phase 1.1)

- `pytest soict_siteconfound/` — **150 passed** (142 + 8 new tests covering fold aggregation,
  the $2\omega$ width, and the diagonal achievable set).
- `manuscript/paper.pdf` — 15 pages; main content ends on page 12; references 13–15; zero `??`.
- New artifact: `PROOFS.md` (full proofs for Proposition 1 and Theorem `thm:pairwise`,
  referenced from the proof sketches in the manuscript).
- Two artifacts are retained in the source but `\iffalse`-d out of the PDF for space:
  `fig:cabv_overview` and the full fold-audit table `tab:oof-fold-audit`.

**The Phase-1 caveat still holds**, and now for 150 tests: they constrain the engine, the
headline numbers and the declared protocols; they do **not** certify the training and
inference code upstream of the stored prediction artifacts.

---

## Part 1: Item-by-Item Review Matrix

### BƯỚC 1 — KIỂM KÊ VÀ XÁC MINH (Inventory & Baseline Verification)

#### Item 1.1: Source, bibliography, scripts, and artifact provenance
- **Nhận xét (Finding):** Cần xác minh toàn bộ nguồn LaTeX, bibliography, code CABV, registry metadata, prediction files, scripts tạo bảng và nhật ký tái lập.
- **Xác minh (Verification):**
  - LaTeX sources located in `soict_siteconfound/manuscript/` (`paper.tex`, `theory_revised.tex`, `abstract_revised.tex`, `llncs.cls`, `splncs04.bst`, `references.bib`).
  - Prediction files located in `soict_siteconfound/results/` (`predictions_*.parquet`).
  - E8 masked acquisition final enumeration artifact in `soict_siteconfound/results/revision_v5/e8_final_verified/aggregate_manifest.json` (427 masks, complete enumeration).
  - Phikon external evaluation in `soict_siteconfound/revision_v5/` (22,402 patches, 97 slides, 5 centers).
- **Thay đổi (Remediation):** Đã kiểm kê toàn bộ artifacts, đóng băng đường dẫn tương đối để đảm bảo khả năng tái lập không phụ thuộc vào thư mục tuyệt đối.
- **Vị trí (Location):** `soict_siteconfound/manuscript/paper.tex`, `soict_siteconfound/results/revision_v6/`.
- **Bằng chứng / Test:** Chạy thành công toàn bộ test suite: `pytest soict_siteconfound/` (123 passed).
- **Trạng thái (Status):** Đã xử lý (Resolved).

#### Item 1.2: Tuân thủ quy định SoICT hiện hành
- **Nhận xét (Finding):** Kiểm tra giới hạn trang và template Springer LNCS của SoICT 2026.
- **Xác minh (Verification):** SoICT quy định tối đa 12 trang nội dung chính (main body including figures/tables) cộng thêm tài liệu tham khảo (references) và disclosure.
- **Thay đổi (Remediation):** Biên soạn bài viết sao cho Phần Kết luận (Section 9 Conclusion) kết thúc chính xác ở cuối trang 12; Mục Disclosure và References bắt đầu từ trang 13 và kết thúc ở trang 15.
- **Vị trí (Location):** `soict_siteconfound/manuscript/paper.pdf`, `paper.tex:759-768`.
- **Bằng chứng / Test:** Xác minh phân bổ trang qua `pypdf` (`soict_siteconfound/manuscript/paper.pdf` có 15 trang, trang 12 kết thúc conclusion, trang 13 bắt đầu References).
- **Trạng thái (Status):** Đã xử lý (Resolved).

---

### BƯỚC 2 — SỬA NỀN TẢNG LÝ THUYẾT (§3–4)

#### Item 2.1: Estimand tại các ô có $P(s,y) = 0$ (Full-data Extension Estimand)
- **Nhận xét (Finding):** Định nghĩa conditional risk tại ô có $P(s,y)=0$ không thể là hàm của observed-data law $P$ đơn thuần; cần phân biệt rõ ràng observed law với completion model.
- **Xác minh (Verification):** Nhận xét hoàn toàn chính xác về mặt toán học. Khi $P(s,y)=0$, phân phối có điều kiện của $X \mid S=s, Y=y$ không tồn tại dưới luật quan sát $P$. Target risk gán trọng số cho ô này là một full-data extension estimand.
- **Thay đổi (Remediation):** Viết lại toàn bộ Section 3 (`theory_revised.tex`).
  - Định nghĩa tập các conditional kernels $K = \{K_{s,y}: (s,y) \in \mathcal{T}\}$ thuộc lớp completion class $\mathcal{C}(P)$, trong đó $K_{s,y} = K^P_{s,y}$ trên các ô có $P(s,y)>0$.
  - Định nghĩa target risk mở rộng: $R_Q(f; K) = \sum_{(s,y) \in \mathcal{T}} Q(s,y) \int \ell(f(x), y) \, dK_{s,y}(x)$.
  - Phát biểu Proposition 1 (Identification under completion model) và Proof chặt chẽ: nếu $Q(s,y) > 0 \implies P(s,y) > 0$ thì $R_Q$ được định danh bởi $P$; ngược lại, hai kernels khác nhau trên null cell cho cùng một observed law $P$ nhưng cho $R_Q$ khác nhau.
- **Vị trí (Location):** `soict_siteconfound/manuscript/theory_revised.tex:1-50`.
- **Bằng chứng / Test:** `soict_siteconfound/test_siteconfound.py`.
- **Trạng thái (Status):** Đã xử lý (Resolved).

#### Item 2.2: Sharpness, achievable range và tính biến thiên độc lập (Variation Independence)
- **Nhận xét (Finding):** Làm rõ khi nào $[L, L+\omega]$ là sharp identified region và khi nào chỉ là outer envelope. Phân biệt infimum/supremum với attained endpoints.
- **Xác minh (Verification):** Khoảng $[L, L+\omega]$ chỉ sharp khi các ô thiếu biến thiên độc lập (variation-independent) và đạt được cận $[0, 1]$. Nếu có ràng buộc tương thích (cross-cell compatibility) hoặc model class giới hạn, identified region thực tế có thể hẹp hơn.
- **Thay đổi (Remediation):** Bổ sung Corollary 1 (When the envelope is sharp). Trình bày rõ ràng: $[L, L+\omega]$ là sharp closed identified region chỉ dưới giả định unrestricted $[0,1]$ và variation-independent completion model; trong các trường hợp khác, CABV dán nhãn đây là outer envelope.
- **Vị trí (Location):** `soict_siteconfound/manuscript/theory_revised.tex:51-72`.
- **Bằng chứng / Test:** `soict_siteconfound/test_bounds_engine.py`.
- **Trạng thái (Status):** Đã xử lý (Resolved).

#### Item 2.3: Corollary site-only / constant predictor
- **Nhận xét (Finding):** Kiểm tra điều kiện suy luận predictor site-only; không suy ra tính site-only chỉ từ bảng đúng/sai quan sát được.
- **Xác minh (Verification):** Khớp bản ghi correctness trên tập quan sát chỉ là điều kiện cần (consistency check), không chứng minh model hành xử site-only trên các ô chưa từng thấy.
- **Thay đổi (Remediation):** Bổ sung Corollary 2 (Declared site-only or constant predictor). Nêu rõ: nếu người đánh giá *khai báo và cung cấp* rule cố định $f(x)=g(s)$ xác định trên mọi $s \in \mathcal{T}$, độ chính xác target bằng đúng $\sum_{s,y} Q(s,y) \mathbb{I}\{g(s)=y\} = 1/K$ dưới label-uniform target. Nhấn mạnh việc khớp bảng quan sát không chứng minh một black-box classifier là site-only ngoài tập dữ liệu.
- **Vị trí (Location):** `soict_siteconfound/manuscript/theory_revised.tex:73-83`.
- **Bằng chứng / Test:** `soict_siteconfound/bounds_engine.py`, `test_bounds_engine.py`.
- **Trạng thái (Status):** Đã xử lý (Resolved).

#### Item 2.4: Phân biệt Empirical Absence, Population Structural Zero và Effective Support
- **Nhận xét (Finding):** Phải tách bạch dứt khoát 3 khái niệm: (1) Ô vắng mặt trong registry hữu hạn ($n_{s,y}=0$), (2) Ô có xác suất bằng 0 trong quần thể ($P(s,y)=0$), và (3) Ô có ít mẫu gây vấn đề effective support ($n_{s,y} < 5$). Không suy ra $P(s,y)=0$ chỉ từ $n_{s,y}=0$. Đổi tên occupancy threshold 1 nếu không có bằng chứng structural zero.
- **Xác minh (Verification):** Registry TCGA là một mẫu thuận tiện (convenience collection), $n_{s,y}=0$ không đồng nghĩa với việc bệnh nhân mang đặc tính đó không thể tồn tại trong tự nhiên.
- **Thay đổi (Remediation):**
  - Section 3: Đưa ra phân định chuẩn xác: $\mathcal{O}_n = \{(s,y): n_{s,y} > 0\}$ là *empirical support*; $P(s,y)=0$ là *population structural zero*; và $0 < n_{s,y} < 5$ là *effective support*.
  - Code: Sửa đổi `identifiability_certificate.py` để ghi nhận `support_scope: "EMPIRICAL_FIXED_COLLECTION"`, `population_structural_zero_inference: "NOT_ASSESSED"`, và đổi tên ngưỡng occupancy thành `EMPIRICAL_OCCUPANCY`.
  - Cập nhật nhất quán abstract, intro, captions và conclusion.
- **Vị trí (Location):** `soict_siteconfound/identifiability_certificate.py`, `soict_siteconfound/manuscript/theory_revised.tex:93-103`.
- **Bằng chứng / Test:** `test_revision_v6_audits.py::test_certificate_names_empirical_scope_not_population_zero`.
- **Trạng thái (Status):** Đã xử lý (Resolved).

#### Item 2.5: Target và Domain Resolution ($D_0 \to D_1$)
- **Nhận xét (Finding):** Phân biệt chuẩn hóa trên các site đã khai báo với tổng quát hóa tới site hoàn toàn mới; phân biệt coarsening $D_0 \to D_1$ với thay đổi target; giải thích giảm width khi gộp site không tự chứng minh giảm confounding.
- **Xác minh (Verification):** Khi gộp site (coarsening từ 68 TSS sang 14 geographic regions hoặc cancer centers), số ô vắng mặt giảm cơ học từ 68 xuống 4, do đó $\omega$ giảm từ 0.500 xuống 0.171. Tuy nhiên, việc gộp này chỉ làm thô hóa độ phân giải, không loại bỏ shortcut bên trong các cụm được gộp.
- **Thay đổi (Remediation):** Trình bày rõ ràng trong Section 3 và Section 6: Target $Q$ label-uniform là bài toán chuẩn hóa (standardization) trên tập site đã biết, không phải đo lường out-of-distribution generalization tới bệnh viện mới. Việc thu hẹp khoảng $[L, L+\omega]$ qua coarsening là hệ quả toán học của việc định nghĩa lại không gian miền, không chứng minh mô hình tăng độ bền vững (robustness).
- **Vị trí (Location):** `soict_siteconfound/manuscript/theory_revised.tex:27-34`, `paper.tex:560-575`.
- **Bằng chứng / Test:** Dữ liệu Table 2 kiểm chứng số liệu $0.500 \to 0.171$ ($D_0 \to D_1$).
- **Trạng thái (Status):** Đã xử lý (Resolved).

---

### BƯỚC 3 — SỬA OOF ESTIMAND VÀ BẢNG 3 (§7.1)

#### Item 3.1: Xác định chính xác đại lượng đánh giá OOF
- **Nhận xét (Finding):** Cần làm rõ đại lượng out-of-fold (OOF) đang đánh giá là gì: predictor đơn lẻ, hỗn hợp predictor theo fold, hay quy trình CV. Định nghĩa $Q_k, \mathcal{O}_k, \pi_k$ và cách tổng hợp bounds.
- **Xác minh (Verification):** Trong 5-fold cross-validation, mỗi fold $k$ có một mô hình riêng $f_k$ và tập test fold riêng. OOF không phải là đánh giá một mô hình đơn lẻ mà là hỗn hợp có trọng số số bệnh nhân (patient-count-weighted mixture of fold-specific predictors): $\sum_k \pi_k R_Q(f_k; K_k)$.
- **Thay đổi (Remediation):**
  - Định nghĩa chính xác estimand: $\sum_{k=1}^K \pi_k R_Q(f_k; K_k)$ với $\pi_k = n_k / N$ cố định trước kết quả.
  - Target $Q_k = Q$ đồng nhất trên toàn bộ vũ trụ 68 TSS $\times$ 2 nhãn = 136 ô.
  - Tập hỗ trợ $\mathcal{O}_k$ là tập ô quan sát được trong tập kiểm tra của fold $k$.
- **Vị trí (Location):** `soict_siteconfound/audit_oof_estimand.py`, `soict_siteconfound/manuscript/paper.tex:633-648`.
- **Bằng chứng / Test:** `results/revision_v6/oof_estimand.json`, `test_revision_v6_audits.py::test_oof_fold_audit_reaggregates_slides_and_explains_width`.
- **Trạng thái (Status):** Đã xử lý (Resolved).

#### Item 3.2: Giải thích toán học vì sao Lung Registry $\omega = 0.500$ nhưng OOF $\omega = 0.628$
- **Nhận xét (Finding):** Cần giải thích bằng số liệu vì sao lung registry toàn cục có $\omega=0.500$ nhưng kết quả OOF lại báo cáo $\omega=0.628$.
- **Xác minh (Verification):** Trên toàn bộ registry (946 bệnh nhân), có 68 ô xuất hiện và 68 ô vắng mặt $\implies \omega = 68/136 = 0.500$. Nhưng khi chia thành 5 fold, mỗi fold chỉ kiểm tra trên $\approx 190$ bệnh nhân. Do đó, ngoài 68 ô vắng mặt toàn cục, mỗi fold còn thiếu thêm các ô chỉ xuất hiện ở các fold khác. Độ thiếu hụt $\omega_k$ của từng fold là: Fold 0: 0.632; Fold 1: 0.603; Fold 2: 0.647; Fold 3: 0.632; Fold 4: 0.625. Bình quân gia quyền theo số bệnh nhân $\sum_k \pi_k \omega_k = 0.627938 \approx 0.628$.
- **Thay đổi (Remediation):** Bổ sung công thức và giải thích chi tiết trong Section 7.1; tạo bảng kiểm toán chi tiết từng fold `results/revision_v6/tab_oof_fold_audit.tex` và `oof_fold_audit.csv`.
- **Vị trí (Location):** `soict_siteconfound/manuscript/paper.tex:639-643`, `results/revision_v6/tab_oof_fold_audit.tex`.
- **Bằng chứng / Test:** `test_revision_v6_audits.py` kiểm tra độ khớp chính xác $0.627938$.
- **Trạng thái (Status):** Đã xử lý (Resolved).

#### Item 3.3: Tính lại Bảng 3, phân định bản chất Envelope và không áp Clopper-Pearson sai điều kiện
- **Nhận xét (Finding):** Tính lại Bảng 3 từ prediction artifacts; kiểm tra aggregation slide $\to$ patient; phân biệt finite-collection envelope với confidence set; không áp Clopper-Pearson cho OOF; sửa câu "All three intervals contain 0.500"; làm rõ việc chứa 0.500 không phải là hypothesis test hay chứng minh tương đương.
- **Xác minh (Verification):**
  - Aggregation slide $\to$ patient: lấy trung bình số học xác suất các slide của bệnh nhân, dự đoán class 1 nếu xác suất $\ge 0.5$.
  - Clopper-Pearson giả định một predictor cố định trên mỗi ô nhị thức độc lập. Trong 5-fold CV, bệnh nhân của cùng một TSS bị chia vào các fold khác nhau ứng với các mô hình $f_k$ khác nhau, vi phạm giả định của Clopper-Pearson.
  - Bảng 3 chỉ có 2 intervals (MIL-A: $[0.338, 0.965]$, MIL-B: $[0.339, 0.967]$) và 1 exact point baseline ($0.500$), nên câu "All three intervals" là lỗi đếm từ bản thảo cũ.
- **Thay đổi (Remediation):**
  - Tính toán lại toàn bộ Bảng 3 (`tab_consequence.tex`).
  - Sửa caption và văn bản: khẳng định rõ model rows là *finite-collection envelope*, không có bảo đảm confidence coverage.
  - Tuyên bố rõ ràng không áp dụng Clopper-Pearson cho OOF.
  - Sửa thành: "Both model envelopes contain 0.500 --- a containment fact, not a claim of statistical indistinguishability, which would need a hypothesis test not run here."
- **Vị trí (Location):** `soict_siteconfound/manuscript/paper.tex:608-648`.
- **Bằng chứng / Test:** `test_revision_v6_audits.py`, `tab_consequence.tex`.
- **Trạng thái (Status):** Đã xử lý (Resolved).

---

### BƯỚC 4 — HOÀN THIỆN THỰC NGHIỆM (§5–7)

#### Item 4.1: Known-truth simulation (Section 5)
- **Nhận xét (Finding):** Bổ sung đầy đủ thông số để tái lập: cỡ mẫu, cơ chế sinh $S, Y, X$, grid biology/site-strength, hyperparameters, Monte Carlo SE, và phân biệt point estimator với midpoint heuristic.
- **Xác minh (Verification):** Mô phỏng synthetic được thực hiện trên grid 50 seeds $\times$ 3 biology strengths $\times$ 3 site strengths (450 runs), kiểm chứng hành vi của CABV khi có và không có confounding.
- **Thay đổi (Remediation):** Bổ sung đầy đủ mô tả quy trình sinh dữ liệu trong Section 5; ghi chú rõ việc ước lượng cận không dùng midpoint tùy tiện mà giữ nguyên identified envelope $[L, L+\omega]$.
- **Vị trí (Location):** `soict_siteconfound/manuscript/paper.tex:450-510`, Table 1.
- **Bằng chứng / Test:** `soict_siteconfound/test_siteconfound.py`, `results/synthetic_experiment_results.json`.
- **Trạng thái (Status):** Đã xử lý (Resolved).

#### Item 4.2: External masked-evaluation/acquisition và Tie Handling (§7.3)
- **Nhận xét (Finding):** Định nghĩa rõ AUWBC; phân biệt design variation với independent cohorts; xác minh 427 masks, 16 conditions, 30 shared seeds; báo cáo chính xác rank-stability và xử lý trường hợp đồng hạng (ties).
- **Xác minh (Verification):** Chạy kiểm toán toàn diện trên 1,127,280 dòng quỹ đạo của 427 masks $\times$ 16 conditions $\times$ 4 policies.
  - Kết quả: Missing-first prioritization đạt giá trị AUWBC nhỏ nhất (tốt nhất) trong toàn bộ 16 điều kiện.
  - Tuy nhiên, trong 4 điều kiện có kích thước mask = 1 (chỉ ẩn 1 ô), tất cả các policy đều đồng hạng (tied) vì chỉ có 1 lựa chọn duy nhất.
  - Missing-first chỉ đạt unique strict minimum trong 12 điều kiện đa ô (multi-cell conditions).
- **Thay đổi (Remediation):**
  - Viết script audit chuyên dụng `audit_e8_ties.py` tạo ra `e8_policy_tie_summary.json` và `e8_policy_tie_audit.csv`.
  - Cập nhật văn bản Section 7.3: "Across all 16 mask-size $\times$ target $\times$ weighting conditions, missing-first attains the minimum mean AUWBC; it is tied in all four one-hidden-cell conditions and strictly lowest only in the 12 multi-cell conditions. Thus 'first' does not mean a strict win in every condition."
  - Nhấn mạnh masks và seeds là *design variation*, không phải bệnh nhân độc lập.
- **Vị trí (Location):** `soict_siteconfound/manuscript/paper.tex:743-747`, `soict_siteconfound/audit_e8_ties.py`.
- **Bằng chứng / Test:** `test_revision_v6_audits.py::test_e8_tie_audit_does_not_turn_ties_into_strict_wins`.
- **Trạng thái (Status):** Đã xử lý (Resolved).

#### Item 4.3: Đối chiếu các điểm chưa thống nhất trong số liệu
- **Nhận xét (Finding):**
  1. Đối chiếu Camelyon 68 slides/2 sites trong Bảng 2 so với 97 slides/5 centres ở §7.3.
  2. Đối chiếu Phikon uniform accuracy 0.964 trong bảng so với 0.965 trong văn bản.
  3. Kiểm tra patient grouping ở Camelyon16.
  4. Xác minh metadata Patho-Bench.
- **Xác minh & Thay đổi (Resolution):**
  1. *Camelyon cohort count:* 68 slides/2 sites trong Bảng 2 là tập con lịch sử từ TCGA-Lung/Camelyon; trong khi 97 slides/5 centres ở §7.3 là tập frozen benchmark hoàn chỉnh của PathoROB-Camelyon ($22{,}402$ patches, 97 slides, 5 centres: 11,224 train / 5,719 val / 5,459 reference). Đã làm rõ sự khác biệt giữa hai tập con này trong văn bản.
  2. *Phikon accuracy:* Con số 0.96443 là uniform-$Q$ standardized accuracy (làm tròn 0.964 trong Table 5), trong khi 0.96538 là pooled accuracy (làm tròn 0.965). Văn bản Section 7.3 đã được đồng bộ để nêu rõ cả hai đại lượng: "Phikon's reference pooled accuracy is 0.965 and its uniform-$Q$ accuracy is 0.964, versus 0.911 uniform-$Q$ for ResNet-50 (Table 5)."
  3. *Camelyon16 patient grouping:* Ghi rõ giới hạn: Camelyon17 có định danh bệnh nhân được xác thực, trong khi Camelyon16 không có metadata bệnh nhân sinh học nên không đánh giá được leakage cấp bệnh nhân tại đây.
  4. *Patho-Bench:* Ghi nhận đúng kết quả kiểm toán metadata: không tìm thấy cột site hay scanner tường minh trong 95 splits đã audit; giữ kết luận trong phạm vi audit, không suy diễn vượt quá bằng chứng.
- **Vị trí (Location):** `soict_siteconfound/manuscript/paper.tex:739-747`, Table 2, Table 5.
- **Bằng chứng / Test:** `test_siteconfound.py`, `results/revision_v5/FINAL_ARTIFACT_SHA256SUMS.txt`.
- **Trạng thái (Status):** Đã xử lý (Resolved).

---

### BƯỚC 5 — ĐÓNG GÓP VÀ KHẢ NĂNG TÁI LẬP

#### Item 5.1: Định vị Novelty trung thực
- **Nhận xét (Finding):** Định vị rõ đóng góp của CABV so với PathoROB, site-signature literature và partial identification; nêu rõ CABV giúp quyết định gì vượt trên bảng contingency table.
- **Xác minh & Thay đổi (Resolution):**
  - Section 1 và Section 2 làm rõ: Bảng contingency chỉ kiểm đếm tần suất ô quan sát được. CABV chuyển bảng này thành certificate khả định danh (identifiability certificate) đối với một *target distribution $Q$ đã được tuyên bố trước*.
  - CABV cung cấp sharp partial-identification bounds cho target estimand mở rộng, định lượng trực tiếp missing mass $\omega$, và phát hiện khi nào một benchmark patient-disjoint thực chất không thể phân biệt mô hình học đặc trưng bệnh học với mô hình học phím tắt site.
  - Cung cấp ví dụ luồng tối giản: Registry $\to$ Declared Target $\to$ Support Certificate $\to$ Identified Bounds $\to$ Quyết định (Bác bỏ claim điểm / Thu thập thêm ô thiếu / Khai báo target hẹp hơn).
- **Vị trí (Location):** `soict_siteconfound/manuscript/paper.tex:80-125`, `theory_revised.tex`.
- **Trạng thái (Status):** Đã xử lý (Resolved).

---

### BƯỚC 6 — BIÊN TẬP VÀ KIỂM TRA TRỰC QUAN PDF

#### Item 6.1: Viết lại Abstract và đồng bộ tuyên bố
- **Nhận xét (Finding):** Viết lại abstract ngắn gọn, trực diện quanh vấn đề, phương pháp, kết quả và giới hạn; đồng bộ mọi tuyên bố trong toàn bài.
- **Xác minh & Thay đổi (Resolution):** Abstract đã được viết lại hoàn toàn trong `abstract_revised.tex`, loại bỏ chi tiết tên file hay version nội bộ; trình bày cô đọng vấn đề support deficiency, định nghĩa $\omega$, kết quả thực nghiệm OOF và giới hạn ngoại suy.
- **Vị trí (Location):** `soict_siteconfound/manuscript/abstract_revised.tex`, `paper.tex:21-36`.
- **Trạng thái (Status):** Đã xử lý (Resolved).

#### Item 6.2: Build PDF và kiểm tra trực quan
- **Nhận xét (Finding):** Build PDF, kiểm tra phân bổ trang, overfull boxes, citations, hình ảnh và công thức.
- **Xác minh & Thay đổi (Resolution):**
  - PDF được biên dịch bằng Tectonic. Kết quả: 15 trang hoàn chỉnh.
  - Trang 1–12: Toàn bộ nội dung chính (Tiêu đề, Abstract, Sec 1–9, Bảng 1–5, Hình 1–2).
  - Trang 12: Section 9 Conclusion kết thúc ở dòng cuối trang 12.
  - Trang 13: Bắt đầu Disclosure và References.
  - Trang 13–15: Toàn bộ 36 citations hợp lệ từ `references.bib`, không có unresolved references (`??` hay `[?]`).
- **Vị trí (Location):** `soict_siteconfound/manuscript/paper.pdf`.
- **Trạng thái (Status):** Đã xử lý (Resolved).

---

## Part 2: Danh sách đầu vào / Quyết định còn cần Tác giả (Author Decisions Remaining)

Các mục sau đây thuộc quyền tác giả và thông tin cá nhân/thể chế, không được tự ý điền:
1. **Thông tin tác giả và cơ quan (Author Names & Affiliations):** Hiện đang để ẩn danh theo quy định double-blind review của hội nghị. Khi nộp bản final camera-ready (nếu được chấp nhận), tác giả cần cập nhật tên, trường/viện, email và ORCID vào `paper.tex`.
2. **Khai báo tài trợ và xung đột lợi ích (Funding & Competing Interests):** Mục `\begin{credits}` ở trang 12–13 hiện ghi chú *"To be completed by the authors before submission"*. Tác giả cần bổ sung mã đề tài tài trợ hoặc tuyên bố không có xung đột lợi ích.
3. **Repository Public URL:** Hiện trong bài chỉ ghi nhận artifact nội bộ cục bộ. Khi tác giả sẵn sàng mở mã nguồn (open-source), cần cập nhật đường dẫn URL repository chính thức vào bản thảo.

---

## Part 3: Đánh giá cuối trung thực về Điểm yếu Khoa học còn tồn tại (Honest Scientific Limitations)

Mặc dù bản sửa đổi v6 đã giải quyết triệt để các lỗ hổng lý thuyết và thực nghiệm, bài báo vẫn có các giới hạn khoa học thực tế cần được thừa nhận minh bạch:
1. **TSS chỉ là biến đại diện (Proxy):** Mã TCGA TSS phản ánh cơ sở gửi mẫu, không nhất thiết tương ứng 1-1 với máy quét kỹ thuật số đơn lẻ. Một bệnh viện có thể sử dụng nhiều máy quét khác nhau hoặc thay đổi giao thức theo thời gian.
2. **Không chứng minh nhân quả (No Causal Claim):** Khoảng cách hiệu năng quan sát được giữa seen và unseen sites phản ánh sự kết hợp giữa shortcut learning, độ lệch đặc trưng mô học (covariate shift), và phân bố ca bệnh, không phải là ước lượng tác động nhân quả thuần túy của site.
3. **Phụ thuộc vào Split cố định ở ngoại kiểm:** Kết quả trên PathoROB-Camelyon được thực hiện trên một split cố định có sẵn. Mặc dù đã kiểm tra tính nhạy cảm với 2 encoder khác nhau (ResNet-50 và Phikon), kết quả chưa khái quát hóa cho mọi mô hình foundation models.
4. **Camelyon16 thiếu Metadata bệnh nhân:** Do thiếu thông tin bệnh nhân sinh học ở Camelyon16, không thể loại trừ hoàn toàn khả năng rò rỉ cấp bệnh nhân giữa các slide trong phần dữ liệu này.
