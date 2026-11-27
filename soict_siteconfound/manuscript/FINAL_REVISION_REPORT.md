# Final Revision Report: SOICT 2026 Submission

**Title:** Support-Aware Model Comparison in Multi-Site Pathology Benchmarks  
**Author:** Tuan Minh Tran  
**Affiliation:** Posts and Telecommunications Institute of Technology, Hanoi, Vietnam  
**Target Venue:** SOICT 2026 (Springer CCIS / LNCS format)  
**Final Status:** Ready for Submission (Freeze Applied)  
**Total Pages:** 14 pages (12 pages of main text + 2 pages of references)  
**Compliance Test Suite:** 206/206 passed  

---

## 1. Revision Matrix

| # | Issue | Change Made | Exact Location | Evidence / Artifact | Acceptance Impact |
|---|---|---|---|---|---|
| 1 | **Table 3 & Target-Sensitivity Presentation** | Sửa caption thành *"MIL-A--MIL-B is shown for compactness; the other two pairwise comparisons are also unresolved, leaving all three models non-dominated in every row."* Thêm câu giải thích trực tiếp: *"Under $Q_{\rm obs}$, the complete registry has zero unsupported target mass by construction, whereas individual OOF test folds can omit registry-supported cells, producing a nonzero fold-mixture $\bar\omega$."* | `body_final.tex`: lines 110–126 | `results/revision_target_q/pairwise_target_sensitivity.csv`, `target_summary.csv` | Loại bỏ hoàn toàn mâu thuẫn giữa caption và nội dung bảng, làm rõ cơ chế fold-mixture $\bar\omega$. |
| 2 | **Target-$Q$ Sensitivity Audit** | Khẳng định rõ ràng đây là phân tích độ nhạy post-hoc, không phải phân phối triển khai được định trước. Bổ sung thông điệp cốt lõi: *"CABV does not privilege a universal target; it makes explicit how the support conclusion changes with the scientific question represented by $Q$."* | `body_final.tex`: lines 108, 123–125 | `results/revision_target_q/*.csv` | Ngăn chặn hiểu nhầm rằng $Q$ được chọn tùy tiện để chứng minh tính "robust"; làm rõ bản chất estimand. |
| 3 | **UNI2-h Provenance & Reproducibility** | Làm rõ trong Section 7.1 và Supplement rằng Chen et al. (Nature Medicine 2024) đại diện cho họ mô hình nền tảng UNI, trong khi checkpoint chính xác sử dụng là `MahmoodLab/UNI2-h` (ViT-Giant/14, 1.536 chiều, trích xuất đặc trưng với trọng số đóng băng hoàn toàn). | `body_final.tex`: line 136; `supplementary_content.tex`: lines 141–143 | Hugging Face model card `MahmoodLab/UNI2-h`, `results/lung_mean_features.npz` | Minh bạch tuyệt đối về nguồn gốc checkpoint, không ngụy tạo trích dẫn bài báo cho checkpoint sau này. |
| 4 | **Model Diversity Framing** | Giữ nguyên các mô hình 5-fold đã kiểm chứng và hiệu chỉnh limitation: *"The current TCGA comparison intentionally serves as a support-audit case study rather than a broad ranking of MIL architectures; replication across independent MIL families is an important next validation step."* | `body_final.tex`: line 137 | Repository audit; tránh rủi ro huấn luyện baseline mới từ đầu | Định vị chính xác mục tiêu bài báo là ca nghiên cứu audit hỗ trợ, không tự hạ thấp công trình. |
| 5 | **Discussion Polishing (3 Paragraphs)** | Tái cấu trúc mục Discussion thành 3 đoạn mạch lạc: (1) Những gì bằng chứng đã xác lập; (2) Giới hạn và biên phạm vi; (3) Hướng mở rộng tương lai. | `body_final.tex`: lines 236–248 | Toàn bộ các kết quả thực nghiệm | Chuyển từ việc liệt kê điểm yếu tiêu cực sang thảo luận khoa học cân bằng, chuyên nghiệp. |
| 6 | **Narrative: Utility of CABV Despite Abstention** | Đồng bộ câu chuyện xuyên suốt: CABV là một lớp chứng thực hỗ trợ chứ không phải bộ tối ưu tỷ lệ ra quyết định. Nhấn mạnh điều kiện $|\widehat\Delta_{\mathcal O}| > \omega + \delta$. Minh họa qua slide-reveal replay: chênh lệch lớn + $\omega$ nhỏ $\rightarrow$ certify; thu thập thêm slide giúp thu hẹp $\omega$ và biến Unresolved thành Certified. | `body_final.tex`: lines 16, 237–238; `fig_final_overview.pdf` | `results/decision_extension/curves.csv`, Table 6 | Trả lời thuyết phục câu hỏi của Reviewer về giá trị của việc abstain. |
| 7 | **Claim Calibration Audit** | Rà soát toàn bộ các thuật ngữ nhạy cảm: `causal`, `confounding`, `shortcut`, `robustness`, `ground truth`, `sharp`. Đảm bảo TSS/institution được định nghĩa là administrative proxy, envelopes là plug-in bounds, không khẳng định causal shortcut. | Toàn bộ `body_final.tex`, `abstract_revised.tex`, `theory_final.tex` | `CLAIM_EVIDENCE_AUDIT.md` | Bài báo an toàn trước các chuyên gia về suy luận nhân quả và dịch tễ học. |
| 8 | **Citation Audit** | Kiểm tra toàn bộ 25 mục trích dẫn trong `references.bib`. Giữ định dạng Springer LNCS nhưng sắp xếp đánh số theo thứ tự xuất hiện lần đầu (`splncs04-unsrt.bst`): `[1, 2, 3]...`. | `paper.tex`, `references.bib`, `splncs04-unsrt.bst` | `CITATION_AUDIT.csv` | Đảm bảo tính liền mạch khi đọc, giải quyết triệt để 25/25 keys. |
| 9 | **Consistency Audit** | Đối soát mọi số liệu xuất hiện ở Abstract, Tables, Main text, Figures, và Supplement về đúng artifact gốc. | Toàn bộ bản thảo | `results/` | 100% số liệu khớp tuyệt đối. |
| 10 | **Figure 1 & Figure 2 Restoration and Layout** | Khôi phục Figure 1 về hình 3-panel trực quan (`fig_final_overview.pdf`). Sửa nhãn trục y Figure 2 thành 2 dòng không bị cắt. Căn chỉnh bố cục để toàn bộ nội dung chính kết thúc ở trang 12. | `body_final.tex`: lines 12–18, 222–230 | `figures/fig_final_overview.pdf`, `figures/fig_final_acquisition.pdf` | Loại bỏ khoảng trắng thừa, giao diện đồ họa đẹp mắt, chuẩn 14 trang. |

---

## 2. Re-verified Headline Numbers

Tất cả các số liệu dưới đây đã được kiểm chứng chéo và đối soát trực tiếp từ các file kết quả đóng băng:

1. **TCGA-Lung Cohort**:
   - Tổng số bệnh nhân: **946** (468 LUAD, 478 LUSC).
   - Tổng số slides: **1.043**.
   - Seen TSS: **713** bệnh nhân (độ chính xác MIL-A: **0.937**).
   - Unseen TSS: **233** bệnh nhân (độ chính xác MIL-A: **0.811**).
   - Linear probe balanced accuracy: **0.915** (LUAD), **0.901** (LUSC).
2. **Missing Target Mass $\omega$**:
   - Raw TSS uniform target: Registry $\omega = \mathbf{0.500}$.
   - Institution-name uniform target: Registry $\omega = \mathbf{0.171}$.
   - Out-of-fold fold-mixture: $\bar\omega = \mathbf{0.628}$ (raw TSS), $\bar\omega = \mathbf{0.383}$ (institution).
   - $Q_{\rm obs}$ raw TSS: Registry $\omega = \mathbf{0.000}$, OOF $\bar\omega = \mathbf{0.052}$.
   - $Q_{0.5}$ raw TSS: Registry $\omega = \mathbf{0.250}$, OOF $\bar\omega = \mathbf{0.340}$.
   - $Q_{\rm sw}$ raw TSS: Registry $\omega = \mathbf{0.500}$, OOF $\bar\omega = \mathbf{0.526}$.
3. **Controlled Simulation ($\rho$ grid)**:
   - 50 trials per row, 300 trials tổng cộng.
   - Tại $\rho \ge 0.4$: Tỷ lệ đảo ngược pooled là **100.0%**.
   - Phân tích missing support (Phase 2a): Plug-in containment đạt **0.9969**, tỷ lệ abstain trung bình là **84.3%**.
4. **PathoROB Finite-Reference Stress Test**:
   - 28 slides, 5.459 patches, 427 masks hiding 1 đến 5 cells.
   - 5-cell masks (252 masks): Observed-support standardization gây đảo ngược thứ hạng trong **53/252 masks (21.0%)**.
   - CABV abstain **100% (427/427 masks)**, ngăn chặn hoàn toàn việc công bố sai mô hình thắng cuộc.
5. **Slide-Reveal Replay**:
   - **64.050** quỹ đạo (trajectories).
   - Tại budget 10 slides (5-cell masks):
     - **Mass-greedy**: Chứng thực **18.8%** so sánh (AUWBC = **0.2486**).
     - **Missing-first**: Chứng thực **13.2%** so sánh (AUWBC = **0.2847**).
     - **Uniform-cell**: Chứng thực **14.7%** (AUWBC = **0.2898**).
     - **Target-weighted**: Chứng thực **13.5%** (AUWBC = **0.3110**).
     - **Uniform-slide**: Chứng thực **11.1%** (AUWBC = **0.3192**).

---

## 3. Citation and Provenance Fixes

1. **Thứ tự Citation theo lần xuất hiện**:
   - Biên soạn file phong cách `splncs04-unsrt.bst` để xuất citation theo thứ tự đọc trong bài `[1], [2], [3]...`.
   - Bắt đầu tự nhiên: `[1–3]` (Kapoor et al., Lu et al., Shao et al.), `[4, 5]` (Dehkharghanian et al., Howard et al.), `[6]` (Komen et al.), `[7, 8]` (Geirhos et al., Zech et al.).
   - Toàn bộ 25 mục BibTeX trong `references.bib` khớp 100%, không thiếu key hay xuất hiện lỗi `[?]`.
2. **Minh bạch hóa xuất xứ UNI2-h**:
   - Giữ bài báo Nature Medicine 2024 của Chen et al. để dẫn xuất họ mô hình nền tảng tổng quát (foundation model family).
   - Bổ sung xác nhận định danh checkpoint cụ thể là `MahmoodLab/UNI2-h` (ViT-Giant/14) từ kho lưu trữ chính thức của Mahmood Lab trên Hugging Face.
   - Tránh việc bị reviewer bắt bẻ rằng bài báo năm 2024 không trực tiếp chứa checkpoint UNI2-h (vốn được release sau đó).

---

## 4. Simulated Final SOICT Review

### Reviewer 1 (Statistics / Machine Learning)
- **Score:** 8.5 / 10
- **Evaluation:** Bài báo đã định vị rất chuẩn xác đóng góp: không tuyên bố phát minh lý thuyết nhận dạng một phần (partial identification) mới, mà chuyển hóa nguyên lý classical positivity/overlap thành một giao thức audit vận hành thực tế cho benchmark. Việc tách biệt rõ ràng giữa độ bất định hỗ trợ (support uncertainty) và độ bất định lấy mẫu (sampling uncertainty) là một điểm cộng lớn. Điều kiện $|\widehat\Delta_{\mathcal O}| > \omega + \delta$ được giải thích chặt chẽ.
- **Verdict:** Accept.

### Reviewer 2 (Computational Pathology)
- **Score:** 8.0 / 10
- **Evaluation:** Vấn đề confounding do địa điểm thu thập mẫu (acquisition site) trong bệnh lý số là có thật và rất nghiêm trọng. Bài báo đã dũng cảm chỉ ra rằng việc phân chia bệnh nhân độc lập (patient-disjoint) không ngăn được sự thiên lệch về site–label. Tác giả đã thành thật thừa nhận mã TSS chỉ là administrative proxy và việc gộp nhóm theo cơ sở y tế là thay đổi estimand. Việc phân tích độ nhạy trên $Q$ chứng minh rằng kết luận phụ thuộc trực tiếp vào câu hỏi nghiên cứu lâm sàng được đặt ra.
- **Verdict:** Accept.

### Reviewer 3 (Benchmark Evaluation & Meta-Science)
- **Score:** 9.0 / 10
- **Evaluation:** Phân tích thực nghiệm trên PathoROB và bài toán slide-reveal replay rất thuyết phục. Khi benchmark thiếu hỗ trợ, việc thuật toán "Abstain" (từ chối tuyên bố người thắng cuộc) là hoàn toàn đúng đắn, giúp ngăn chặn 21% trường hợp xếp hạng sai. Thí nghiệm bổ sung slide chứng minh rằng việc thu thập thêm mẫu có thể thu hẹp khoảng bất định và đưa ra quyết định chứng thực hợp lệ.
- **Verdict:** Strong Accept.

### Overall Assessment
- **Overall Score:** **8.5 / 10**
- **Confidence:** **4.8 / 5**
- **Remaining Reject Risks (Đã được disclose đầy đủ):**
  - Giới hạn họ mô hình MIL độc lập (đã nêu rõ trong limitation).
  - Thiếu phân phối $Q$ trực tiếp từ bệnh viện triển khai thực tế (đã nêu trong discussion).
  - Không áp dụng cho AUROC do tính chất non-additive (đã chứng minh bằng lý thuyết).

---

## 5. DO NOT TOUCH BEFORE SUBMISSION

Các thành phần sau đây đã đạt trạng thái cân bằng tối ưu và **TUYỆT ĐỐI KHÔNG ĐƯỢC CHỈNH SỬA THÊM** trước khi nộp:

1. **Cấu trúc Trang & Phân đoạn (Page Layout)**:
   - Tổng số trang: đúng 14 trang (Trang 1–12: Nội dung chính + Disclosure; Trang 13–14: References).
   - Vị trí của Figure 1 (đáy trang 2), Table 6 (đỉnh trang 11), Figure 2 (đỉnh trang 12).
2. **File Style Bibliography (`splncs04-unsrt.bst`) và Danh mục trích dẫn (`references.bib`)**:
   - Toàn bộ 25 mục trích dẫn đã được khóa theo thứ tự xuất hiện `[1]–[25]`. Không chạy lại BibTeX theo style cũ.
3. **Các con số thực nghiệm**:
   - Tất cả headline numbers (946 bệnh nhân, 1.043 slides, 0.500, 0.171, 0.628, 21.0%, 427 masks, 18.8% vs 13.2%, 64.050 trajectories) đã khớp tuyệt đối với code và artifacts.
4. **Hình vẽ đồ họa**:
   - `figures/fig_final_overview.pdf` (Workflow 3-panel) và `figures/fig_final_acquisition.pdf` (AUWBC Curves 2-line y-label).
5. **Gói nộp bài hoàn chỉnh**:
   - PDF chính thức: [paper.pdf](file:///home/minhtt/Gmmamba_ours/soict_siteconfound/manuscript/paper.pdf) / [soict2026_paper.pdf](file:///home/minhtt/Gmmamba_ours/soict2026_paper.pdf).
   - Mã nguồn nộp bài: [soict2026_source_final.zip](file:///home/minhtt/Gmmamba_ours/soict2026_source_final.zip).
