# P3 — Leave-One-Site-Out: A TSS Domain-Shift Benchmark & Invariance Method

> **Một câu:** Dùng mã **Tissue Source Site** trong barcode TCGA làm nhãn miền, dựng benchmark
> **leave-one-TSS-out feature-only đầu tiên** trên UNI2-h, đo độ tụt khi đổi site, và đề xuất
> method invariance cải thiện **worst-site accuracy**.

Trục: **Robustness/DG** · Venue: DART/DALI / COMPAYL (MICCAI WS) · Rủi ro: **Vừa** · Dữ liệu ngoài: **Không**

---

## 1. Vấn đề
Benchmark pathology FM gần đây cho thấy robustness trước **site/scanner shift** vẫn yếu. TCGA barcode mã hoá
**TSS** (`barcode[5:7]`) → có sẵn nhãn miền **miễn phí**, không cần pixel. W8Yi cho phép làm toàn bộ
trên feature-space công khai. Đồng thời nhiều paper báo cáo trên **slide-level split** → lạc quan giả;
ta định lượng cái gap đó (nuốt ý tưởng A3 split-audit vào đây).

## 2. Đóng góp (rõ ràng)
1. **Benchmark leave-one-TSS-out feature-only đầu tiên** trên TCGA UNI2-h — tài nguyên tái dùng cho cộng đồng
   (script parse barcode + split + protocol).
2. **Optimism gap**: định lượng AUROC/F1 tăng giả tạo khi đi từ leave-site-out → patient-split → naive slide-split.
3. **Invariance method** cho feature-only MIL (IRM / DANN / GroupDRO / CORAL, + tuỳ chọn spatial-smoothness qua
   `coords`) cải thiện **worst-domain accuracy** so với ERM.

## 3. Method — TSS-Invariant MIL
- Mục tiêu: `min_θ Σ_d R_d(f_θ) + λ·Ω_inv(θ)`.
- Biến thể `Ω_inv`: IRM gradient penalty; adversarial domain confusion (`L_y − β·L_d`, DANN-style);
  GroupDRO (tối ưu worst-site); CORAL alignment ở bag-embedding.
- Tuỳ chọn `+ γ·L_spatial-smooth` (Laplacian nhẹ trên đồ thị kNN từ `coords`) để bớt phụ thuộc texture site-specific.
- Encoder: CLAM/TransMIL backbone (cùng feature, cùng split).

## 4. Dữ liệu
- Chọn cohort **đủ đa dạng TSS**: GBM, LGG, BRCA_IDC, KIRC, LUAD, LUSC, UCEC, THCA.
- **Bước 0 bắt buộc**: thống kê số TSS & support mỗi miền từng cohort (README không công bố → audit offline).
  Loại/gộp miền quá nhỏ; báo cáo minh bạch.
- Task label: phân loại project/family trong cohort. Split: leave-one-TSS-out (chính) + pooled-multi-site→unseen-site (phụ).

## 5. Metric & tiêu chí thành công
- macro-F1, balanced accuracy, **worst-domain accuracy**, **DG gap** (in-site − unseen-site), calibration dưới unseen TSS.
- Embedding visualization theo site (trước/sau alignment).
- **Thành công nếu**: (a) chỉ ra optimism gap đáng kể (naive slide-split phồng ≥2–5 điểm AUROC); **và**
  (b) invariance method cải thiện worst-site accuracy có ý nghĩa (paired bootstrap) so với ERM, không mất nhiều in-domain.

## 6. Baseline & ablation
- **Baseline**: ERM + CLAM/TransMIL; GroupDRO; DANN; CORAL.
- **Ablation**: split type (slide vs patient vs site); có/không spatial-smooth; cường độ λ/β; số miền train.

## 7. Rủi ro & giảm thiểu
| Rủi ro | Giảm thiểu |
|---|---|
| TSS ≠ scanner hoàn hảo | Định vị **"site-level proxy domain"**, không claim scanner; vẫn hợp lệ làm domain proxy. |
| Cohort ít site lớn | Chỉ chọn cohort phân bố miền rộng; report support; gộp miền nhỏ. |
| Gap nhỏ → bài yếu | Thêm cohort khó (GBM/LGG); chuyển trọng tâm sang calibration/worst-site nếu accuracy gap nhỏ. |
| Method không thắng ERM rõ | So nhiều method DG; ngay cả "ERM mạnh đến bất ngờ" cũng là finding đăng được (đúng tinh thần benchmark robustness). |

## 8. Figure chủ lực
- Optimism-gap bar (slide / patient / site split).
- Worst-site accuracy theo method.
- t-SNE/UMAP embedding theo site trước/sau invariance.
