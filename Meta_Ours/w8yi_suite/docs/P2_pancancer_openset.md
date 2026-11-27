# P2 — Hierarchical Open-Set Recognition for Pan-Cancer Slide Classification

> **Một câu:** Flat 33-way trên UNI2-h vừa dễ-nhầm-xuyên-cơ-quan vừa mất cân bằng; bài này thêm
> **phân cấp taxonomy + từ chối open-set + calibration** để biến nó thành bài method, không phải leaderboard.

Trục: **Accuracy + OOD** · Venue: COMPAYL / ISBI · Rủi ro: **Vừa** · Dữ liệu ngoài: **Không**

---

## 1. Vấn đề
W8Yi gói sẵn 31 project TCGA solid-tumor (+ BRCA tách `IDC`/`OTHERS` = 33 thư mục). Phân loại 33 lớp
phẳng có 2 vấn đề: (a) nhầm lẫn xuyên-cơ-quan không bị phạt theo cấu trúc, (b) lớp hiếm (CHOL 39,
DLBC 44, UVM 80) bị nuốt. Và trong thực tế lâm sàng, mô hình **phải biết từ chối** khi gặp hình thái
ngoài phân phối. Đây là chỗ để biến benchmark thành method.

## 2. Đóng góp (rõ ràng)
1. **Slide classifier phân cấp** (organ-family → leaf) giảm nhầm xuyên-cơ-quan và nâng lớp hiếm,
   so với flat 33-way.
2. **Open-set rejection** (energy-based + conformal threshold) vượt softmax-confidence trên
   leave-class-out / leave-family-out.
3. **Phân tích calibration ở quy mô pan-cancer** (ECE/Brier per-class) + **prototype regularization**
   ổn định lớp hiếm.

## 3. Method — Dual-Head Hierarchical ProtoMIL
- Encoder bag-level: gated-attention hoặc transformer nhẹ trên embedding 1536-d.
- **Hai head**: nhánh nhãn cha (organ family) + nhánh nhãn lá (project).
- **Prototype** mỗi lớp = moving-average embedding slide; loss kéo gần prototype đúng lớp, đẩy xa lớp khác.
- **Loss**:
  `L = λ1·CE(leaf) + λ2·CE(parent) + λ3·L_proto + λ4·L_calib`
- **Open-set**: energy `E_s = -T·log Σ_c exp(ℓ_{s,c}/T)`; học ngưỡng trên validation để reject.
- **Taxonomy**: gộp `BRCA_IDC`+`BRCA_OTHERS` dưới cha `BRCA`; nhóm theo organ family (squamous /
  adeno / urothelial / CNS / renal …).

## 4. Dữ liệu
- Toàn bộ 33 thư mục (~11.6k slide theo README — **đếm lại bằng crawl**), split patient-level (`barcode[:12]`).
- Open-set mô phỏng bằng **leave-class-out** và **leave-family-out** (vì repo không có nhãn "unknown").
- Augmentation feature-space: tile dropout, bag sub-sampling, coordinate jitter, feature mixup ở bag-embedding.

## 5. Metric & tiêu chí thành công
- **Closed-set**: macro-F1, balanced accuracy, per-class OVR AUROC, ECE/Brier.
- **Open-set**: AUROC (ID vs held-out), FPR@95TPR, risk-coverage curve.
- **Family confusion matrix** để chứng minh giá trị hierarchy.
- **Thành công nếu**: hierarchical > flat ở macro-F1 (đặc biệt lớp hiếm); energy open-set > softmax ở AUROC/FPR@95;
  ECE giảm so với baseline không calib.

## 6. Baseline & ablation
- **Baseline**: mean-pool + linear probe, CLAM, TransMIL, prototype-only centroid.
- **Ablation**: flat vs hierarchical; no-proto vs proto; attention vs transformer pooling;
  softmax vs energy open-set; có/không calib loss.

## 7. Rủi ro & giảm thiểu
| Rủi ro | Giảm thiểu |
|---|---|
| "Chỉ là benchmark" | Đóng góp method = hierarchy + open-set + calib (3 đòn bẩy), không phải thêm backbone. |
| BRCA split curator phi chuẩn | Minh bạch như một phần benchmark; chạy bản phụ gộp BRCA chứng minh kết luận bền. |
| Lớp quá mất cân bằng | Macro + weighted + per-class; prototype reg; báo cáo support từng lớp. |
| Một số lớp "quá dễ" | Nhấn open-set + calibration + family-error làm trục chính, không chỉ accuracy. |

## 8. Figure chủ lực
- Family-level confusion matrix (flat vs hierarchical).
- Risk-coverage / FPR@95 (energy vs softmax).
- Reliability diagram (calibration) trước/sau.
- Prototype visualization cho vài lớp hiếm (neo trên overlay).
