# W8Yi Suite — Master Plan (4 paper, MICCAI workshop)

Ngày lập: 2026-05-31 · Branch: `w8yi-suite` · Trạng thái: PLANNING

---

## 0. Tại sao chọn ĐÚNG 4 cái này (từ 12 ý tưởng trong `1.md` + `2.md`)

Nguyên tắc lọc — một paper chỉ vào suite nếu thỏa **cả 4**:
1. **Đóng góp rõ ràng** (không phải "benchmark thuần"): có method/finding cụ thể reviewer ghi nhận được.
2. **Feature-only khả thi**: chỉ cần `features` + `coords` (+ overlay), KHÔNG cần raw WSI, KHÔNG cần ghép TCGA-CDR/RNA-seq → loại bỏ rủi ro data-matching.
3. **Khai thác điểm độc nhất của W8Yi**: full tissue coverage / QC overlays / curated 33-project — thứ official MahmoodLab release KHÔNG có.
4. **Phân biệt nhau**: 4 paper phủ 4 trục khác nhau (efficiency / accuracy+OOD / robustness / interpretability), không giẫm chân.

### Bảng quyết định (12 → 4)

| Ý tưởng gốc | Trục | Vào suite? | Lý do |
|---|---|:---:|---|
| A1 Token-budget | Efficiency | ✅ **P1** | Khai thác USP "all tiles" mạnh nhất — paper này **chỉ làm tốt được trên W8Yi**. Số liệu cụ thể, dễ thắng. |
| B1 Pan-cancer hierarchical + open-set | Accuracy+OOD | ✅ **P2** | Nhãn nội bộ (không cần data ngoài), open-set + calibration là đóng góp method thật. "To mà an toàn". |
| B6 DG theo TSS | Robustness | ✅ **P3** | Hot topic 2026, không cần data ngoài, tái dùng hạ tầng split. Benchmark + method. |
| B5 Retrieval + atlas (nuốt A5 prototype) | Interpretability | ✅ **P4** | Khai thác `coords`+overlay cho diễn giải, figure đẹp, tái dùng encoder P1/P2. |
| A2/B2 Graph transformer | Spatial | ❌ | Field quá đông (Patch-GCN/GTP/MulGT), novelty khó tại workshop, compute nặng. `coords` vẫn được dùng trong P1/P3/P4. |
| B3 Survival / B4 Omics | Clinical | ❌ | Cần ghép TCGA-CDR / GDC RNA-seq → đội rủi ro + thời gian. Để dành nếu nâng cấp lên journal sau. |
| A3 Split audit | Reproducibility | ⤵ gập vào P3 | Bản thân hơi "mỏng" cho workshop; thành một phần (optimism-gap) của P3. |
| A4 QC robustness | Robustness | ⤵ gập vào P4 | Overlay không phải ground-truth → chỉ dùng làm covariate/visualization trong P4. |
| A6 Camelyon tile-ranking | Cross-dataset | ❌ | Cần re-extract raw WSI → phá thế mạnh feature-only, đắt nhất (7-10 tuần). |

**Kết luận:** suite = P1 (efficiency) + P2 (accuracy+OOD) + P3 (robustness) + P4 (interpretability).
Bốn trục bổ trợ nhau, kể được một câu chuyện mạch lạc về "học slide-level trên public foundation features".

---

## 1. Hạ tầng tầng-0 (build MỘT lần, dùng cho cả 4 paper)

Đây là phần làm trước tiên. ~50% đã có sẵn ở repo HIER-MIL → **copy** sang `common/`, không import.

| Thành phần | Trạng thái | Ghi chú |
|---|---|---|
| `common/manifest/` — crawl file tree W8Yi, đọc H5, parse barcode | Cần build | `case = barcode[:12]`, `TSS = barcode[5:7]`, `sample_type = barcode[13:15]`. **Tin file tree, KHÔNG tin README** (README W8Yi tự mâu thuẫn). |
| `common/splits/` — patient-level k-fold + leave-one-TSS-out | Một phần (logic leakage từ HIER-MIL) | Mọi split phải patient-disjoint. TSS split để dành P3. |
| `common/eval/` — AUROC/AUPRC/macro-F1/ECE/Brier + bootstrap + DeLong | ✅ có (port từ `stat_compare.py`, eval HIER-MIL) | Multiclass macro-OVR đã xử lý. |
| `common/baselines/` — ABMIL, CLAM, TransMIL, DSMIL, Patch-GCN | Một phần | ABMIL/TransMIL có từ GMMamba; thêm CLAM/DSMIL/Patch-GCN. |

**Gate tầng-0 (phải pass trước khi viết paper nào):**
- [ ] Manifest 33 cohort, số slide đếm thực tế khớp ±0 với crawl (log lại, không lấy số README).
- [ ] Leakage check 0 vi phạm trên mọi cohort × mọi fold (patient-disjoint).
- [ ] Baseline zoo reproduce được AUROC hợp lý trên ≥1 cohort (sanity, ví dụ NSCLC AUROC > 0.90).

---

## 2. Thứ tự thực thi + lý do

```
Tầng-0 (hạ tầng) ─┬─> P1 Token Economy   (NHANH NHẤT → validate pipeline + nộp sớm)
                  ├─> P3 DG-by-TSS       (không cần data ngoài, tái dùng split)
                  ├─> P2 Pan-cancer      (cần infra 33-class + thiết kế open-set)
                  └─> P4 Retrieval/Atlas (tái dùng encoder của P1/P2 → làm cuối)
```

- **P1 trước**: rẻ nhất, pure feature-only, baseline có sẵn → vừa ra paper nhanh vừa **kiểm chứng toàn bộ pipeline** cho 3 bài sau.
- **P3 và P2 song song được** sau khi infra xong (P3 thiên data/benchmark, P2 thiên method).
- **P4 cuối**: tái dùng slide-encoder train ở P1/P2 → đỡ compute, tập trung vào retrieval + figure.

---

## 3. Mốc thời gian thực tế (MICCAI workshop)

Hôm nay **2026-05-31**. Deadline workshop MICCAI 2026 thường ~cuối 6/đầu 7 → **quá gấp cho cả 4**.
Khuyến nghị:
- **P1**: nếu cohort NSCLC (đã có sẵn từ HIER-MIL) chạy được sớm → cân nhắc push MICCAI 2026 workshop / hoặc ISBI 2027.
- **P2, P3, P4**: nhắm **MICCAI 2027 workshops** (deadline ~6-7/2027) để giữ chất lượng. Đừng ép 4 bài vào 1 deadline.
- Mỗi paper giữ cùng quy trình tái lập: manifest-first, split cố định, seed table, YAML config, JSON kết quả thô.

---

## 4. Chuẩn chất lượng chung (áp cho cả 4)

- **Split patient-level** bắt buộc, công khai file split.
- **≥3 seed**, report mean ± std + bootstrap 95% CI (đừng chỉ 1 seed).
- **Calibration luôn báo cáo** (ECE, Brier) — điểm cộng ở pathology venue.
- **Baseline mạnh, công bằng**: cùng feature, cùng split, cùng tuning budget.
- **So sánh thống kê**: paired bootstrap / DeLong (port từ `common/eval/`), không tuyên bố "thắng" nếu CI chồng lấn.
- **Ablation** chứng minh từng thành phần đóng góp.
- **Release**: code + splits + configs + raw JSON.

---

## 5. Rủi ro cấp suite + giảm thiểu

| Rủi ro | Ảnh hưởng | Giảm thiểu |
|---|---|---|
| README W8Yi trôi phiên bản (nói "chỉ HNSC") | Sai số liệu cohort | Crawl file tree làm chân lý; log số đếm thực. |
| Một số task subtype "quá dễ" → AUROC bão hòa | Khó cho thấy method thắng | Thêm cohort khó (GBM/LGG), thêm calibration/OOD/worst-site làm trục đánh giá phụ. |
| Mất cân bằng lớp (CHOL 39, DLBC 44…) | Macro-F1 nhiễu | Báo cáo macro + weighted + per-class; prototype reg cho lớp hiếm (P2). |
| BRCA split curator (`BRCA_IDC`/`BRCA_OTHERS`) ≠ chuẩn GDC | Reviewer hỏi | Minh bạch; chạy bản phụ gộp BRCA chứng minh kết luận không phụ thuộc. |
| TSS ≠ scanner hoàn hảo (P3) | Reviewer nghi domain label | Định vị "site-level proxy domain", không claim scanner label. |
| License CC-BY-NC-ND | Pháp lý | Chỉ học thuật/phi thương mại; không phân phối lại model. |

---

## 6. Bản đồ đóng góp (mỗi paper PHẢI nêu rõ — đây là điều bạn yêu cầu)

- **P1**: (1) nghiên cứu token-budget hệ thống đầu tiên trên một release full-coverage; (2) **method chọn token budget-aware** thắng random/attention ở budget thấp; (3) "token economy curve" + khuyến nghị budget thực dụng.
- **P2**: (1) phân loại pan-cancer **phân cấp** giảm nhầm xuyên-cơ-quan; (2) **open-set rejection** vượt softmax; (3) phân tích calibration ở quy mô 33-lớp + prototype reg cho lớp hiếm.
- **P3**: (1) **benchmark leave-one-TSS-out feature-only đầu tiên** trên TCGA UNI2-h (tài nguyên tái dùng); (2) đo **optimism gap** giữa naive/patient/site split; (3) **method invariance** cải thiện worst-site accuracy.
- **P4**: (1) **region-prototype MIL** vừa cạnh tranh vừa diễn giải được; (2) **benchmark retrieval** (coarse + family-fine) vượt zero-shot UNI; (3) **morphology atlas** + giải thích neo trên QC overlay.

Chi tiết kỹ thuật từng paper: xem `P1_…` → `P4_…`.
