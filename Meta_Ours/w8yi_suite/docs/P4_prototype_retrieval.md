# P4 — Region Prototypes for Interpretable Slide Retrieval & a Pan-Cancer Morphology Atlas

> **Một câu:** Học **region-prototype MIL** vừa cạnh tranh với attention black-box vừa **diễn giải được**,
> dùng nó dựng **benchmark retrieval** + **morphology atlas** với giải thích neo trên QC overlay.

Trục: **Interpretability** · Venue: COMPAYL / MILLanD (MICCAI WS) · Rủi ro: **Vừa** · Làm **sau** (tái dùng encoder P1/P2)

---

## 1. Vấn đề
Attention MIL mạnh nhưng là black-box. Retrieval pathology zero-shot bằng FM embedding hiện còn thấp
(top-5 F1 nhiều FM ~40%). W8Yi có `coords` + **QC overlay** → cho phép vừa retrieval vừa **chỉ ra "vì sao"**
hai ca giống nhau qua các vùng prototype hiển thị trên overlay. Đây là bài interpretability + tài nguyên.

## 2. Đóng góp (rõ ràng)
1. **Region-prototype MIL**: biểu diễn slide bằng prototype vùng (không chỉ centroid toàn slide),
   **cạnh tranh** với attention MIL nhưng **diễn giải được** (prototype ↔ vùng overlay).
2. **Benchmark retrieval**: pan-cancer coarse + family-fine (kidney/lung/breast), vượt zero-shot UNI retrieval.
3. **Morphology atlas + giải thích**: tài nguyên atlas trên không gian UNI2-h + đánh giá explainability bằng
   **prototype purity** và mức chồng phủ region-attention trên overlay (proxy thay user-study).

## 3. Method — ProtoSearch-MIL
- **Slide encoder** + **prototype memory bank** (64–256 prototype, k-means/mini-batch trên tile embedding train).
- **Region assignment**: gán tile→prototype theo `coords` cluster, slide biểu diễn = histogram/prototype-attention.
- **Metric learning** nhẹ trên embedding có sẵn (triplet + prototype consistency + spatial consistency):
  `L = L_triplet + λ·L_proto + μ·L_spatial-consistency`
- **ANN index** cho retrieval nhanh. Train metric head nhỏ (không fine-tune sâu) → nhẹ compute, dễ tái lập.
- **Tái dùng** slide-encoder đã train ở P1/P2 làm khởi tạo.

## 4. Dữ liệu
- Positive/negative coarse = nhãn thư mục project; positive mạnh hơn = organ family / subtype gần.
- Hai benchmark: **pan-cancer coarse retrieval** + **family-fine retrieval** (kidney, lung, breast).
- Split patient-level tuyệt đối (retrieval cực nhạy leakage). Overlay PNG để visualize top-k.

## 5. Metric & tiêu chí thành công
- Recall@1/5/10, mAP, nDCG, macro-F1 của majority-vote top-k, thời gian truy hồi.
- **Explainability proxy**: prototype purity theo nhãn; overlap region-attention vs overlay.
- **Thành công nếu**: ProtoSearch > mean-pool cosine & zero-shot UNI retrieval ở Recall@5/mAP;
  classification từ prototype-histogram kém CLAM ≤1–2 điểm AUC nhưng **diễn giải rõ + train nhanh hơn**.

## 6. Baseline & ablation
- **Baseline**: mean-pool cosine search; centroid prototype; **zero-shot UNI retrieval**; Yottixel-style representative-patch.
- **Ablation**: có/không prototype bank; single vs multi-prototype; organ-specific vs pan-cancer training; số prototype.

## 7. Rủi ro & giảm thiểu
| Rủi ro | Giảm thiểu |
|---|---|
| Bị xem "ứng dụng phụ" | Đóng gói = **benchmark + method + atlas resource** (3 trong 1). |
| Thiếu external validation | Tạo 2 benchmark nội bộ khác nhau + **leave-one-family-out retrieval** làm novelty test. |
| Prototype học artifact thay vì morphology | Lọc QC outlier; kiểm top-tile mỗi prototype bằng overlay + nearest slides. |

## 8. Figure chủ lực
- Top-k retrieval với overlay của query + neighbors (định tính, rất "ăn hình").
- Prototype gallery + purity bar.
- Recall@k / mAP bảng so với zero-shot UNI & baselines.
- Atlas 2D (UMAP) tô theo organ family.
