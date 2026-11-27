# Deep-Research Briefs — 4 paper (W8Yi Suite)

> Mục đích: mỗi brief là **danh sách câu hỏi deep-research phải trả lời** để (a) xác minh novelty
> (tránh bị scoop), (b) map SOTA + baseline chính xác, (c) chốt convention metric/method, (d) lộ pitfall.
> Copy từng khối vào tool deep-research. Khi có kết quả, mang về để tôi chốt thiết kế thực nghiệm.

---

## 0. KHỐI DÙNG CHUNG — kiểm chứng nền (làm trước, áp cho cả 4)

**Hướng:** xác minh các "sự thật nền" mà cả 4 bài dựa vào, vì nếu sai thì cả suite lệch.

Câu hỏi deep-research:
1. **Dataset `W8Yi/tcga-wsi-uni2h-features`**: file tree thực tế gồm bao nhiêu project, số slide mỗi project?
   Schema H5 chính xác (`features`, `coords`, `coords_patching`, `annots`)? dtype, shape, đơn vị toạ độ (level-0?)?
   Có thật giữ *tất cả* tissue tile không, hay vẫn lọc? QC overlay là gì, format gì? README có còn mâu thuẫn
   ("chỉ HNSC") không?
2. **UNI2-h**: kiến trúc (ViT-H/14?), embedding dim (1536?), patch size / magnification (256 @ 20x?),
   license (CC-BY-NC-ND?), điều khoản dùng học thuật. So sánh với release `MahmoodLab/UNI2-h-features`:
   khác biệt chính xác là gì (subsample vs full coverage)?
3. **TCGA barcode**: cấu trúc chuẩn GDC để parse case (`[:12]`), TSS (`[5:7]`), sample_type (`[13:15]`).
   Bảng sample-type code (01 = primary solid tumor, 11 = normal…). Một case có nhiều slide đến mức nào?
4. **MICCAI workshop landscape**: workshop nào phù hợp nhất cho computational pathology / MIL / domain-adaptation /
   interpretability (COMPAYL, MILLanD, GRAIL, DART, DALI, MOVI…)? Scope, deadline điển hình, độ cạnh tranh,
   yêu cầu page limit, có proceedings (LNCS) không? Deadline MICCAI 2026 vs 2027 cụ thể.
5. **Feature-only MIL convention**: cách báo cáo chuẩn ở venue pathology (split patient-level, số seed, ECE/Brier,
   bootstrap/DeLong) — convention nào reviewer kỳ vọng.

---

## 1. P1 — Token Economy (efficiency, USP "all tiles")

**Hướng/giả thuyết:** trên full-coverage bag, phần lớn token dư thừa; một bộ chọn token *budget-aware*
(coverage không gian + đa dạng đặc trưng) giữ ≥95% AUROC ở ≤15% token, vượt random/attention.

Câu hỏi deep-research:
1. **Đã có ai làm token/patch pruning hay budget study trên WSI MIL chưa?** Tìm chính xác: patch sampling,
   token reduction, "how many patches", coreset/submodular selection cho WSI, sparse-attention MIL. Liệt kê
   method gần nhất + họ dùng dataset/feature nào (có ai dùng *full-coverage* release chưa?).
2. **Method selection nào là SOTA** cho chọn subset đại diện: farthest-point sampling, k-center, DPP,
   submodular maximization, herding, attention-based selection? Cái nào hợp feature-space WSI?
3. **Novelty cần xác minh:** điểm mới của P1 có phải là "lần đầu trên full-coverage" + "hybrid coverage+diversity"
   thắng random/attention? Có paper nào đã chứng minh "X% patch là đủ" trên TCGA chưa? Nếu có, con số bao nhiêu?
4. **Baseline & metric convention:** efficiency report chuẩn (FLOPs, peak-mem, throughput) trong WSI papers?
   Cách so công bằng giữa các budget?
5. **Pitfall:** sampling gây lệch lớp / mất vùng hiếm — paper trước xử lý thế nào (stratified? density-aware?).

---

## 2. P2 — Pan-cancer Hierarchical + Open-set (accuracy + OOD)

**Hướng/giả thuyết:** trên 33-class TCGA, phân cấp taxonomy + open-set rejection + calibration cho kết quả
tốt và an toàn hơn flat 33-way, đặc biệt ở lớp hiếm và mẫu OOD.

Câu hỏi deep-research:
1. **Pan-cancer slide classification SOTA:** ai đã làm phân loại nhiều loại ung thư TCGA ở slide-level
   (UNI, CONCH, Prov-GigaPath, TITAN, CHIEF…)? Con số macro-F1/accuracy điển hình? Có ai dùng **hierarchy** chưa?
2. **Hierarchical classification trong pathology/medical imaging:** method nào (hierarchical softmax,
   coarse-to-fine, tree loss)? Đã áp lên WSI chưa?
3. **Open-set / OOD rejection trong computational pathology:** energy-based, MaxLogit, ODIN, conformal,
   evidential — cái nào đã dùng cho WSI? Protocol mô phỏng OOD (leave-class-out / leave-family-out) có chuẩn nào?
4. **Calibration ở WSI scale:** ECE/Brier/temperature-scaling trong pathology — convention báo cáo, kết quả điển hình.
5. **Novelty cần xác minh:** "hierarchy + open-set + calibration trong một framework slide-level pan-cancer"
   đã ai làm trọn gói chưa? Nếu từng phần đã có, điểm hợp nhất của P2 đứng ở đâu?
6. **Pitfall:** BRCA split curator (IDC/OTHERS) phi chuẩn GDC — có gây vấn đề định nghĩa nhãn không? Lớp hiếm
   (CHOL/DLBC/UVM) ít slide — cách xử lý chuẩn.

---

## 3. P3 — Leave-One-Site-Out / TSS Domain Generalization (robustness)

**Hướng/giả thuyết:** TSS trong barcode TCGA là proxy domain hợp lệ; có site-shift thực sự làm tụt hiệu năng
UNI2-h features; method invariance cải thiện worst-site accuracy; và naive slide-split phồng kết quả giả tạo.

Câu hỏi deep-research:
1. **Site/scanner/domain shift trong pathology FM:** bằng chứng gần đây cho thấy site/scanner làm tụt bao nhiêu?
   Paper nào benchmark robustness của UNI/CONCH/GigaPath trước domain shift? Con số cụ thể.
2. **TSS làm domain label:** đã có ai dùng **TCGA Tissue Source Site** làm nhãn miền để leave-site-out chưa?
   (rất quan trọng — nếu đã có thì novelty của P3 giảm; cần biết họ làm cohort nào, kết quả ra sao.)
   Có biết "site = scanner/staining proxy" mạnh đến đâu (có nghiên cứu nào định lượng không)?
3. **Domain generalization method cho feature-only MIL:** IRM, DANN, GroupDRO, CORAL, V-REx — cái nào đã áp WSI,
   hiệu quả thế nào? Có method DG nào *thiết kế riêng* cho pathology không?
4. **Optimism gap / data leakage trong WSI:** đã có "reproducibility note" nào định lượng slide-split vs
   patient-split phồng bao nhiêu điểm AUROC trên TCGA? Con số tham chiếu.
5. **Novelty cần xác minh:** "benchmark leave-one-TSS-out feature-only đầu tiên trên UNI2-h" — có thật là đầu tiên?
   Hay đã có benchmark site-shift TCGA tương tự (chỉ khác feature/backbone)?
6. **Pitfall:** cohort nào của TCGA có đủ số TSS lớn để leave-site-out có ý nghĩa? Có thống kê phân bố TSS sẵn không?

---

## 4. P4 — Region-Prototype Retrieval + Morphology Atlas (interpretability)

**Hướng/giả thuyết:** biểu diễn slide bằng region-prototype vừa cạnh tranh attention MIL vừa diễn giải được;
dùng cho retrieval (vượt zero-shot UNI) + atlas, với giải thích neo trên QC overlay.

Câu hỏi deep-research:
1. **Slide-level retrieval SOTA:** Yottixel, FISH, SISH, RetCCL, và retrieval bằng FM embeddings (UNI/CONCH).
   Con số Recall@k/mAP điển hình trên TCGA? Zero-shot FM retrieval yếu đến mức nào (top-5 F1 ~?)?
2. **Prototype-based MIL / interpretable MIL:** ProtoMIL, ProtoPNet-style, concept bottleneck cho pathology.
   Method nào, hiệu năng so với attention MIL (CLAM/ABMIL)? Đánh đổi accuracy-vs-interpretability bao nhiêu?
3. **Cách đo interpretability:** prototype purity, region overlap, faithfulness — convention nào reviewer chấp nhận
   khi không có user study?
4. **Morphology atlas / embedding atlas của TCGA:** đã có ai dựng atlas trên UNI2-h hoặc FM khác chưa? Hình thức?
5. **Novelty cần xác minh:** "region-prototype + retrieval + atlas trong một bài, neo giải thích trên overlay"
   — phần nào đã có, phần hợp nhất nào là mới? ProtoMIL + retrieval đã ai ghép chưa?
6. **Pitfall:** prototype dễ học artifact thay morphology — paper trước kiểm chứng/khắc phục thế nào?

---

## 5. Khi mang kết quả deep-research về, hãy trả lời giúp tôi (cho từng bài)

- [ ] Closest prior paper (1–3 cái) + chính xác họ làm gì → **gap còn lại của ta là gì**.
- [ ] Có bị scoop không? Nếu có, ta **xoay góc** thế nào để vẫn còn đóng góp.
- [ ] Baseline bắt buộc phải so (tên cụ thể) + dataset/feature họ dùng.
- [ ] Metric + protocol convention reviewer kỳ vọng ở venue đó.
- [ ] Con số tham chiếu (SOTA hiện tại) để biết ta cần đạt mức nào.
- [ ] Workshop cụ thể + deadline + page limit.
