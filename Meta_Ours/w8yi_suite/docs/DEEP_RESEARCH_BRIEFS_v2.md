# Deep-Research Briefs — VÒNG 2 (chuyên trị NOVELTY)

> Vòng 1 (`3.md`) đã làm tốt phần thiết kế method/toán/metric nhưng **né phần novelty**:
> chỉ nêu tên đối thủ rồi đi tiếp, không phân định gap, và **bỏ sót paper site-bias kinh điển (P3)**.
> Vòng 2 này CẤM viết lại method/toán. Nhiệm vụ DUY NHẤT: với mỗi bài, **đọc paper đối thủ đích danh**,
> nói chính xác họ làm gì, gap còn lại của ta là gì, và ta có bị scoop không.
>
> **Quy tắc cho deep-research:**
> - Đọc nội dung paper thật (method + experiments), KHÔNG đoán từ tên/abstract.
> - Mỗi claim phải kèm citation truy được (link/DOI/arXiv id). Không có citation = bỏ.
> - Nếu một đối thủ đã làm gần hết ý tưởng của ta → NÓI THẲNG "bị scoop", đừng vòng vo.
> - Output mỗi bài = **bảng 3 cột** (xem mẫu cuối), không phải essay.

---

## 0. KHỐI DÙNG CHUNG — xác minh & đếm số (bắt buộc, làm trước)

1. **Howard et al. (site-bias)** — tìm & đọc: *"The impact of site-specific digital histology signatures
   on deep learning model accuracy and bias"* (nghi là Nature Communications ~2021). Xác nhận tên/tác giả/năm/DOI.
   Họ chứng minh chính xác điều gì về (a) TCGA model học chữ ký theo site, (b) split ngây thơ thổi phồng metric?
   Con số cụ thể? → Đây là tiền đề/đối thủ trực tiếp của P3.
2. Tìm các paper cùng mạch site/batch-bias trên TCGA: Dehkharghanian "Biased data, biased AI"?,
   batch-effect TCGA histology, "hospital signature". Liệt kê 3-5 cái + họ đã làm gì.
3. **Đếm thật trên W8Yi** (không tin README): script crawl filename → unique patient (`barcode[:12]`),
   phân bố TSS (`barcode[5:7]`), sample-type (`barcode[13:15]`), bag-size N mỗi H5. Trả về bảng số thật.
4. **MICCAI workshop** (ta nhắm workshop, KHÔNG phải ISBI/journal như vòng 1 trôi sang): COMPAYL, MILLanD,
   GRAIL, DART, DALI, MOVI — workshop nào nhận đúng chủ đề từng bài? Page limit? Có LNCS proceedings? Deadline
   MICCAI 2026 (đã qua chưa?) và 2027.

---

## 1. P1 — Token Economy · ĐỐI THỦ: PATHS, PTCMIL

Đọc đích danh & trả lời:
1. **PATHS** (hierarchical/efficient WSI, patch selection) — họ chọn patch thế nào? Có report "X% patch đủ giữ
   Y% performance" không? Dataset/feature gì? Có dùng full-coverage bag không?
2. **PTCMIL** (prototype token cluster MIL?) — cơ chế chọn/cluster token? Khác learned-selector + KD của ta ra sao?
3. Tìm thêm: "patch sampling WSI MIL", "coreset / submodular selection WSI", "how many patches are enough
   histopathology", "token pruning MIL". → Có ai ĐÃ làm token-budget curve trên TCGA chưa? Con số họ ra?
4. **Câu tử huyệt:** điểm mới của ta — *"budget study trên full-coverage release + selector (coverage+diversity+
   teacher-fidelity) thắng random/attention"* — có còn nguyên không, hay PATHS/PTCMIL đã chiếm? Nếu chiếm, xoay góc
   nào (ví dụ: chuyển trọng tâm sang "full-coverage cho phép đo upper-bound mà sampled-release không đo được")?
5. Baseline bắt buộc + con số SOTA hiện tại (retained-performance ở 10/20% budget) để biết ta cần đạt mức nào.

---

## 2. P2 — Pan-cancer Hierarchical + Open-set · ĐỐI THỦ: PathTree, TITAN, PathOrchestra

Đọc đích danh & trả lời:
1. **PathTree** (hierarchical WSI classification) — đọc kỹ: họ làm hierarchy thế nào, trên cohort nào, có open-set
   không, có calibration không? → Phần "hierarchy" của ta CÒN mới không?
2. **TITAN / PathOrchestra / CHIEF** (FM pan-cancer slide-level) — con số pan-cancer classification hiện tại
   (macro-F1/acc)? Họ có làm open-set/rejection không? → Ta đứng đâu so với FM.
3. Tìm: "open-set recognition histopathology", "OOD detection WSI", "evidential deep learning pathology",
   "energy-based OOD pathology". → Đã ai ghép hierarchy + open-set + calibration ở pan-cancer slide-level chưa?
4. **Câu tử huyệt:** nếu PathTree đã chiếm "hierarchy" → novelty P2 chỉ còn ở *open-set + calibration ở quy mô
   33-class + protocol leave-family-out*. Như vậy có ĐỦ cho 1 workshop paper không? Hay nên gộp P2 thành phần
   phụ của bài khác?
5. Baseline + con số: macro-F1 / balanced-acc / ECE / open-set AUROC tham chiếu.

---

## 3. P3 — TSS Domain Generalization · RỦI RO SCOOP CAO NHẤT · ĐỐI THỦ: Howard 2021, HASD, ScanGen

Đọc đích danh & trả lời:
1. **Howard et al. site-bias (Khối 0.1)** — sau khi đọc: phần nào của P3 BỊ họ làm rồi? (gần như chắc: "site shift
   tồn tại" + "naive split phồng metric"). → Cái gì của ta CÒN lại?
2. **Đã ai dùng TCGA TSS làm domain label cho leave-one-site-out chưa?** Tìm kỹ: "tissue source site domain
   generalization", "leave-one-site-out TCGA", "site-stratified split WSI". Nếu CÓ → liệt kê họ làm cohort nào,
   method gì, kết quả → ta còn gì để đóng góp?
3. **Robustness của UNI/CONCH/GigaPath trước scanner/site** — đã có benchmark nào đo chưa? Con số tụt bao nhiêu?
   → Nếu đã có, "đo site-shift trên UNI2-h" không còn là đóng góp; phải dồn vào *method*.
4. **HASD, ScanGen** + DG method (DANN/IRM/CORAL/GroupDRO/V-REx) trên WSI — cái nào thật sự cải thiện worst-site,
   con số? Có method DG nào thiết kế RIÊNG cho pathology feature-only không?
5. **Câu tử huyệt:** sau 1-4, novelty thực của P3 có còn đủ cho 1 paper độc lập không? Ba kịch bản, chọn 1:
   (a) còn đủ → giữ, định vị "method invariance feature-only đầu tiên trên UNI2-h leave-TSS-out";
   (b) yếu → **gộp optimism-gap vào P1/P2** như một mục robustness, bỏ P3 độc lập;
   (c) xoay sang góc chưa ai làm (gợi ý kiểm tra: "calibration drift theo site trên FM features" — ít người làm hơn accuracy).

---

## 4. P4 — Region-Prototype Retrieval + Atlas · ĐỐI THỦ: HPL, Yottixel/SISH/RetCCL, ProtoMIL

Đọc đích danh & trả lời:
1. **HPL — Histomorphological Phenotype Learning** (Quiros et al.) — họ ĐÃ dựng morphology atlas trên TCGA chưa?
   Unsupervised hay supervised? Trên cohort nào? → Phần "atlas" của ta CÒN mới không?
2. **Yottixel / SISH / RetCCL** + zero-shot retrieval bằng UNI/CONCH — con số Recall@k / top-5 F1 hiện tại trên
   TCGA? → ta phải vượt mức nào để có ý nghĩa?
3. **ProtoMIL / Additive MIL / Concept MIL** — prototype-based interpretable MIL đã làm gì, đánh đổi accuracy bao
   nhiêu so với CLAM/ABMIL? Đã ai ghép prototype + retrieval chưa?
4. **Câu tử huyệt:** novelty P4 = *region-prototype làm cả retrieval + atlas + giải thích neo trên overlay* — phần
   hợp nhất này có ai làm chưa? Nếu HPL đã có atlas và ProtoMIL đã có prototype → ta khác ở "retrieval grounding +
   overlay explanation" có đủ mạnh không? Xoay góc nếu cần.
5. Baseline + con số SOTA retrieval để đặt mục tiêu.

---

## 5. OUTPUT BẮT BUỘC (mẫu — điền cho TỪNG bài P1-P4)

| # | Closest prior paper (tên + citation) | Họ làm CHÍNH XÁC gì | Gap còn lại của ta (1 câu) | Bị scoop? (Có/Một phần/Không) | Cách xoay góc nếu bị scoop |
|---|---|---|---|---|---|
| 1 | | | | | |
| 2 | | | | | |
| 3 | | | | | |

Kèm theo mỗi bài:
- **Baseline bắt buộc phải so** (tên cụ thể + dataset/feature họ dùng).
- **Con số SOTA hiện tại** (để biết ngưỡng phải đạt).
- **Verdict 1 dòng:** GIỮ / XOAY GÓC / GỘP-vào-bài-khác / BỎ.
- **Workshop đích + deadline.**

> Mang bảng này về, tôi sẽ chốt: bài nào giữ nguyên, bài nào xoay góc, bài nào gộp/bỏ — rồi mới bắt đầu code tầng-0.
