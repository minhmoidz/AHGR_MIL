# Nghiên cứu chuyên sâu về bộ dữ liệu TCGA WSI Uni2H trên Hugging Face cho bốn hướng paper

## Tóm tắt điều hành

Bộ dữ liệu **W8Yi/tcga-wsi-uni2h-features** là một nguồn đặc biệt đáng giá cho nghiên cứu slide-level vì nó không chỉ cung cấp embedding **UNI2-h 1536 chiều** ở mức tile, mà còn giữ lại **toàn bộ các tissue tiles sau background filtering**, thay vì chỉ lấy một tập con tissue tiles như bản phát hành pre-extracted features chính thức của Mahmood Lab. README của W8Yi mô tả rõ pipeline trích xuất ở chuẩn **20x-equivalent**, tile size/step size 256, filtering theo HSV và ngưỡng tissue fraction 0.15, sau đó mã hóa bằng **UNI2-h ViT-H/14** thành vector 1536-D; đồng thời mỗi file H5 chứa cả `features`, `coords`, `coords_patching`, và `annots`. Đây là thiết kế rất phù hợp cho các bài toán MIL, retrieval, robustness, và representation learning ở cấp slide. citeturn2view0turn1view2turn3view1

Điểm mạnh lớn nhất của repo này là **độ phủ theo project rất rộng**. Cây thư mục công khai hiện hiển thị 33 project TCGA và README liệt kê số file H5/overlay cho từng project; cộng lại từ bảng coverage trong README cho ra khoảng **11.593 slide-level H5 files**. Tuy nhiên dataset card hiện còn **không nhất quán nội bộ**: phần “Limitations” vẫn ghi “Current public release contains only HNSC”, trong khi cây thư mục và coverage đã hiển thị 33 project; ngoài ra README còn có khả năng **gõ nhầm `TCGA-BLCA_IDC`** trong coverage, trong khi cây thư mục thực tế là `TCGA-BRCA_IDC`. Vì vậy, trước khi chạy thí nghiệm chính thức, cần xem repo như một **dataset already large but metadata card chưa được đồng bộ hoàn toàn**, và phải crawl H5 filenames để xác thực unique patient count, sample-type distribution, và TSS distribution. citeturn1view1turn50view0turn50view2turn50view3

Với yêu cầu chỉ tập trung vào **bốn hướng đã chọn**, đánh giá của tôi là: **hướng Token Economy** và **hướng Leave-One-Site-Out/TSS Domain Generalization** là hai hướng có tỷ lệ “novelty so với effort” tốt nhất, vì chúng khai thác trực tiếp lợi thế “full-coverage bags” và metadata barcode/TSS của TCGA; **hướng Pan-cancer Hierarchical + Open-set** có tác động học thuật cao nhất nhưng khó hơn do lệch lớp, label-space không đồng nhất và rủi ro overconfidence; **hướng Region-Prototype Retrieval + Morphology Atlas** có tính trình diễn rất tốt, dễ tạo câu chuyện paper rõ ràng, nhưng chất lượng paper phụ thuộc mạnh vào việc chứng minh retrieval không chỉ đẹp mắt mà còn hữu ích về mặt định lượng và giải thích mô hình. Nhận định này phù hợp với khoảng trống hiện nay trong literature: WSI token selection vẫn là bài toán mở; pathology foundation models vẫn nhạy với domain shift kỹ thuật; benchmark pathology gần đây cảnh báo mạnh về leakage và thiếu đánh giá robustness; còn retrieval engine hiện tại vẫn chưa thật sự đáng tin cậy ở mức lâm sàng. citeturn55academia1turn35academia0turn32academia0turn54academia0turn30academia2turn30academia3

Nếu mục tiêu là xây dựng **bốn manuscript có xác suất chấp nhận tốt trong dải conference hạng B hoặc journal Q2/Q3**, tôi khuyến nghị triển khai theo thứ tự ưu tiên: **Token Economy → TSS Domain Generalization → Pan-cancer Hierarchical + Open-set → Region-Prototype Retrieval + Atlas**. Thứ tự này cân bằng giữa rủi ro thực nghiệm, thời gian cần thiết để dọn dữ liệu, và độ dễ viết câu chuyện khoa học rõ: bài thứ nhất ăn vào efficiency/coverage, bài thứ hai ăn vào robustness/site-shift, bài thứ ba ăn vào safety-aware classification, bài thứ tư ăn vào interpretability và retrieval-atlas. citeturn2view0turn32academia0turn33academia1turn30academia1

## Hồ sơ dataset và giả định nền

Về mặt nguồn gốc, đây là bộ **derived features** từ **TCGA whole-slide images**, không phát hành raw WSI, mà chỉ công khai **H5 feature files** và **PNG overlay** để QC. README mô tả rõ public layout theo từng project với hai thư mục `features/` và `vis/`; overlay chỉ là artefact QC, **không phải ground-truth annotation**. Mỗi H5 file tương ứng với một slide-level bag, hỗ trợ download theo slide hoặc theo project. citeturn2view0

TCGA theo NCI là một chương trình genomics quy mô lớn đã đặc trưng hóa hơn **20.000 primary cancer và matched normal samples** trên **33 loại ung thư**, và dữ liệu vẫn truy cập qua GDC. Việc repo W8Yi bám theo các TCGA study abbreviations giúp đồng bộ tốt với ecosystem TCGA/GDC cho downstream work. Tuy nhiên cần lưu ý rằng repo đã tách `BRCA` thành `BRCA_IDC` và `BRCA_OTHERS`, trong khi bảng viết tắt chính thức của GDC chỉ có study abbreviation chuẩn là **BRCA**; do đó đây là **custom partition của repo**, không phải taxonomy gốc của TCGA. citeturn58view0turn16view0turn1view1

Bảng coverage công khai trong README cho phép dựng phân bố slide theo project như sau. Tổng số slide H5 ở đây là phép cộng từ coverage của README; đây **chưa phải số patient sau dedup**. Các con số có thể dùng trực tiếp cho thiết kế pilot và budgeting, nhưng không nên dùng làm “n bệnh nhân” trong paper trước khi group theo participant barcode. citeturn50view0

| Project | Số H5 | Project | Số H5 | Project | Số H5 |
|---|---:|---|---:|---|---:|
| ACC | 227 | BLCA | 457 | BRCA_IDC hoặc BLCA_IDC theo README | 838 |
| BRCA_OTHERS | 288 | CESC | 279 | CHOL | 39 |
| COAD | 442 | DLBC | 44 | ESCA | 158 |
| GBM | 858 | HNSC | 472 | KICH | 109 |
| KIRC | 519 | KIRP | 296 | LGG | 833 |
| LIHC | 372 | LUAD | 531 | LUSC | 512 |
| MESO | 87 | OV | 107 | PAAD | 203 |
| PCPG | 196 | PRAD | 449 | READ | 158 |
| SARC | 579 | SKCM | 475 | STAD | 400 |
| TGCT | 248 | THCA | 518 | THYM | 166 |
| UCEC | 566 | UCS | 87 | UVM | 80 |

Ở mức cấu trúc file, mỗi H5 chứa `features` với shape `[1, N, 1536]`, `coords` với shape `[1, N, 2]`, `coords_patching` với shape `[N, 2]`, và `annots` với shape `[1, N, 1]`. README cũng nói rõ cả `coords` lẫn `coords_patching` đều là **tọa độ pixel top-left ở level-0**, còn `annots` hiện là placeholder. Điều này rất quan trọng: repo này đủ để nghiên cứu **spatial MIL, graph MIL, token pruning, retrieval theo vùng, prototype mining**, nhưng **không đủ** để làm segmentation supervision hay patch-level pathology annotation mà không bổ sung nhãn ngoài. citeturn2view0

Pipeline trích xuất đặc trưng của W8Yi tương đối minh bạch: tissue mask được tạo ở mức thumbnail với `mask_max_dim = 2048`, ngưỡng HSV là `saturation >= 20`, `value <= 245`, có median/max/min filters, và tile chỉ được giữ nếu `tissue_fraction >= 0.15`. Sau đó patch được quy về chuẩn **20x-equivalent** với `tile_size_20x = 256`, chuẩn hóa về input **224×224** và encode bằng **UNI2-h**. Ở phía model gốc, model card của UNI2-h xác nhận đây là **ViT-H/14**, `img_size=224`, `patch_size=14`, `embed_dim=1536`, huấn luyện từ hơn **200 triệu tiles** lấy từ hơn **300k–350k slides** tại Mass General Brigham, và được phát hành cho **non-commercial academic research** theo điều kiện sử dụng của Mahmood Lab trên Hugging Face. citeturn2view0turn3view1turn3view2turn1view2turn3view3

Một điểm thiết kế cực mạnh cho ý tưởng patient-level split là hệ barcode TCGA. Tài liệu GDC cho biết barcode TCGA có cấu trúc phân cấp; **participant barcode** nằm ở mức `TCGA-XX-YYYY`, còn **sample type** được mã bằng cặp số như `01` cho **Primary Solid Tumor**, `06` cho **Metastatic**, `11` cho **Solid Tissue Normal**. TSS cũng là thành phần riêng trong barcode. Vì vậy split đúng chuẩn cho mọi paper nên là: group theo **participant barcode** để tránh leakage giữa các slide của cùng bệnh nhân; sau đó mới stratify theo project hay theo site/TSS. Nếu paper nào cần phân tích normal-vs-tumor hoặc filter chỉ primary tumor thì sample type code là cách chính xác nhất để làm. citeturn15view2turn15view3turn14view0

Điểm còn thiếu công khai của dataset là: **số bệnh nhân sau dedup**, **phân bố TSS/site**, **phân bố sample type**, **tỷ lệ `DX`/`TS`/`BS`**, và **số tile N theo slide**. Những thiếu hụt này không cản trở nghiên cứu, nhưng bắt buộc phải được xác thực trước main experiment bằng cách crawl toàn bộ tên H5, parse barcode, và đọc metadata shape của từng H5. Ngoài ra, benchmark pathology gần đây nhấn mạnh nguy cơ **data leakage** trong đánh giá foundation models; vì thế mọi split phải patient-level hoặc site-held-out chứ không được slide-random. citeturn54academia0turn15view2

Sơ đồ pipeline chung nên được hiểu như sau.

```mermaid
flowchart LR
    A[H5 per slide<br/>features N x 1536<br/>coords N x 2] --> B[Barcode parsing<br/>project / patient / sample type / TSS]
    B --> C[Patient-level split]
    C --> D1[Hướng A<br/>Token economy]
    C --> D2[Hướng B<br/>Pan-cancer hierarchical + open-set]
    C --> D3[Hướng C<br/>Leave-one-site-out / TSS DG]
    C --> D4[Hướng D<br/>Region-prototype retrieval + atlas]
    A --> E[QC overlays]
    E --> D1
    E --> D2
    E --> D3
    E --> D4
```

## Bảng so sánh bốn hướng

Bốn hướng dưới đây đều “fit” với đặc tính cốt lõi của W8Yi: **full-coverage tissue tiles**, **tọa độ spatial**, **đa cancer type**, và khả năng **parse barcode** để tạo split sạch. Tuy nhiên mức khó và câu chuyện paper khác nhau. Hướng nào mạnh nhất phụ thuộc vào việc bạn muốn paper nghiêng về thuật toán MIL, robustness, hay hệ thống giải thích/phân tích. Các đánh giá trong bảng sau là **ước lượng nghiên cứu của tôi**, không phải chỉ số tuyệt đối. citeturn2view0turn32academia0turn30academia2turn35academia0

| Hướng | Ý tưởng trung tâm | Mức khó | Mức novelty | Dữ liệu cần thêm | Thời gian hợp lý | Khả năng chấp nhận |
|---|---|---|---|---|---|---|
| Token Economy | Chọn ít token nhưng giữ hiệu năng gần full bag | Trung bình | Cao | Không cần dữ liệu ngoài | 6–7 tháng | Khá cao |
| Pan-cancer Hierarchical + Open-set | Phân loại phân cấp có cơ chế từ chối ca lạ/không chắc | Khá cao | Cao | Không cần dữ liệu ngoài, nhưng cần dọn nhãn kỹ | 7–8 tháng | Trung bình-khá |
| Leave-One-Site-Out / TSS DG | Học representation bền vững trước domain shift theo site/TSS | Cao | Rất cao | Cần parse TSS; có thể cần metadata GDC bổ sung | 7–9 tháng | Khá cao nếu robustness rõ |
| Region-Prototype Retrieval + Atlas | Truy hồi theo vùng kèm prototype và atlas mô học | Trung bình-khá | Cao | Không cần dữ liệu ngoài | 6–8 tháng | Trung bình-khá |

Timeline mẫu 8 tháng phù hợp cho cả bốn hướng như sau; từng hướng chỉ khác ở trọng số effort giữa giai đoạn data audit, ablation, và chuẩn bị hình/giải thích.

```mermaid
gantt
    title Timeline mẫu 8 tháng
    dateFormat  YYYY-MM-DD
    section Dữ liệu
    Crawl H5 + parse barcode + dedup bệnh nhân    :a1, 2026-06-01, 30d
    Kiểm tra phân bố class/TSS/sample-type        :a2, after a1, 20d
    section Mô hình
    Baseline reproduction                         :b1, 2026-07-15, 45d
    Phương pháp đề xuất + tuning                  :b2, 2026-09-01, 45d
    section Đánh giá
    Ablation + robustness + calibration           :c1, 2026-10-15, 35d
    section Viết paper
    Soạn draft chính                              :d1, 2026-11-20, 25d
    Revision + figures + rebuttal pack            :d2, 2026-12-15, 20d
```

## Token economy trên full-coverage bags

Lý do khoa học của hướng này rất mạnh: đa số pipeline WSI hiện đại vẫn phải đánh đổi giữa **bag đầy đủ** và **chi phí tính toán/quadratic attention**, trong khi các hướng gần đây như **PATHS** và **PTCMIL** đều thừa nhận phần lớn patch trong WSI là không nhiều thông tin hoặc cần cơ chế chọn lọc tốt hơn; ở phía thị giác tổng quát, **DynamicViT** cũng cho thấy token sparsification có thể giảm FLOPs mạnh mà vẫn giữ độ chính xác. W8Yi đặc biệt phù hợp cho bài toán này vì README khẳng định repo lưu **toàn bộ tissue tiles** sau filtering, nhờ đó ta có ground truth thực nghiệm cho câu hỏi: “cần bao nhiêu token để xấp xỉ full-bag performance?”. Đây là lợi thế mà các release chỉ sampled tiles không có. citeturn55academia1turn35academia0turn35academia2turn2view0

**Mục tiêu nghiên cứu.** Xây dựng một bộ chọn token theo slide, làm việc trực tiếp trên bag `N × 1536`, sao cho với ngân sách token \(k \ll N\), hiệu năng slide-level classification gần bằng hoặc vượt các chiến lược random/top-k attention truyền thống, đồng thời giảm đáng kể thời gian suy luận và footprint bộ nhớ. Nên đặt mục tiêu định lượng là giữ được ít nhất **95–98% full-bag AUROC** ở các budget 10%, 20%, 30% token cho một số cohort lớn và toàn pan-cancer. Mục tiêu này ăn khớp trực tiếp với literature về MIL efficiency và nhu cầu toàn ngành đối với bag compression. citeturn24academia0turn24academia2turn55academia1

**Câu hỏi nghiên cứu.** Một, chiến lược chọn token nào giữ được thông tin chẩn đoán tốt nhất trên full-coverage bags: chọn theo attention, theo diversity không gian, hay theo prototype importance? Hai, có tồn tại “điểm gãy” theo budget mà sau đó performance giảm đột ngột hay không? Ba, budget tối ưu có phụ thuộc vào mô học/tissue family hay không; ví dụ não, phổi, thận, vú có profile khác nhau? Bốn, các vùng bị coi là “rác” ở một mô hình có thực ra giữ tín hiệu robustness hoặc rare morphology không? Các câu hỏi này đều được mở bởi việc repo W8Yi chủ ý **không lọc artifact quá gắt** để giữ high recall of tissue regions. citeturn2view0turn50view2

**Định nghĩa toán học và giả thuyết.** Với slide \(s\), gọi bag đầy đủ là \(X_s=\{(x_i,c_i)\}_{i=1}^{N_s}\), trong đó \(x_i\in\mathbb{R}^{1536}\) là feature UNI2-h và \(c_i\in\mathbb{R}^2\) là tọa độ. Bộ chọn học được sinh ra tập chỉ số \(S_s\subseteq\{1,\dots,N_s\}\) thỏa \(|S_s|\le k_s\), với \(k_s=\lceil \rho N_s\rceil\) hoặc \(k_s=K\) cố định. Bộ phân loại MIL \(f_\theta\) làm việc trên \(X_s^{(S)}\). Tối ưu đề xuất là
\[
\mathcal{L}
=
\mathcal{L}_{cls}(y_s, f_\theta(X_s^{(S)}))
+\lambda_1 \mathcal{L}_{fid}\!\left(f_\phi(X_s), f_\theta(X_s^{(S)})\right)
+\lambda_2 \mathcal{L}_{div}(S_s)
+\lambda_3 \mathcal{L}_{spa}(S_s),
\]
trong đó \(f_\phi\) là teacher full-bag, \(\mathcal{L}_{fid}\) buộc student-budget bắt chước full-bag logits, \(\mathcal{L}_{div}\) khuyến khích đa dạng feature, và \(\mathcal{L}_{spa}\) khuyến khích phủ đều không gian mô học. Giả thuyết chính là tồn tại một tập con token “đủ giàu” sao cho rủi ro kỳ vọng trên full bag và budget bag chỉ lệch nhỏ:
\[
R(f_\theta \circ \Pi_\rho) - R(f_\phi) \le \epsilon(\rho),
\]
với \(\epsilon(\rho)\) giảm chậm cho tới một ngưỡng \(\rho^\star\). Đây là cách hình thức hóa câu chuyện “token economy” thành một paper thuật toán thay vì chỉ benchmark engineering. Ý tưởng chọn lọc động lấy cảm hứng từ token sparsification và MIL selection gần đây. citeturn35academia2turn55academia1turn35academia0

**Dữ liệu và tiền xử lý.** Dữ liệu chính là toàn bộ 11.593 H5 slide-level bags theo coverage README, ưu tiên bắt đầu từ các cohort lớn và tương đối sạch về semantic label ở mức project như GBM, LGG, KIRC, LUAD, LUSC, UCEC, HNSC, SARC, THCA, cùng các family set như thận \(924\) slide, phổi \(1.043\) slide, não \(1.691\) slide, vú \(1.126\) slide, rồi mới mở ra pan-cancer 33-way. Tiền xử lý tối thiểu gồm squeeze trục đầu của `features`/`coords`, parse participant barcode để patient-level split, có thể filter sample type `01` nếu muốn tránh normal/metastatic lẫn vào bài toán project classification, và chuẩn hóa số token tối đa bằng chunking hoặc pre-indexing cho bag quá lớn. Không cần OCR hay đọc image patch lại vì toàn bộ pipeline này là **feature-only** trên H5. citeturn2view0turn15view2turn14view0

**Phương pháp đề xuất.** Tôi đề xuất kiến trúc hai tầng. Tầng đầu là **selector network** nhận \((x_i, c_i)\) và sinh score \(a_i\); score này được hiệu chỉnh thêm bởi diversity term dựa trên farthest-point sampling hoặc k-center trên không gian \([x_i; \alpha c_i]\). Tầng hai là **budgeted aggregator** dùng một trong ba biến thể: ABMIL/CLAM-style attention, TransMIL-style transformer, hoặc graph pooling nhẹ. Loss chính là cross-entropy; loss phụ gồm (i) KL divergence giữa logits full-bag teacher và budget student, (ii) diversity regularizer để tránh selector chỉ tập trung vào một cluster, và (iii) coverage regularizer để token được chọn không collapse vào một vùng mô học duy nhất. Ở mức augmentation feature-only có thể dùng token dropout, coordinate jitter nhỏ, Gaussian noise nhẹ trên embedding, bag mixup giữa bệnh nhân cùng lớp, và “rare-region masking” để ép mô hình bền khi vùng rất salient bị che. Baseline teacher hợp lý nhất là CLAM và TransMIL trên full bag vì đây là hai reference MIL mạnh và phổ biến. citeturn24academia2turn24academia0turn35academia0

**Validation, ablation và robustness.** Split chuẩn nên là patient-level stratified 70/15/15 hoặc 5-fold patient-level cross-validation cho cohort vừa, với **5 seed** cố định để báo cáo mean ± std. Ablation phải tối thiểu gồm: random sampling; top-k theo attention hậu nghiệm; k-center only; selector only không diversity; selector + diversity; selector + diversity + fidelity teacher; và so sánh fixed-\(K\) với proportional-\(\rho N\). Robustness tests nên gồm: sweep budget từ 5% đến 100%; stress test bằng cách drop ngẫu nhiên 10–30% tokens; corruption test trên artifact-rich slides được xác định bằng overlay QC; và test “rare-region masking” để xem budgeted model có quá phụ thuộc vài token hay không. Metrics quan trọng nhất là macro-AUROC, macro-F1, balanced accuracy, **retained-performance ratio** so với full bag, peak GPU memory, throughput slides/s, và area-under-budget-curve. citeturn2view0turn24academia0turn24academia2turn33academia1

**Baseline để so sánh.** Full-bag CLAM, full-bag TransMIL, mean-pooling + linear head, random token subsampling, k-center/farthest-point sampling, attention top-k sau khi train, và nếu đủ nguồn lực có thể thêm PATHS/PTCMIL như baseline literature-level dù việc tái hiện hoàn toàn trên feature-only setting có thể không hoàn toàn đồng dạng. Ý tưởng paper sẽ mạnh nhất nếu chứng minh phương pháp mới **đạt gần full-bag** nhưng rẻ hơn rõ rệt theo budget curve. citeturn24academia2turn24academia0turn55academia1turn35academia0

**Rủi ro và giảm thiểu.** Rủi ro lớn nhất là selector học “shortcut” theo project-specific morphology rất thô, khiến performance đẹp ở in-domain nhưng kém ổn định. Giảm thiểu bằng teacher-student fidelity, site-stratified validation phụ, và báo cáo thêm calibration. Rủi ro thứ hai là một số rare cues bị loại bỏ khi budget quá thấp; giảm thiểu bằng penalty coverage và hard-mining trên các false negative. Rủi ro thứ ba là bag size rất khác nhau theo slide, làm selector bias về slides lớn; cách giảm là báo cáo cả fixed-K lẫn proportional budget và kiểm tra fairness theo quartile của \(N_s\). citeturn32academia0turn33academia1

**Timeline 7 tháng và checklist viết paper.** Tháng đầu crawl H5 và lập histogram \(N_s\), sample type, participant count; tháng hai dựng baseline full-bag; tháng ba và bốn phát triển selector + teacher fidelity; tháng năm làm full ablation; tháng sáu chạy robustness + cost profiling; tháng bảy viết paper với checklist tối thiểu gồm: mô tả dataset audit, split patient-level, budget protocol, cost metric, retained-performance curve, case studies bằng overlay QC, lỗi/giới hạn. Đây là paper có thể hoàn thiện nhanh nhất trong bốn hướng nếu bạn chốt scope ở 3–5 cohort lớn trước khi mở pan-cancer. citeturn2view0turn33academia1

**Venue mục tiêu.** Conference phù hợp nhất là **ISBI** vì scope chính thức của hội nghị tập trung vào các khía cạnh toán học, thuật toán và tính toán của biomedical imaging; **ICPR** cũng phù hợp nếu paper nhấn vào token selection và cost-aware recognition như một đóng góp pattern recognition tổng quát; **ACM-BCB** phù hợp nếu paper nhấn mạnh downstream utility trên dữ liệu TCGA/bioinformatics hơn là bản thân imaging algorithm. Ở phía journal, shortlist hợp lý là **BMC Bioinformatics** vì scope chính thức bao trùm thuật toán, mô hình, machine learning/AI cho phân tích dữ liệu sinh học; và **Journal of Medical Imaging** nếu bạn làm mạnh phần hiệu năng tính toán, inference cost và biomedical imaging methodology. Tôi giới hạn ở dải venue thường được nhóm nghiên cứu xem là B hoặc Q2/Q3, nhưng do bảng CORE/SJR không truy xuất ổn định trong phiên này, **bạn vẫn phải khóa lại rank/quartile đúng năm nộp trước submission**. citeturn43view0turn43view2turn45view0turn65view0turn60search2

## Phân loại pan-cancer phân cấp với open-set rejection

Khoảng trống của hướng này là rất rõ. TCGA có 33 cancer types ở quy mô lớn, nhưng WSI project classification thuần “flat closed-set” thường vừa **khó hiệu chỉnh xác suất**, vừa **không an toàn** khi gặp ca lạ, cohort lệch, hoặc nhóm hiếm. Trong khi đó, recent foundation-model works như **PathOrchestra** hay **TITAN** cho thấy pan-cancer recognition và rare-disease retrieval là hướng rất nóng, còn **PathTree** nhấn mạnh thêm giá trị của **hierarchical classification** trên WSI. W8Yi phù hợp cho bài toán này vì nó đã cho sẵn slide-level bags trên nhiều project TCGA, đủ để định nghĩa taxonomy phân cấp theo organ system và subtype family. citeturn34academia1turn34academia2turn56academia0turn58view0

**Mục tiêu nghiên cứu.** Xây dựng một mô hình nhận dạng **pan-cancer phân cấp** gồm ít nhất ba mức: mức organ system, mức cancer family, và mức project-level; đồng thời tích hợp cơ chế **open-set/OOD rejection** để từ chối các prediction không chắc hoặc không thuộc phân bố train. Mục tiêu thực tế nên là: mô hình phân cấp phải vượt mô hình flat classifier ở macro-F1 và balanced accuracy, đồng thời giảm false confident predictions nhờ energy-based reject hoặc evidential uncertainty. citeturn56academia0turn62academia0turn62academia1turn63academia3

**Câu hỏi nghiên cứu.** Một, taxonomy phân cấp nào cho TCGA WSI là ổn nhất: theo organ system thuần, hay theo organ rồi project label? Hai, việc học phân cấp có thật sự giúp class hiếm, hay chỉ cải thiện calibration? Ba, energy-based OOD hoặc evidential uncertainty có giúp nhận diện những slide nằm ngoài closed-set tốt hơn softmax confidence hay không? Bốn, split BRCA thành `BRCA_IDC` và `BRCA_OTHERS` của repo có nên được giữ nguyên như custom label hay nên gộp lại để bám taxonomy GDC chuẩn? Đây là câu hỏi quan trọng vì repo không hoàn toàn trùng taxonomy chính thức. citeturn56academia0turn62academia0turn62academia1turn16view0turn1view1

**Định nghĩa toán học và giả thuyết.** Với mỗi slide \(s\), ta có nhãn phân cấp \(y_s=(y_s^{(1)},y_s^{(2)},y_s^{(3)})\), trong đó mức 1 là organ system, mức 2 là family, mức 3 là project/custom subtype. Bộ mã hóa slide sinh representation \(z_s\in\mathbb{R}^d\); head phân cấp trả ra ba phân phối \(\pi^{(l)}_s\). Loss tổng:
\[
\mathcal{L}
=
\sum_{l=1}^{3}\lambda_l\,\mathrm{CE}(y_s^{(l)},\pi_s^{(l)})
+\gamma\,\mathcal{L}_{cons}
+\eta\,\mathcal{L}_{cal},
\]
trong đó \(\mathcal{L}_{cons}\) phạt các prediction mâu thuẫn giữa các mức, ví dụ dự đoán mức organ là “kidney” nhưng project-level lại rơi vào “LUAD”. Với open-set, ta dùng energy score
\[
E(x)=-T\log \sum_{c}\exp(f_c(x)/T),
\]
và từ chối nếu \(E(x)>\tau\). Giả thuyết là ràng buộc phân cấp tạo representation bền hơn và energy score sẽ phân biệt ca in-distribution với out-of-taxonomy tốt hơn softmax maximum. Nếu bạn muốn version mạnh hơn, có thể thay \(\mathcal{L}_{cal}\) bằng evidential loss để mô hình học trực tiếp uncertainty theo Dirichlet evidence. citeturn62academia0turn62academia1turn63academia3

**Dữ liệu và tiền xử lý.** Nên bắt đầu bằng taxonomy 3 tầng đủ ổn định. Ví dụ: mức 1 gồm brain, lung, kidney, breast, gynecologic, gastrointestinal, endocrine, urogenital, melanocytic/mesenchymal, v.v.; mức 2 là family; mức 3 là project folder. Vì `BRCA_IDC`/`BRCA_OTHERS` là custom split của repo, tôi khuyến nghị làm **hai protocol**: một protocol giữ nguyên split của repo để tận dụng labels sẵn có; một protocol **gộp BRCA** theo study abbreviation chuẩn để tăng tính chuẩn hóa với TCGA. Cũng phải parse sample type từ barcode để quyết định có giữ `11 Solid Tissue Normal` như open-set/auxiliary class hay loại bỏ hoàn toàn khỏi train. Split phải patient-level và stratified theo level-3 label. citeturn1view1turn16view0turn14view0turn15view2

**Phương pháp đề xuất.** Backbone slide encoder có thể là hierarchical MIL/transformer trên features UNI2-h, với hai lựa chọn an toàn là **TransMIL** hoặc một aggregator phân cấp kiểu Set Transformer. Trên cùng representation slide, gắn ba classifier heads và một consistency module. Tôi khuyến nghị thêm **label smoothing** nhẹ cho level-3, nhưng giữ calibration bằng **temperature scaling** trên validation set. Open-set có hai lựa chọn: (i) post-hoc energy thresholding; hoặc (ii) evidential head cùng uncertainty budget. Ở mức augmentation feature-only, nên dùng tile dropout, bag mixup trong cùng family, coordinate jitter, và “taxonomy perturbation curriculum” nơi mô hình học level-1 trước, rồi mới mở ra level-2, level-3. Nếu muốn novelty mạnh hơn, có thể thêm **prototype-organ prompts**: mỗi organ/family có learnable prototype để attention của bag bám vào “mô học hợp lệ” của nhánh phân cấp tương ứng. citeturn24academia0turn56academia0turn62academia0turn62academia1turn63academia3

**Thí nghiệm và chỉ số đánh giá.** Ngoài macro-F1, balanced accuracy và AUROC one-vs-rest cho closed-set, paper này bắt buộc có **calibration metrics** như ECE và Brier score, cùng **risk-coverage curve** dưới cơ chế rejection. Thiết kế OOD/open-set nên có ít nhất ba protocol: giữ lại một family hiếm làm held-out OOD; giữ các `sample type != 01` như nuisance/OOD; và thử cross-family holdout. Mô hình sẽ mạnh hơn rất nhiều nếu bạn chứng minh rằng với cùng coverage, hierarchical+open-set giảm số ca overconfident-wrong so với flat softmax classifier. Benchmark pathology gần đây cũng nhấn mạnh rằng accuracy một mình là chưa đủ và calibration/leakage cần được xem như hạng mục chính thức. citeturn33academia1turn54academia0turn32academia0

**Baseline để so sánh.** Flat classifier với mean pooling, flat ABMIL/CLAM, flat TransMIL, hierarchical classifier không consistency loss, hierarchical classifier không reject option, softmax confidence rejection, energy-based rejection, evidential classifier, và nếu tái hiện được thì **PathTree** như một hierarchical literature baseline. Phần story của paper sẽ rất tốt nếu kết quả cho thấy hierarchical modeling cải thiện cả accuracy lẫn safety metrics. citeturn24academia2turn24academia0turn56academia0turn62academia0turn62academia1

**Rủi ro và giảm thiểu.** Rủi ro đầu tiên là taxonomy chủ quan. Cách giảm là công bố rõ mapping table và chạy dual-protocol như đã nói. Rủi ro thứ hai là class imbalance rất mạnh ở một số project như CHOL, DLBC, UVM, UCS; cách giảm là class-balanced loss, focal loss, hoặc hierarchical reweighting. Rủi ro thứ ba là open-set benchmark nhân tạo quá dễ; vì thế cần protocol OOD gần thực tế hơn, chẳng hạn hold out entire family hoặc giữ slide sample-type ngoại lệ. citeturn50view0turn14view0

**Timeline 8 tháng và checklist viết paper.** Hai tháng đầu dành cho xây taxonomy, dọn nhãn, dedup participant, dựng protocol OOD. Tháng ba và bốn huấn luyện flat và hierarchical baselines. Tháng năm tích hợp energy/evidential head và calibration. Tháng sáu làm dual-protocol BRCA, family-holdout OOD, risk-coverage. Hai tháng cuối dành cho viết paper với checklist: taxonomy table, split patient-level, distribution table, calibration plots, rejection policy, confusion matrix theo hierarchy, error analysis trên class hiếm, và appendix giải thích custom BRCA split. citeturn1view1turn16view0turn63academia3

**Venue mục tiêu.** Đây là hướng phù hợp nhất với **ICPR** nếu bạn nhấn vào hierarchical recognition, open-set/OOD và uncertainty; phù hợp với **ISBI** nếu framing theo safety-aware WSI classification trong biomedical imaging; và cũng rất khớp **ACM-BCB** nếu paper nhấn vào pan-cancer taxonomy trên TCGA và downstream bioinformatics utility. Ở phía journal, **BMC Bioinformatics** là lựa chọn hợp logic nếu trọng tâm là hierarchical learning over biological cohorts; **BMC Medical Informatics and Decision Making** phù hợp nếu bạn đẩy mạnh khía cạnh uncertainty-aware decision support; còn **Journal of Medical Imaging** hợp nếu framing theo imaging methodology. Tương tự phần trên, tôi chỉ giữ shortlist trong dải venue thường được xem là B hoặc Q2/Q3, nhưng quartile/rank phải được khóa lại theo năm nộp. citeturn43view2turn43view0turn45view0turn65view0turn65view1turn60search2

## Leave-one-site-out với TSS domain generalization

Đây là hướng có giá trị học thuật rất cao vì nó bám thẳng vào vấn đề lớn nhất của pathology AI hiện nay: **site/scanner/domain shift**. Các công trình mới cho thấy pathology foundation models vẫn nhạy đáng kể với scanner-induced variability, và ngay cả khi AUC không tụt mạnh thì **calibration** vẫn bị méo theo scanner/site; các công trình adaptation gần đây như **HASD** và **ScanGen** cũng xác nhận domain shift ở level slide là vấn đề thực tế. Với TCGA, barcode chuẩn GDC cung cấp thành phần **TSS** đủ để định nghĩa environment/site mà không cần annotation thủ công. Vì thế, W8Yi + TCGA barcode là nền tảng rất mạnh cho một paper DG nghiêm túc. citeturn32academia0turn32academia2turn32academia3turn15view2

**Mục tiêu nghiên cứu.** Xây dựng một pipeline slide-level classification bền vững trước domain shift theo **TSS/site**, đánh giá bằng protocol **Leave-One-TSS-Out** hoặc grouped leave-site-out, và chứng minh rằng objective học representation bất biến theo site giúp cải thiện worst-site performance/calibration so với ERM thông thường. Đây là hướng có thể viết thành paper rất sạch vì câu chuyện rất rõ: encode morphology, nhưng triệt site shortcut. citeturn28academia3turn28academia0turn32academia0

**Câu hỏi nghiên cứu.** Một, TSS có thực sự đủ mạnh để xem như environment không? Hai, DG theo site/TSS có cải thiện **worst-site accuracy** hay chủ yếu cải thiện calibration? Ba, objective nào hợp hơn trong setting feature-only WSI bags: adversarial DANN, IRM, hay correlation alignment? Bốn, full-coverage bags của W8Yi có làm mô hình nhạy với artifact/site hơn sampled-bag setting hay không? Những câu hỏi này rất phù hợp với lo ngại từ literature rằng foundation models vẫn encode biến thiên scanner/site một cách đáng kể. citeturn32academia0turn28academia3turn28academia0turn64academia2

**Định nghĩa toán học và giả thuyết.** Mỗi slide \(s\) được xem là mẫu từ environment \(e_s \in \mathcal{E}\), trong đó \(e_s\) là TSS parse từ barcode. Ta học representation \(z_s=g_\theta(X_s)\) và classifier \(h_w(z_s)\). Với DANN-style objective:
\[
\min_{\theta,w}\max_{\psi}
\ \mathcal{L}_{cls}(y_s,h_w(z_s))
-\lambda \mathcal{L}_{dom}(e_s,d_\psi(z_s)),
\]
trong đó domain discriminator \(d_\psi\) cố dự đoán site, còn encoder bị ép làm representation ít thông tin site. Với IRM-style objective, ta tìm \(\Phi\) sao cho classifier tối ưu trên \(\Phi(X)\) là invariant qua mọi environment train:
\[
\min_{\Phi,w} \sum_{e\in\mathcal{E}_{train}} R^e(w\circ \Phi)
+\lambda \sum_{e\in\mathcal{E}_{train}} \|\nabla_{w|w=1.0} R^e(w\circ \Phi)\|^2 .
\]
Giả thuyết cốt lõi là: nếu site shortcut là nuisance predictor, thì representation invariant sẽ tăng **worst-environment generalization** trên TSS chưa thấy. Công thức này bám rất sát hai bài gốc DANN và IRM. citeturn28academia3turn28academia0

**Dữ liệu và tiền xử lý.** Bắt buộc phải crawl tất cả filename H5, parse participant và TSS, rồi loại các TSS quá hiếm nếu không đủ để làm train/val/test môi trường. Tôi khuyến nghị bắt đầu trên các cohort lớn như GBM, LGG, LUAD, LUSC, KIRC, UCEC, THCA, BRCA-family vì chúng có nhiều slide hơn. Ở mỗi cohort, chỉ giữ patient-level unique train/test; trong protocol leave-one-site-out, một TSS sẽ bị giữ ra hoàn toàn ở test. Nếu một project có quá ít TSS, có thể gộp environment theo hospital/site groups nếu tra được mapping TSS từ code tables của GDC. citeturn50view0turn14view1turn15view2

**Phương pháp đề xuất.** Bắt đầu với encoder slide-level dùng CLAM hoặc TransMIL trên features UNI2-h, sau đó thêm một nhánh domain objective. Bản paper đẹp nhất nên có ba biến thể: **ERM**, **DANN**, và **IRM/CORAL hybrid**. Trong feature-only setting, CORAL rất tiện vì chỉ cần align mean/covariance của slide embeddings giữa site-source và site-target-train. Tôi khuyến nghị thêm **site-balanced batch sampler** và **class-balanced loss**, vì nếu site và class tương quan quá mạnh thì DANN rất dễ collapse. Augmentation feature-level phù hợp gồm token dropout, coordinate jitter, feature Gaussian noise, projector dropout, và “site-hardening curriculum” nơi ban đầu train ERM rồi mới bật domain invariance loss. Nếu muốn paper khó chịu hơn nhưng mạnh hơn, có thể thêm auxiliary loss tối thiểu hóa **mutual information proxy** giữa embedding và site label. citeturn24academia2turn24academia0turn28academia3turn28academia0turn64academia2

**Thí nghiệm và chỉ số đánh giá.** Metrics phải gồm average-site AUROC, **worst-site AUROC**, macro-F1, balanced accuracy, ECE và Brier score trên unseen site. Ngoài ra nên báo cáo một metric “site separability” bằng cách train một probe đơn giản dự đoán TSS từ embedding; nếu phương pháp DG tốt thì probe này phải yếu đi trong khi task performance không mất nhiều. Robustness tests nên gồm: leave-one-site-out, leave-k-sites-out, artifact-heavy subset, và calibration drift giữa sites. Bạn cũng nên báo cáo embedding visualization theo site trước/sau DG, vì literature gần đây cho thấy nhiều FM vẫn cluster theo scanner/site thay vì theo sinh học. citeturn32academia0turn33academia1

**Baseline để so sánh.** ERM + CLAM, ERM + TransMIL, DANN, IRM, CORAL/Deep CORAL, và nếu muốn tăng sức nặng phần related work thì so với tinh thần **HASD** hay **ScanGen** ở mức idea-level, dù việc tái hiện hoàn toàn các paper đó trên H5-feature setting có thể không trực tiếp 1:1. Đây là paper mà “baseline thua ở worst-site metric nhưng thắng nhẹ average” vẫn là kết quả tốt, vì narrative chính là robustness chứ không phải chỉ best mean AUC. citeturn24academia2turn24academia0turn28academia3turn28academia0turn32academia2turn32academia3

**Rủi ro và giảm thiểu.** Rủi ro lớn nhất là TSS không trùng hoàn toàn với scanner/lab conditions thực; nghĩa là environment proxy nhiễu. Cách giảm là mô tả rõ TSS như “site-level proxy from TCGA barcode”, không nói quá thành scanner ground truth. Rủi ro thứ hai là site quá hiếm gây train mất ổn định; giảm bằng threshold số lượng tối thiểu để chọn cohort/site. Rủi ro thứ ba là site invariance objective vô tình làm mất morphologic signal thật; giảm bằng báo cáo trade-off curve giữa worst-site gain và average-site drop. citeturn15view2turn32academia0

**Timeline 8–9 tháng và checklist viết paper.** Hai tháng đầu bắt buộc dành cho parse TSS, dựng site histogram và build protocol LOSO; đây là hướng phụ thuộc audit dữ liệu nhiều nhất. Tháng ba dựng ERM baselines, tháng bốn và năm triển khai DANN/IRM/CORAL, tháng sáu làm calibration và site-probe, tháng bảy chạy repeated LOSO, tháng tám viết paper, tháng chín chỉ dùng nếu cần confirm experiments. Checklist phải có: pipeline parse barcode, site histogram, LOSO protocol, worst-site metrics, calibration drift, embedding visualization, failure cases, và phân biệt rõ site proxy với scanner truth. citeturn15view2turn14view1turn32academia0

**Venue mục tiêu.** Đây là hướng rất hợp **ISBI** vì nó gắn chặt với robustness trong biomedical imaging; **ICPR** cũng hợp nếu bài nhấn vào domain generalization và invariant representation ở mức pattern recognition; **ACM-BCB** thích hợp nếu narrative nhấn mạnh robustness trên TCGA/GDC cohorts hơn là scanner physics. Ở phía journal, **Journal of Medical Imaging** phù hợp nhất nếu phần robustness/calibration được làm sâu; **BMC Medical Informatics and Decision Making** hợp nếu framing theo reliable decision support; và **BMC Bioinformatics** vẫn chấp nhận được nếu bạn nhấn vào computational pipeline trên dữ liệu TCGA quy mô lớn. Tương tự các phần khác, rank/quartile phải xác minh lại khi chốt venue. citeturn43view0turn43view2turn45view0turn65view1turn65view0turn60search2

## Region-prototype retrieval và morphology atlas

Hướng này có lợi thế là vừa có tính phương pháp, vừa có tính hệ thống, vừa sinh ra artifact rất mạnh cho paper: **atlas hình thái học**. Retrieval trong digital pathology là một chủ đề lâu năm, nhưng các đánh giá gần đây cho thấy các search engine như **Yottixel, SISH, RetCCL** vẫn chưa ổn định và chưa đủ tin cậy để coi là solved problem; nghiên cứu zero-shot retrieval bằng foundation-model embeddings cũng cho thấy top-5 F1 vẫn còn khá thấp trên TCGA. Ở chiều interpretability, các hướng **Additive MIL, Concept MIL, ProtoMIL** cho thấy prototype/concept-based reasoning đang là xu hướng mạnh. W8Yi đặc biệt hợp để nối hai mạch này: dùng full-coverage bags và tọa độ để sinh **region prototypes**, rồi dựng atlas retrieval theo mô học và cohort. citeturn30academia0turn30academia1turn30academia2turn30academia3turn31academia1turn31academia0turn31academia3

**Mục tiêu nghiên cứu.** Xây dựng một hệ retrieval theo slide và theo vùng, trong đó mỗi slide được biểu diễn không chỉ bằng một vector toàn cục mà bằng một **tập prototype mô học** có liên kết trở lại tọa độ không gian. Kết quả retrieval không dừng ở “ảnh giống nhau”, mà phải trả về: similar slides, similar regions, prototype activations, và một **morphology atlas** giúp diễn giải các cluster recurrent trên nhiều cancer types. Nếu làm tốt, đây là paper vừa có benchmark retrieval, vừa có interpretability artifact, vừa có sản phẩm phần mềm demo. citeturn30academia0turn31academia3turn55academia0

**Câu hỏi nghiên cứu.** Một, region-prototype representation có vượt mean-pooled slide embedding trong retrieval hay không? Hai, prototype learned từ full-coverage bags có ổn định hơn trên outlier/artifact regions không? Ba, atlas prototype có liên hệ gì với organ system, cancer family và trajectory hình thái học? Bốn, retrieval theo vùng có giúp phân biệt “mô học thật” và “artifact giống nhau” tốt hơn retrieval toàn slide hay không? Đây là chỗ paper có thể đi xa hơn các search engine truyền thống vốn chủ yếu tối ưu similarity chứ chưa gắn chặt với explainability. citeturn30academia2turn30academia3turn31academia3turn55academia0

**Định nghĩa toán học và giả thuyết.** Với mỗi slide \(s\), từ các tile features \(x_i\) ta học \(K\) prototype \(P=\{p_k\}_{k=1}^K\), \(p_k\in\mathbb{R}^{1536}\). Mỗi token có assignment mềm \(q_{ik} \propto \exp(-\|W x_i - p_k\|^2/\tau)\). Slide embedding là tổng hợp
\[
z_s = \mathrm{Pool}\left(\sum_{i=1}^{N_s} q_{i1}x_i,\dots,\sum_{i=1}^{N_s} q_{iK}x_i\right).
\]
Loss retrieval có thể dùng dạng metric learning:
\[
\mathcal{L}_{ret}
=
\mathcal{L}_{triplet}(z_q,z^+,z^-)
+\lambda_1 \mathcal{L}_{proto}
+\lambda_2 \mathcal{L}_{align},
\]
trong đó \(\mathcal{L}_{proto}\) ép prototype phân rã và dễ diễn giải, còn \(\mathcal{L}_{align}\) buộc slide-level similarity đồng pha với region-level evidence. Giả thuyết của paper là prototype dictionary giúp tái cấu trúc bag thành “từ vựng mô học”, từ đó vừa tăng retrieval quality vừa giúp dựng atlas recurrent phenotypes. Ý tưởng này đồng điệu với ProtoMIL và HPL, nhưng chuyển trọng tâm sang retrieval-atlas. citeturn31academia3turn55academia0

**Dữ liệu và tiền xử lý.** Nên dùng toàn bộ gallery 11.593 slides cho retrieval pan-cancer, nhưng đánh giá chính nên tách thêm trên các family subsets như kidney, lung, brain, breast để tránh metric bị dominate bởi organ-level coarse similarity. Từ H5, bạn đã có tọa độ để map prototype activations về đúng vùng; overlay QC giúp kiểm tra nhanh xem prototype đang bám tissue thật hay vùng kém chất lượng. Không cần nhãn patch-level, nhưng cần label slide-level theo project/family để định nghĩa positive/negative trong metric learning và để chấm retrieval correctness ở các mức khác nhau. citeturn2view0turn50view0

**Phương pháp đề xuất.** Tôi đề xuất ba tầng biểu diễn. Tầng một là local token encoder phụ nhẹ để nắn feature UNI2-h theo retrieval objective. Tầng hai là **prototype assignment module** sinh ra region-level prototypes và bản đồ kích hoạt. Tầng ba là dual-head: một head cho slide embedding toàn cục, một head cho retrieval theo vùng. Training dùng hard negative mining theo family gần nhau, ví dụ LUAD vs LUSC, KIRC vs KIRP vs KICH. Augmentation feature-level nên gồm region masking, prototype dropout, coordinate jitter, bag subsampling, và artifact-aware negatives. Nếu muốn tăng novelty, có thể học thêm **bi-level retrieval**: truy hồi slide rồi rerank bằng vùng-prototype consistency. citeturn30academia2turn31academia3turn31academia1

**Thí nghiệm và chỉ số đánh giá.** Metrics bắt buộc gồm Recall@1/5/10, mAP, nDCG, top-k majority F1 theo project/family/organ, cùng query latency. Vì literature zero-shot retrieval trên TCGA báo cáo top-1/top-3/top-5 F1, bạn nên giữ các metric đó để tạo cầu nối trực tiếp với prior work. Phần atlas nên có thêm metrics như prototype purity theo label, prototype spatial compactness, và stability qua 5 seeds. Quan trọng nhất là làm **human-readable case study**: một query slide, các retrieved slides, các vùng được prototype hóa, và explanation “vì sao giống”. Nếu chỉ có R@k mà không có atlas giải thích, paper sẽ kém hấp dẫn hơn. citeturn30academia1turn30academia2turn31academia3turn55academia0

**Baseline để so sánh.** Mean pooled UNI2-h slide embedding + cosine, top-k token pooled embedding, nearest centroid, Yottixel-style retrieval ở mức reference literature, zero-shot foundation-model retrieval, Additive MIL/Concept MIL/ProtoMIL ở góc interpretability baseline. Về benchmark phê bình, nên trích rằng nhiều search engine pathology hiện tại vẫn thiếu độ tin cậy ổn định; đó chính là lý do paper của bạn cần thêm prototype grounding và atlas. citeturn30academia0turn30academia1turn30academia2turn30academia3turn31academia1turn31academia0turn31academia3

**Rủi ro và giảm thiểu.** Rủi ro đầu tiên là retrieval vô tình học slide-level shortcut như màu nền, artifact hoặc preparation style. Giảm thiểu bằng prototype regularization, artifact-aware hard negatives và kiểm tra trực quan với overlay. Rủi ro thứ hai là atlas đẹp nhưng không định lượng được; giảm bằng prototype purity/stability metrics và retrieval-by-level metrics. Rủi ro thứ ba là query/gallery leakage theo patient; giải pháp duy nhất là patient-level split và loại toàn bộ slide của cùng participant khỏi gallery test khi query. citeturn2view0turn33academia1

**Timeline 7–8 tháng và checklist viết paper.** Tháng một và hai chuẩn bị gallery, index, patient-level retrieval protocol. Tháng ba dựng baseline cosine/mean-pool và zero-shot UNI retrieval. Tháng bốn và năm huấn luyện prototype module và hard-negative mining. Tháng sáu build atlas, dashboard hình, và case studies. Tháng bảy chạy full metrics, tháng tám viết paper. Checklist phải có: retrieval protocol sạch, metrics theo nhiều level label, latency/storage profile, prototype visualization, atlas examples, failure cases, và user-facing evidence rằng retrieval không chỉ khớp coarse organ mà còn khớp morphology hữu ích. citeturn30academia1turn30academia2turn31academia3

**Venue mục tiêu.** Hướng này hợp nhất với **ISBI** nếu bạn nhấn vào interactive biomedical image retrieval và explainable region retrieval; hợp **ICPR** nếu nhấn vào prototype-based metric learning và hierarchical retrieval; và hợp **ACM-BCB** nếu bạn framing atlas như công cụ exploratory cho TCGA cohorts. Ở phía journal, **Journal of Medical Imaging** là lựa chọn rất tự nhiên cho retrieval/visual analytics; **BMC Bioinformatics** hợp nếu atlas được trình bày như công cụ exploratory cho dữ liệu sinh học; còn **BMC Medical Informatics and Decision Making** chỉ nên chọn nếu bạn thực sự đẩy mạnh decision-support angle. Như đã nói, cần chốt lại quartile/rank ở thời điểm nộp. citeturn43view0turn43view2turn45view0turn60search2turn65view0turn65view1

## Giới hạn và các bước xác thực bắt buộc

Có bốn giới hạn dữ liệu cần nói thẳng trong mọi proposal. Thứ nhất, **README còn không nhất quán nội bộ** về phạm vi public release: một mặt coverage và tree đã cho 33 project, mặt khác phần limitations vẫn ghi only HNSC. Thứ hai, coverage hiện là **slide count**, không phải **patient count**. Thứ ba, taxonomy repo có **custom split BRCA**, không hoàn toàn trùng GDC. Thứ tư, repo không công bố sẵn phân bố TSS, sample type, hay tile-count-per-slide. Những điểm này không phá hỏng nghiên cứu, nhưng phải được viết thành một đoạn “data audit” nghiêm túc trong paper đầu tiên của chuỗi. citeturn1view1turn50view0turn50view2turn16view0

Bốn bước xác thực bắt buộc trước main run là: crawl toàn bộ H5 filename để lấy participant/sample/TSS; group participant để tính unique patients; lọc/gắn sample type theo code `01/06/11...`; và đọc shape `N` của từng H5 để dựng phân bố bag size. Nếu sau audit phát hiện tỷ lệ slides normal hoặc metastatic đáng kể ở vài cohort, cần quyết định sớm chúng là nuisance, auxiliary class, hay open-set. Đặc biệt với paper domain generalization, TSS histogram phải có ngay từ tuần đầu. citeturn14view0turn15view2turn2view0

Cuối cùng, với yêu cầu “chỉ conference hạng B và journal Q2/Q3”, điểm tôi chưa thể xác minh hoàn toàn trong phiên này là **nhãn CORE/SJR chính xác theo năm nộp** cho từng venue, vì tôi truy cập được scope và metrics publisher của các venue gợi ý, nhưng không truy cập ổn định vào bảng rank/quartile gốc. Vì vậy, **shortlist venue trong báo cáo này nên được xem là shortlist đã lọc theo mức độ phù hợp chủ đề và mặt bằng venue vừa phải**, sau đó bạn cần khóa lại rank/quartile ngay trước khi nộp. Phần còn lại của báo cáo — đặc tả dataset, barcode logic, pipeline H5, và khoảng trống khoa học của bốn hướng — có độ tin cậy cao hơn và đủ chắc để dùng làm bản thiết kế nghiên cứu. citeturn43view0turn43view2turn45view0turn65view0turn65view1