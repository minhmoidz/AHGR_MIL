# CABV — Kế hoạch tăng sức thuyết phục trong 10 ngày

Ngày nghiên cứu: 2026-09-06. Mốc hoàn tất nội dung khoa học: 2026-09-13. Dự phòng và nộp: 14–16/09.

Đây là kế hoạch nghiên cứu/triển khai, không phải báo cáo kết quả mới. Chưa tải ảnh ngoài, trích features hay chạy thí nghiệm mở rộng trong lượt lập kế hoạch. Các ưu tiên dưới đây bổ sung và thay thứ tự ưu tiên phần chưa làm của `SOICT2026_MASTER_IMPLEMENTATION_PLAN.md`; không thay/xóa lịch sử R01–R23.

## 1. Quyết định nghiên cứu

Mục tiêu không phải làm bài dài hơn hoặc thêm disclaimer. Cần chuyển từ **phát hiện benchmark thiếu support** sang **kiểm chứng độc lập và hướng dẫn khắc phục việc đánh giá**. Không có cách bảo đảm accept; mục tiêu là loại các lý do reject có thể xử lý bằng bằng chứng.

Ba nâng cấp chính:

1. **E6: External masked-evaluation benchmark:** trên dữ liệu pathology ngoài có labels và center thật, giữ một reference evaluation đầy đủ; che có kiểm soát những ô center×label; đánh giá sai lệch của các cách báo cáo và tính hữu ích của CABV.
2. **E7: Finite-sample uncertainty:** bổ sung confidence set dưới sampling model được khai báo, kiểm tra bằng simulation có reference đáng tin. Không cố phục hồi p-value của OOF cũ.
3. **E8: Actionable audit:** so sánh giữ nguyên target và bổ sung thông tin với thay target; đo lợi ích của kế hoạch bổ sung dữ liệu theo ngân sách, không chỉ xuất cảnh báo.

Ưu tiên E6 + E8 hơn thêm nhiều kiến trúc MIL. E7 là một module chặt chẽ, có phạm vi hẹp; nếu không chứng minh được giả thiết cho dữ liệu thật, chỉ kiểm chứng simulation và giữ real-data results ở mức finite-reference/descriptive.

## 2. Nền tảng đã có và rủi ro còn lại

Đã xác nhận ở lượt review liền trước: 89 tests pass; PDF 15 trang tổng, Conclusion và Disclosure trong trang 12. Có TCGA registry audits, predictor-aware bounds, final simulation, mean-feature LR, exploratory OOF inference, external metadata audit và runner.

Điểm yếu mà thêm bằng chứng có thể xử lý:

| Phản biện có thể gặp | Hiện trạng | Cách tăng sức thuyết phục |
|---|---|---|
| Đây chỉ là positivity/bounds quen thuộc | Toán nền tảng không mới | Công cụ có quyết định hữu ích, validated trên hidden outcomes thật |
| Chủ yếu hai registry TCGA và hai biến thể cùng backbone | Prediction evidence hẹp | E6 trên Camelyon; encoder thứ hai có điều kiện |
| Bound rộng thì chắc chắn chứa mọi thứ, có ích gì? | Containment chưa chứng minh utility | E8: budget–uncertainty curve, estimator error, ranking abstention |
| Chỉ có plug-in bounds, uncertainty chưa đáng tin | OOF bootstrap undercovers | E7: confidence set có giả thiết và kiểm tra riêng |
| Đổi cách gọi site tạo support giả | D0/D1 có phân biệt, nhưng cần làm rõ mixture | Worked counterexample + target/resolution contract |
| Artifact không khớp prose | CLI chưa báo split overlap như paper mô tả | P0 contract tests và sửa mô tả/implementation cùng nhau |

## 3. Nghiên cứu nguồn và tính khả thi

### 3.1. Không cạnh tranh với PathoROB bằng thêm site probe

PathoROB đã nghiên cứu robustness của 20 foundation models và công bố dữ liệu/code. Đây là related work và nguồn external task, không phải baseline có thể bị vượt chỉ bằng một bảng accuracy mới. CABV nên kiểm tra **evaluation support và hành động khi support thiếu**, khác với đo robustness của representation. [Bài gốc](https://www.nature.com/articles/s41467-026-73923-2)

Partial identification cho model evaluation đã có trong weak supervision. Không dùng claim “first application of partial identification to model evaluation”. Điểm khác cần chứng minh là thiếu outcome ở domain×label cells, provenance resolution và quy trình audit/repair. [Polo et al., NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f4c6bec746b0aeca8c2cd15096f1ad1f-Abstract-Conference.html)

### 3.2. Nguồn external ưu tiên

**PathoROB-Camelyon** là ứng viên ưu tiên: trang dataset hiện hiển thị khoảng 22.4k ảnh patch, 97 slide IDs, hai biological classes và năm medical centers; có `slide_id`, `patch_id`, `biological_class`, `medical_center`, nhưng không có patient ID riêng trong schema được xem. Đây là kiểm chứng patch-classification, không phải WSI subtype MIL. Phải tải metadata đầy đủ để kiểm tra counts/splits thực tế, không coi viewer là data-integrity audit. [Dataset chính chủ](https://huggingface.co/datasets/bifold-pathomics/PathoROB-camelyon)

Repo chính chủ có hướng dẫn extract features từ ảnh và chọn từng dataset; không thấy bằng chứng đủ để giả định sẵn public embedding cache cho mọi encoder. Nhánh chính vì vậy phải tính cả chi phí extraction. [Code/hướng dẫn](https://github.com/bifold-pathomics/PathoROB)

**WILDS-Camelyon17** là fallback nếu patient identity là điều kiện quan trọng: loader chính thức có patient, slide, center và tumor label; task là patch classification. Bản archive trong source khoảng 10.7 GB. Không trộn hai biến thể Camelyon thành cùng dataset/split. [Loader chính chủ](https://github.com/p-lambda/wilds/blob/main/wilds/datasets/camelyon17_dataset.py)

**Tolkach ESCA qua PathoROB** là dataset thứ hai chỉ khi E6 đầu tiên xong sớm; kiểm tra biological labels, independent grouping và license cụ thể trước khi dùng. Không gọi 94 TCGA quartets là 94 external cohorts. [Dataset](https://huggingface.co/datasets/bifold-pathomics/PathoROB-tolkach_esca)

Local report `reports/audits/CAMELYON16_UNI_READINESS_REPORT.md` có ứng viên precomputed UNI embeddings, nhưng là báo cáo cũ với access chưa thành công; không mặc định hiện đã tải được hoặc biết center mapping. Không dùng giả định feature dimension trong báo cáo đó thay cho đọc tensor thật.

### 3.3. Tài nguyên và thời hạn

Trong lượt nghiên cứu này, `nvidia-smi` không kết nối được driver. Điều đó không chứng minh máy vật lý không có GPU; không được lập ngân sách dựa trên GPU chưa xác nhận. Gate ngày đầu phải đo thực tế CPU/GPU, disk, quyền truy cập dataset/encoder và throughput 256–512 patches. Không hiển thị token trong log; không tự chấp nhận terms thay người dùng.

SoICT hiện công bố abstract 09/09, full paper 16/09/2026, tối đa 12 trang không tính references, single-blind. Chưa xác nhận timezone deadline. Không đợi thí nghiệm cuối mới chuẩn bị abstract; không đưa số chưa có vào abstract. [Quy định chính thức](https://soict.org/submission/paper-submission/)

## 4. P0 — Làm vững nền tảng trước khi mở rộng (0.5–1 ngày)

### 4.1. Đóng các điểm review cuối

- Chọn rõ API cho split audit: giữ module riêng và mô tả đúng, hoặc thêm split/fold input + output thật. Hiện `cabv_cli.load_registry()` bỏ các cột này, `certify()` không sinh overlap findings. Đừng chỉ sửa một câu contribution mà bỏ sót section CABV.
- Thay các `Prop.` dẫn `prop:site-only` bằng `Corollary`; bỏ “not distinguishable from” ở abstract/conclusion, chỉ nói envelope contains exact baseline khi đó là tất cả bằng chứng có.
- Thay “every source site” bằng “every raw TSS code” ở các kết luận tương ứng.
- Model cards: phân biệt checkpoint hashes với prediction CSV hashes; nêu scope tái lập từ frozen inputs ngay trong paper. Không suy ra training-time code giống current code khi recorded hash không khớp.
- Hiện `e51_final_config.json` và docstring simulation vẫn mô tả grid cells độc lập cho MC SE, trong khi report nói seed-first. Kiểm tra runner thực sự tái tạo estimator/SE mới, cập nhật effective-config/erratum có version; không sửa thầm timestamp của config đã freeze.

### 4.2. Siết mô hình toán học

- Viết full-data object có cell kernels cho cả target cells; observed P chỉ ràng buộc kernels trên population support. Không gọi R_Q “functional of P alone” trước khi xét identification.
- Phân biệt O_n (empirical support) với O_P (population support). Dữ liệu không xuất hiện một ô chưa chứng minh xác suất ô đó bằng 0. Đổi phát biểu empirical thành empirical; population corollary có giả thiết riêng.
- Chữ “sharp” cần variation independence/khả năng đồng thời đạt endpoints. Nếu không mô tả lớp compatible kernels đầy đủ thì chỉ dùng “valid outer envelope”.
- Thống nhất f(X,S) cho predictor dùng site explicitly, hoặc định nghĩa input đủ rõ; không ngầm viết f(X)=g(S) cho mọi law mà chưa có S trong input.
- Một diagnostic Q_uniform không phải nghĩa mặc định của mọi reported accuracy. Pooled accuracy là hợp lệ cho đúng pooled target; lỗi là diễn giải nó sang target khác mà thiếu bằng chứng.

### 4.3. Domain coarsening: thêm một phản ví dụ có ích

Đây là suy luận toán học đề xuất trong plan, chưa phải kết quả thực nghiệm:

Hai raw sites a,b; chỉ quan sát (a,0),(b,1), accuracy mỗi ô =0.9. Q_raw uniform trên bốn ô. Raw generic envelope là [0.45,0.95]. Gộp a,b thành một source z; Q_push(z,0)=Q_push(z,1)=0.5, observed coarse conditional accuracies đều 0.9. Coarse plug-in target bằng 0.9.

Không được nói đổi tên đã xác định được raw target: raw target vẫn tùy thuộc hai missing accuracies. Q push-forward chỉ bảo toàn khối lượng; coarse conditional mixture lấy từ P có thể khác mixture do Q_raw yêu cầu.

Nghiệm thu: test dựng hai compatible completions cho raw risk khác nhau, coarse observed result như nhau; paper gọi D0/D1 là sensitivity giữa các estimands, không “tightening cùng estimand nhờ đổi tên”. Muốn equality giữa hai risks cần điều kiện mixture matching hoặc risk homogeneity phù hợp, nêu riêng.

Đầu ra: `revision_v4/P0_CONTRACT_AND_THEORY.md`, counterexample tests, contract matrix paper→API→artifact, không xóa historical notes.

## 5. E6 — External masked-evaluation experiment (ưu tiên cao nhất, 2–3 ngày)

### Câu hỏi

Khi một đánh giá ngoài bị thiếu các center×label cells, CABV có cho biết đúng phần chưa đo được, và giúp người dùng tránh báo cáo một point estimate/ranking không có căn cứ không?

### Gate E6-G0: trong ngày 07/09

1. Pin dataset revision và code commit, lưu metadata snapshot/hash/license.
2. Kiểm tra unique (slide,patch), label/center consistency, số slides độc lập trong từng center×label. Một slide có patches nhiều label là bình thường; không ép thành single-label patient registry.
3. Đọc sample ảnh/feature thật. Xác nhận processor, dimension, feature checkpoint hash nếu tự extract; không gọi download README là access PASS.
4. Tạo một split train/validation/reference theo patient nếu có mapping đã xác minh; nếu không, theo slide và công bố patient leakage NOT_ASSESSED. Không random-split patches cùng slide qua train/test.
5. Chỉ chọn domain/label subset bằng support/khả năng chia nhóm, trước khi xem model accuracy. Công bố toàn bộ exclusions và target retained mass.
6. Reference evaluation phải đủ support cho Q đã freeze. Nếu không đủ thì không dùng từ full-support reference và không tự gộp site để cứu thiết kế.

### Thiết kế chính

- Freeze 1 split chính với independent reference groups; dùng 3 training seeds nếu chi phí hợp lý. Seeds không tạo thêm independent patients/centers.
- Một frozen encoder có provenance kiểm chứng + logistic regression là minimum. Tuning/scaling chỉ train/val; threshold freeze. Encoder thứ hai chỉ sau khi thí nghiệm thứ nhất chạy end-to-end.
- Không dùng HIER/IER lung classifiers dự đoán patch tumor task như thể cùng label space. Train linear head riêng cho external task, giữ trọng tâm evaluation method.
- Lưu predictions của toàn bộ reference thành artifact riêng, read-only. Auditor nhận metadata/declared Q và chỉ correctness được phép lộ; evaluator giữ hidden outcomes.
- Q_primary: uniform center×label trên reference đủ support. Q_secondary: reference center marginal × uniform labels. Q không đổi sau masking.
- Primary finite-reference metric: center×label mean accuracy, với slide-equal weighting trong cell để một slide nhiều patches không chi phối. Khai báo rõ đây không phải patient-level metric. Patch-weighted variant chỉ sensitivity.
- Tách 2 cơ chế: (A) che toàn bộ một số cells — missing support; (B) giữ support nhưng giảm số independent groups và lệch sampling weights — finite-sample uncertainty/protocol mismatch.
- Mask levels theo missing target mass (ví dụ 0,.1,.25,.5 khi grid khả thi), random masks và label-nested masks. Enumerate toàn bộ mask phù hợp nếu grid nhỏ; nếu sampling, freeze seed list và báo dependence qua cùng reference.
- Không dùng hidden correctness để chọn masks đẹp. Extreme/outcome-dependent masking nếu làm phải là stress test riêng, công bố oracle access.

### So sánh bắt buộc

1. Available-case pooled accuracy — đánh giá khác target, không gọi sai nếu người dùng chỉ muốn available-case target.
2. Cell-standardized estimator khi đủ support.
3. Drop-missing-and-renormalize — minh họa đổi target; công bố target mới.
4. CABV generic envelope; site-only exact value từ frozen lookup.
5. Imputation theo label/site nếu có: baseline có assumptions, không coi identified estimator.

### Metrics và tránh thí nghiệm hiển nhiên

- Reference target value, point-estimate error, missing mass, envelope width, distance-to-envelope, retained target mass.
- Whole-cell masking mà giữ toàn bộ outcomes của observed cells: containment là hệ quả deterministic, chỉ là correctness check. Không dùng containment 100% làm headline efficacy hoặc “95% coverage”.
- Lợi ích chính phải đến từ E8 và mixed masking/sampling: budget để đạt precision mục tiêu, sai lệch khi renormalize, mức abstention và unsupported ranking.
- Với hai model: báo direct difference interval trên cùng evaluation target. Baseline site-only có exact value nên có thể dịch envelope của image model. Với hai image models không suy equivalence từ hai marginal intervals; joint sharpness cần assumptions riêng.
- Không bắt buộc thấy ranking reversal hoặc CABV thắng mọi setting. Nếu không đảo ranking, báo không đảo. Không thay task/seed vì kết quả không đẹp.

Đầu ra: `external_data_manifest.csv`, `external_split_manifest.csv`, `external_protocol_frozen.json`, `external_model_cards.md`, `external_predictions.parquet`, `mask_manifest.csv`, `external_masking_results.csv`, report có counts/units/assumptions, figure data. Artifact mới ở `results/revision_v4/`, không ghi đè canonical inputs.

Fallback: nếu GPU chưa dùng được, đo CPU extraction cho subset đã chọn bằng metadata; có thể dùng color/texture features + LR làm **method validation**, nhưng không gọi foundation-feature evidence. Không thay synthetic outcomes vào ảnh thật rồi gọi real-model experiment. Nếu hết 48h không có external reference hợp lệ: công bố failure và chuyển effort sang E7/E8 simulation + target sensitivity thật; không coi external validation đã xong.

## 6. E7 — Confidence set có phạm vi đúng (1–1.5 ngày)

### Phương án tối thiểu có thể chứng minh

Với fixed predictor độc lập với evaluation sample, Q cố định, within-cell independent Bernoulli outcomes và sampling không phụ thuộc correctness trong cell: tạo simultaneous cell intervals [l_c,u_c], chẳng hạn Clopper–Pearson + Bonferroni. Missing cells giữ predictor-aware [a_c,b_c]. Propagate weights:

`C_Q = [sum_observed Q(c) l_c + sum_missing Q(c) a_c,
        sum_observed Q(c) u_c + sum_missing Q(c) b_c]`.

Nếu familywise cell coverage ít nhất 1-alpha và missing-cell ranges hợp lệ thì C_Q chứa population region với xác suất ít nhất 1-alpha. Đây là ứng dụng bảo thủ của phương pháp chuẩn, không tuyên bố inference theorem mới. [NIST: exact binomial intervals](https://itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbino.htm)

Với per-slide averaged correctness trong [0,1], không dùng binomial interval cho fractional averages. Chọn bound cho independent bounded cluster means, hoặc giữ finite-reference deterministic analysis. Không coi patches cùng slide độc lập; không coi OOF predictors training chồng lấp thành fixed model independent evaluation.

### Kiểm chứng

- Unit tests: n=0, success=0/n, tiny cell, arbitrary Q, known site-only, MC/analytic checks cho toy cases.
- Simulation có cell risks biết chính xác hoặc target reference MC error được định lượng. “Oracle” sinh 2,000 samples/site là MC reference, không phải exact population truth; dùng analytic expectation nếu có hoặc tăng reference và báo MC uncertainty.
- Grid: full/partial support, small/large occupancy, heterogeneous accuracies; stress clustered dependence riêng để cho thấy phạm vi guarantee.
- Mỗi primary calibration setting dùng tối thiểu khoảng 2,000 independent datasets nếu runtime cho phép; báo MC SE và interval cho estimated coverage, không gộp settings để che một setting thất bại.
- Proof là cơ sở guarantee; simulation là kiểm tra implementation, không chứng minh universal validity. Không sửa method sau khi thấy coverage rồi chỉ báo lượt thắng.
- Tách artifact `plug_in_envelope`, `population_confidence_set`, `finite_reference_envelope`, `exploratory_bootstrap_interval`. Không dùng chung key `ci` cho cả bốn.

OOF gap hiện tại giữ exploratory. Không tiêu 3 ngày thử bootstrap/permutation cho đến khi p<.05 hoặc coverage nhìn đẹp.

## 7. E8 — Audit dẫn đến hành động: target và acquisition (1–1.5 ngày)

### 7.1. Hai hành động không được đánh tráo

**Giữ Q và bổ sung dữ liệu:** trực tiếp phục vụ cùng câu hỏi nhưng tốn ngân sách. **Thu hẹp/đổi Q:** có thể đo được ngay nhưng trả lời câu hỏi khác. CABV phải xuất cả unsupported mass và target-retention/target-distance.

Trên TCGA dùng Q_obs, Q_uniform, patient-marginal×label-uniform, Q_alpha; giữ D0/D1 riêng. Restricted target phải đủ mọi required label; raw-TSS nested case có thể EMPTY_TARGET. Không chọn alpha vì interval loại 0.5.

### 7.2. Budgeted audit trên E6

- Auditor biết target, cell counts, independent group IDs và costs giả định; không đọc correctness của hidden groups.
- So sánh uniform random allocation, proportional-to-existing-size, và target-weighted missing/low-information allocation.
- Dùng nonuniform Q/cost/count scenarios freeze trước để tránh mọi missing cell có cùng lợi ích, khiến heuristic và random tất yếu hòa nhau. Báo cả uniform-control case.
- Tách **reveal toàn bộ missing cell** (unit cost là một cell, che giấu chi phí thực nếu cell lớn) khỏi **thêm slides/patients** (unit cost là group, có estimation uncertainty).
- Width giảm Q(c)(b_c-a_c) khi biết chính xác cell risk chỉ là upper-level value-of-information tính được; không gọi một bệnh nhân mới là biết chính xác risk của ô.
- Bài toán equal-cost exact-cell reveal: sort theo target-weighted width; không gọi thuật toán mới. Variable costs: greedy ratio là heuristic, không optimal chung; dùng exact knapsack/LP nhỏ hoặc báo rõ giới hạn.
- Patient/slide reveal: ưu tiên theo dự kiến giảm confidence-set width; nếu chưa có sequential-valid inference, freeze allocation batch từ metadata, đánh giá ở ngân sách định trước. Không dừng theo observed outcomes rồi áp fixed-sample CI.
- Nếu outcomes ở observed cells còn bị subsample, giữ uncertainty trên cả phần chưa lộ trong observed cells; không đặt cell sample mean bằng full-reference mean.
- Trong finite-reference experiment có thể bound mọi hidden correctness bằng [0,1] với reference weights cố định; phép này deterministic và không cần giả định independent patches. Đây là bound cho tập hữu hạn đó, không population guarantee.

Primary endpoints: width-versus-budget, area under width–budget curve, budget để đạt ngưỡng width predeclared, estimation error so với full reference. Ngưỡng precision chỉ là methodological target, không clinical threshold. Báo mean và paired variability theo masks; masks không phải external populations.

Đầu ra: `target_frontier.csv`, `acquisition_protocol.json`, `acquisition_results.csv`, one combined figure. Dùng cùng E6 predictions, không retrain model sau mỗi reveal — đang sửa evaluation, không làm active learning.

## 8. P2 — Chỉ làm nếu core đã qua gate

Theo thứ tự:

1. Encoder thứ hai có checkpoint/preprocessing nguồn rõ, cùng external splits và head protocol; chọn trước theo access/architecture, không chọn vì tạo gap lớn.
2. Tolkach ESCA external task thứ hai nếu đủ nhóm/labels, license và runtime.
3. Một ABMIL chuẩn từ cached TCGA features nếu thật sự cần mở rộng kiến trúc. Không dùng `train_named_mil.py` chưa audit; không thay canonical checkpoints. Benchmark runtime một fold trước; lưu full config/source/weights/predictions.
4. Sensitivity assumptions trên missing-cell risk chỉ nếu có lý do khoa học và dữ liệu để đánh giá violation. Không thêm assumption chỉ để bound hẹp.

Không ưu tiên: foundation model pretraining, stain-normalization/mitigation mới, full CPTAC WSI ingestion chưa sẵn, 10-model leaderboard, nhiều seed của cùng hai heads, tiếp tục đếm thêm metadata columns mà không thêm verified provenance.

## 9. Định vị và cấu trúc paper mới

Thông điệp đề xuất, chỉ dùng khi experiments có bằng chứng: **CABV diagnoses unsupported evaluation targets, quantifies what remains unknown, and evaluates ways to repair the audit.**

Ba contribution: (1) target/predictor/resolution-aware contract; (2) finite-sample extension dưới assumptions rõ; (3) independent masked-evaluation và budgeted repair, cùng TCGA case study. Không gọi arithmetic bounds/greedy rule là thuật toán mới.

Giữ body trong 12 trang bằng thay thế, không cộng dồn:

| Phần | Ngân sách trang dự kiến |
|---|---:|
| Abstract + Introduction + Related Work | 2.0 |
| Formal setup, proposition, uncertainty, resolution example | 2.5 |
| CABV contract và audit/repair protocol | 1.0 |
| Simulation + external evaluation + repair | 3.0 |
| TCGA evidence, limitations, conclusion, disclosure | 3.0 |
| Dự phòng float/author block | 0.5 |

Đưa site probe replication, Brier/NLL/confidence gap detail và phần lớn 95-task readiness audit sang repository report; giữ một đoạn tóm tắt nếu cần. Không dồn assumptions/proof thiết yếu ra artifact không chắc reviewer được đọc. Main paper phải tự đủ lập luận.

Kiểm tra lại template chuẩn: paper.tex hiện có custom float/display spacing và list spacing. Không mặc định việc trước đây “không dùng spacing tricks” đã được xác nhận. Đối chiếu template chính thức, bỏ override không phù hợp và cắt prose thật nếu cần. Tên tác giả thật có thể đổi page layout.

## 10. Lịch và gates

| Ngày | Ưu tiên | Gate/đầu ra |
|---|---|---|
| 06/09 | P0, snapshot, feasibility, external metadata | Contract/theory issues có test; resource/access log |
| 07/09 | E6 data/split/extraction smoke; freeze protocol | G1: real images/features + valid independent reference split |
| 08/09 | E6 first encoder, predictions, masks; E7 proof/test | G2: một run đầy đủ, không phải import/smoke rỗng |
| 09/09 | E6 core results; chuẩn bị/nộp abstract bởi người dùng | Abstract chỉ chứa facts đã có; không chờ tất cả optional runs |
| 10/09 | E7 calibration; E8 implementation | Confidence-set scope rõ; acquisition không đọc hidden outcomes |
| 11/09 | E8 final; optional encoder thứ hai nếu G2 pass | G3: utility result đầy đủ, kể cả null/negative |
| 12/09 | Seed/mask robustness, review counterexamples | Không mở dataset/method mới sau ngày này |
| 13/09 | Science freeze + rewrite | G4: claim→table→artifact khớp; bỏ nhánh chưa đạt |
| 14/09 | Clean reproduction, PDF/layout, bibliographic check | Chạy actual stages cần cho main tables, không chỉ smoke |
| 15/09 | Final read, authors/funding/conflicts, submission bundle | Bản sẵn nộp; backup có thể phục hồi |
| 16/09 | Dự phòng deadline, người dùng submit | Không dùng ngày cuối để bắt đầu training |

Các ngân sách là ước lượng công việc, không phải runtime đã đo. Nếu chỉ CPU, core tối thiểu là P0 + E7 + E8 local/simulation; E6 chỉ nhận khi throughput đo thực tế cho phép. Không ép coi fallback yếu tương đương external foundation-feature validation.

## 11. Nghiệm thu và bàn giao cho agent triển khai

Chỉ bắt đầu triển khai sau khi người dùng giao thực hiện plan. Đọc main plan cũ, CURRENT_STATUS, MODEL_CARDS, paper và relevant code. Không dựa vào summary “đã đóng hết”.

- Ghi mới trong `revision_v4/` và `results/revision_v4/`; snapshot recoverable trước sửa manuscript. Không sửa canonical datasets/features/checkpoints hoặc lịch sử tracker.
- Test phải kiểm tra numerical outputs của actual CLI/runner; tránh thêm engine test mà build_tables vẫn dùng script cũ.
- Mỗi experiment có protocol freeze, effective config, input hashes, command/runtime/exit, output hashes, eligibility/exclusion report. Freeze sau pilot phải khai pilot đã ảnh hưởng quyết định nào.
- Không chạy full old pipeline rồi ghi đè các artifacts mới. Kiểm tra end-to-end reproducibility đúng final code/config; MC SE patch riêng phải được runner gọi thật.
- Summary report theo bốn lớp: theory/engine, integration, artifact, manuscript. Đánh dấu implemented, executed, independently checked riêng.
- Tất cả primary settings đều báo; không đặt acceptance gate bằng accuracy cao, significant p, hay ranking reversal.
- Author info, conflict statement, gated access, chi phí GPU, public repo upload và conference submission cần người dùng xác nhận/ủy quyền tương ứng. Không publish hay submit tự động.

Definition of done cho đợt nâng cấp mạnh: P0 đúng; ít nhất một external prediction-based experiment hợp lệ nếu nguồn lực cho phép; repair utility được đo thay vì chỉ nêu công thức; confidence-set module có proof/assumptions/tests nếu giữ claim đó; 12-page compliant body; full main-evidence reproduction. Nếu thiếu một phần, hạ scope đóng góp minh bạch — không thêm disclaimer để giữ claim lớn hơn bằng chứng.
