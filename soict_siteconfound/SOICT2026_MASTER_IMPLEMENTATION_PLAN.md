# SOICT 2026 — Kế hoạch sửa, mở rộng và nghiệm thu CABV

Ngày lập: 2026-09-05, Asia/Ho_Chi_Minh. Tài liệu giao việc cho agent triển khai và làm căn cứ phản biện lại sau triển khai.

## 1. Mục tiêu và phạm vi

Mục tiêu: hoàn thiện một bài **benchmark auditing / evaluation methodology** đủ chặt chẽ để nộp SoICT 2026. Tăng sức thuyết phục bằng tính đúng, tính hữu ích và kiểm chứng ngoài hai registry hiện có; không đặt mục tiêu phải đạt p-value hay accuracy nào để được giữ kết quả.

Hướng đóng góp đề xuất: **kiểm định khả năng đánh giá mô hình theo target được công bố, có xét độ phân giải provenance, cấu trúc predictor và uncertainty**. CABV phải cho người dùng biết đại lượng nào đo được, đại lượng nào chỉ có bound, đại lượng nào chưa đánh giá được, và giả thiết nào đứng sau kết luận.

Đây là kế hoạch, không phải báo cáo đã hoàn tất các thí nghiệm mới. Không có bảo đảm hay tỷ lệ accept đáng tin cậy. Mọi kết quả mới phải được chạy và kiểm chứng trước khi đưa vào paper.

- Workspace: `/mnt/data/minhtt/Gmmamba_ours`; đường dẫn `/home/minhtt/Gmmamba_ours` là symlink tới cùng dự án.
- Phạm vi ghi chính: `soict_siteconfound/`. Giữ nguyên dữ liệu gốc, splits, checkpoints, predictions canonical, paper ATC và các nhánh CGGR/legacy.
- Bản gốc cần giữ: `manuscript/paper.pdf`, `paper.tex`, `theory.md`, các JSON/CSV được bài hiện tại sử dụng.
- Repository đang có thay đổi của người dùng và thư mục `soict_siteconfound/` chưa được Git theo dõi tại thời điểm kiểm tra. Không reset, clean, checkout đè hoặc stage toàn repo.
- Ghi kết quả sửa vào `results/revision_v3/`; chỉ cập nhật pipeline/manuscript chính sau khi đối chiếu và lưu provenance. Không gọi lại pipeline cũ để ghi đè tất cả artifact trước khi sửa lỗi.
- Agent có thể triển khai, chạy kiểm thử, phân tích và viết lại bản thảo theo kế hoạch. Không tự nộp EasyChair, gửi email, publish repository hoặc khai thay thông tin tác giả.
- Không huấn luyện foundation model mới. Không mở một nhánh mitigation mới chỉ để tìm positive result.

## 2. Kết luận nghiên cứu bổ sung và hướng ưu tiên

### 2.1. Phát hiện mới bắt buộc xử lý: TSS code không đồng nhất với institution

Bảng GDC ghi `AK` và `AL` cùng Source Site là Fox Chase nhưng Study Name khác nhau. Registry Kidney hiện có 26 slide ở AK cho KIRC và 12 slide ở AL cho KIRP. GDC cũng ghi AS/AT cùng tên cơ sở; registry có cả hai. Vì vậy, single-label tại độ phân giải TSS không chứng minh single-label tại độ phân giải source-name/institution. Đây là bằng chứng cụ thể cần audit, vượt quá một câu limitations chung chung. [Nguồn GDC](https://gdc.cancer.gov/resources-tcga-users/tcga-code-tables/tissue-source-site-codes)

Không được suy ra tên Source Site là scanner hoặc phòng lab thật. Cũng không được mặc nhiên coi gộp cùng tên là sửa đúng domain. Cần báo cáo các định nghĩa domain song song, có nguồn và độ tin cậy.

### 2.2. Novelty phải tránh trùng các công trình mạnh

PathoROB đã đánh giá robustness của 20 pathology foundation models trên thiết kế đa trung tâm và có các hướng robustification. CABV nên bổ sung kiểm định support và estimand trước/đi cùng đánh giá robustness, không cạnh tranh bằng việc lặp lại site decoding. [PathoROB paper](https://www.nature.com/articles/s41467-026-73923-2)

Partial identification trong model evaluation cũng đã có trước: Polo và cộng sự dùng nó cho đánh giá weak supervision thiếu ground-truth labels. Không được viết “first use of partial identification for model evaluation”. Khoảng trống của CABV là provenance × label support, kiểm định protocol và artifact có thể tái lập; toán bounds cơ bản là công cụ được áp dụng. [Polo et al., NeurIPS 2024](https://arxiv.org/abs/2312.04601)

Phải tách identification region khỏi confidence interval của parameter/region. Đây là hai vấn đề khác nhau trong inference cho partial identification. [Imbens–Manski, 2004](https://doi.org/10.1111/j.1468-0262.2004.00555.x)

### 2.3. Ưu tiên mở rộng

| Hạng mục | Giá trị đối với phản biện | Chi phí dự kiến | Ưu tiên |
|---|---|---|---|
| TSS → source-name sensitivity, có provenance thật | Kiểm tra nền tảng của headline và độ đúng của domain proxy | CPU, metadata | P0 bắt buộc |
| Sửa theorem, predictor-aware bounds, OOF và inference | Loại lỗi có thể dẫn đến reject | CPU + lập luận | P0 bắt buộc |
| CABV API/CLI khớp paper, target tùy chọn, kiểm tra dữ liệu | Làm đóng góp công cụ thực sự dùng được | CPU | P0 bắt buộc |
| Known-truth simulation so sánh pooled với estimator đúng target | Chứng minh CABV dẫn đến hành động đánh giá hữu ích | CPU | P1 lõi |
| Audit thêm registry thực sự, không chỉ đếm tên cột | Tăng độ rộng và tính khái quát của audit | CPU/network metadata | P1 lõi |
| Mean-feature logistic regression có target/site sensitivity | Baseline tái lập được ngay với cache hiện có | CPU | P1 lõi |
| Che các ô đánh giá trên dữ liệu ngoài có full support | Kiểm chứng bounds bằng outcomes thật bị che | CPU nếu có features; nếu không có chi phí extraction | P1 có điều kiện |
| ABMIL chuẩn, thêm CLAM nếu đủ ngân sách | Giảm phụ thuộc hai mô hình in-house | GPU có điều kiện | P2 |
| Sensitivity assumptions / ưu tiên bổ sung dữ liệu | Tăng khả năng ra quyết định của certificate | CPU; cần chứng minh rõ | P2 |
| CPTAC/NLST full external model validation, nhiều encoders | Có ích nhưng dễ làm trễ deadline | Chưa xác nhận dữ liệu/tài nguyên | P3, không chặn bài |

Các ước lượng dưới đây là ngân sách lập kế hoạch, không phải thời gian chạy đã đo. `nvidia-smi` không kết nối được driver trong môi trường review; không kết luận host không có GPU, nhưng không giả định có GPU hoạt động. Cache `lung_mean_features.npz` đã xác nhận có 1,043 × 1,536 features, cùng slide/patient/cohort/TSS IDs.

## 3. Bảng lỗi hợp nhất cần đóng

Mỗi ID phải có trạng thái OPEN / IN_PROGRESS / FIXED / REFRAMED / DEFERRED, bằng chứng, file và kiểm thử. DEFERRED không đồng nghĩa đã sửa; không được giữ claim phụ thuộc lỗi chưa sửa.

| ID | Mức | Vấn đề và bằng chứng | Điều kiện đóng |
|---|---|---|---|
| R01 | Critical | Proposition 1 phát biểu iff cho mọi fixed predictor; necessity giả định loss đạt 0/1 tùy ý | Theorem có đúng điều kiện; có phản ví dụ constant/site-only |
| R02 | Critical | `partial_identification.py` gán TSS-only interval rộng, bỏ cấu trúc known predictor; headline overlap >94% | Site-only dưới class-balanced target = 1/K; xóa headline sai toàn bộ paper/artifact |
| R03 | Critical | Ô trống empirical registry bị gọi như population structural zero | Định nghĩa riêng sample support, population support và giả thiết full-data law |
| R04 | Critical | TSS codes bị suy rộng thành institution/domain independence | Có source mapping audit; viết lại kết luận theo từng domain definition |
| R05 | Major | Theory fixed f nhưng bounds gộp 5 OOF predictors, bỏ fold | Định nghĩa cross-fitted target/weights hoặc hạ mức claim; không dùng train predictions để lấp ô |
| R06 | Major | Table 4 effect/CI patient-weighted, p site-weighted | Tách estimands hoặc thống nhất statistic; ghi đúng giả thiết inference |
| R07 | Major | 57/68 TSS lặp ở nhiều fold; permutation theo fold×label×site không bảo toàn toàn bộ cụm TSS | Có kiểm chứng inference mới; giữ phụ thuộc domain qua folds; không tự gọi conservative |
| R08 | Major | CLI không nhận Q/split; certify không trả model bounds; mô tả metadata-only nhưng có endpoints phụ thuộc outcomes | Contract và implementation khớp từng trường; integration tests |
| R09 | Major | Local pair contrast bị đồng nhất với all-label support ở multi-class | Tách pair-specific / any-pair / all-label, test site có 2/3 lớp |
| R10 | Major | `target_q_sensitivity.py` hard-code nested design, restricted >=2 labels là đủ cho target K lớp | Tính theo Q và support thực; restricted phải đủ nhãn được yêu cầu |
| R11 | Major | Patho-Bench 0/95 chỉ dựa allowlist tên cột, 5 dòng đầu; chưa kiểm tra recoverable provenance | Tách explicit / derivable / joinable / unresolved, kiểm tra bản ghi và nguồn |
| R12 | Major | MIL-A/B mô tả quá ít; HIER/IER provenance và validation selection chưa đầy đủ | Model cards + split/feature/checkpoint/prediction manifest |
| R13 | Major | `train_named_mil.py` hard-code 68/2/0.5, Holm_p=p, lặp code inference và lưu predictions thiếu metadata cần audit | Chỉ chạy sau khi sửa; dùng shared evaluator; cấu hình và checkpoints được lưu |
| R14 | Major | PathoROB adapter dùng slide_id làm patient_id; effective patient support có thể bị gọi sai | Unit thật được ghi rõ; không có patient IDs thì patient leakage/support = NOT_ASSESSED |
| R15 | Major | CI và identified interval lẫn nhau; “true intervals wider” quá mạnh | Tách plug-in bounds / population region / confidence set; finite-sample assumptions rõ |
| R16 | Major | Site-size median 25/24 chưa loại được confounding | Xem là descriptive; sensitivity theo size/support, không claim đã kiểm soát chỉ nhờ median |
| R17 | Moderate | Brier/NLL được nói tách calibration khỏi discrimination | Sửa thành proper probabilistic scores; NLL clipping/units ghi rõ |
| R18 | Moderate | Within-site AUROC bị mô tả như difference of cell risks | Viết AUROC là pairwise ranking functional; positivity liên quan nhưng không cùng công thức |
| R19 | Moderate | Narrowing target sang large multi-label sites không tồn tại ở raw-TSS local tasks | Báo EMPTY_TARGET, không cho interval bằng 0; target thay đổi phải công bố |
| R20 | Moderate | Simulation pooled CI không cover target khác bị hiểu là estimator sai; chưa có estimator đúng target đối chứng | Thêm cell-standardized estimator và coverage của đúng estimand |
| R21 | Submission | Tác giả giả, số trang còn hiện, Disclosure ở trang 13 | Tên thật; không số trang; toàn bộ nội dung ngoài references trong 12 trang |
| R22 | Reproducibility | Fetch script clone main, chưa khóa commit; pipeline không chạy đầy đủ external/target steps, không có env riêng đã xác nhận | Pinned manifests, stage runner, clean smoke reproduction |
| R23 | Integrity | Không thể coi kế hoạch lập sau khi xem kết quả là preregistration | Ghi retrospective/exploratory, prospective freeze chỉ cho thí nghiệm chưa chạy |

Các số đã kiểm tra ở lượt review: HIER accuracy 0.90591966; IER 0.89746300; mỗi file 946 bệnh nhân duy nhất. Gap accuracy patient/site-weighted lần lượt HIER 0.13250785/0.11015412 và IER 0.13361320/0.10121079. Bộ test cũ 21/21 pass, nhưng chưa kiểm tra các lỗi khoa học trên.

## 4. W0 — Đóng băng đầu vào và lập hồ sơ tái lập

Ngân sách: 2–4 giờ. Làm đầu tiên.

1. Đọc hướng dẫn repository hiện hành; xem Git status và diff. Ghi fingerprint bản thảo/artifacts đang review trước khi sửa.
2. Tạo `revision_v3/` cho tài liệu và `results/revision_v3/` cho đầu ra. Lưu bản sao không ghi đè của paper/tex và metadata số liệu cũ, kèm SHA-256, thời gian, git commit + dirty diff/hash. Không copy toàn bộ dataset/checkpoints nếu không cần.
3. Lập `revision_v3/input_manifest.csv`: path, loại artifact, hash, task, số slides/patients, feature encoder/version/dimension, fold/seed, provenance, đơn vị, độ tin cậy.
4. So khớp splits ở `Meta_Ours/w8yi_suite/common/splits` với `splits/canonical/TCGA-Lung` theo patient, slide, label và partition cho từng fold. Baseline metadata và MIL phải dùng cùng tập đánh giá; không giả định hai nguồn split bằng nhau.
5. Kiểm tra train–val, train–test, val–test; patient label/site consistency; test patient xuất hiện đúng một lần trong OOF. Kiểm tra feature thiếu và labels join sai trước khi thống kê.
6. Kiểm tra thực tế CPU/RAM/GPU, paths, bộ thư viện; ghi runtime của một smoke run. Không đợi GPU để làm các phần CPU.
7. Tạo môi trường tối thiểu với versions thực tế cần dùng; không nâng dependency toàn repository. Checkpoints/feature files là read-only.

Đầu ra: `revision_v3/BASELINE_SNAPSHOT.md`, `input_manifest.csv`, `environment.txt`, `data_integrity.json`, `issue_tracker.csv`.

Nghiệm thu: mọi con số cũ có đường dẫn đầu vào; phân biệt nguồn đã audit với nguồn chưa xác nhận. Nếu labels/splits/predictions không khớp, chặn phân tích model liên quan và tiếp tục công việc độc lập.

## 5. W1 — Audit provenance thật và độ phân giải site

Ngân sách: 0.5–1 ngày; P0 và là gate cho narrative.

### Dữ liệu và thực hiện

1. Tải bảng TSS chính thức GDC, lưu snapshot + URL + SHA-256 + ngày truy cập. Đọc TSS dạng string, bảo toàn `05`, không ép numeric.
2. Tạo mapping raw TSS → exact Source Site name → Study Name. Lập báo cáo một source có nhiều TSS/studies; mapping thiếu/mâu thuẫn không bị tự bỏ.
3. Xây ba cấp: D0 raw TSS; D1 exact source-name; D2 aliases có bằng chứng tài liệu. D2 là sensitivity, không fuzzy-merge theo độ giống tên hoặc xem kết quả rồi quyết định.
4. Giữ vendor/consortium/multi-institution entities có tag riêng. Không gán source-name bằng physical hospital/scanner khi nguồn không chứng minh.
5. Với từng task × domain-definition: số domain, cell counts theo patients và slides riêng, pairwise support, all-label support, coverage tại occupancy 1/2/5/10, missingness, omega theo cùng quy tắc target, metadata-only baseline, train–test familiarity.
6. Phân tích hai target khi gộp domain: (a) push-forward của Q cũ qua mapping, (b) uniform mới trên các domain đã gộp. Không quy mọi thay đổi omega cho resolution nếu đồng thời đổi weighting.
7. Gộp domain có thể tạo full support bằng cách trộn sub-sites; điều đó không chứng minh tính đồng nhất trong domain. Ghi nhận đây là target/domain sensitivity, không khôi phục support ở raw-TSS bằng phép toán đổi tên.
8. Chạy lại seen/unseen case study theo D1 nếu mapping đủ tin cậy. D2 giữ exploratory. Báo mọi outcome đã quy định, kể cả gap giảm/mất.

Đầu ra: `source_mapping.csv`, `source_mapping_review.md`, `domain_resolution_audit.csv`, `domain_resolution_gaps.csv`, một figure nhiều panel D0/D1 + target weights rõ.

Nghiệm thu: các ví dụ AK/AL được map đúng; có unmatched report; không tự suy ra source site từ Y. Narrative chốt sau khi xem kết quả W1:

- Nếu missing support vẫn lớn ở D1: báo failure bền vững qua proxy có giới hạn.
- Nếu giảm mạnh: đưa **sự phụ thuộc vào định nghĩa provenance** thành kết quả; bỏ “every institution has one label”.
- Nếu mapping không đủ: giới hạn kết luận ở registry-code support, không gọi kết luận về hospital generalization.

## 6. W2 — Sửa lý thuyết, target và bounds

Ngân sách: 1 ngày cho core; thêm 0.5 ngày nếu làm inference phức tạp. Không chạy thí nghiệm mở rộng dựa trên theorem cũ.

### 6.1. Định nghĩa đúng bài toán

Tách `O_n = {(s,y): n_sy > 0}` của mẫu hữu hạn khỏi `O_P = {(s,y): P(s,y)>0}` của quần thể. CABV trực tiếp audit O_n. Dưới một mô hình hoàn chỉnh, conditional kernel K_sy của X được định nghĩa cho cả target cells; P chỉ ràng buộc K_sy trên O_P. Đừng dùng conditional expectation của P ở null cell như đại lượng đã được P định nghĩa duy nhất.

Gọi omega_n là **empirically unobserved target mass**. Nếu muốn diễn giải nó thành non-identification width ở quần thể phải nêu thêm assumptions. Không dùng 1-patient cell làm chứng cứ precision hay transportability.

### 6.2. Predictor-aware bounds

Đối với accuracy, trên ô thiếu c cho phép accuracy trong [a_c,b_c] theo cấu trúc predictor và lớp phân phối cho phép. Khi cell kernels biến thiên độc lập và endpoints khả đạt:

`A_lower = sum_observed Q(c)*a_hat(c) + sum_missing Q(c)*a_c`

`A_upper = sum_observed Q(c)*a_hat(c) + sum_missing Q(c)*b_c`.

Phân biệt plug-in endpoints dùng sample estimates với population bounds. Generic [0,1] là worst-case envelope; không gắn chữ sharp nếu chưa chứng minh attainability và các ràng buộc liên ô.

- Positivity đủ cho identification trong mô hình đã nêu.
- Chiều cần chỉ đúng khi có missing cell mang Q>0 mà loss/risk còn thay đổi giữa hai compatible laws.
- Constant classifier là phản ví dụ bắt buộc.
- Site-only g(s), uniform labels tại mọi site: accuracy chính xác 1/K, bất kể Q(s). Không cần ô ảnh thiếu. Với target không cân bằng, accuracy là tổng Q(s,y)*1[g(s)=y].
- Không generalize công thức 1/K cho mọi probabilistic scoring rule hoặc abstaining predictor.
- Với hai image models, so sánh cần bounds trực tiếp cho difference trên cùng cells. Hai marginal intervals chồng nhau không chứng minh equivalence; “không xác lập ranking dưới giả thiết đã nêu” là một kết luận khác.

### 6.3. OOF là quy trình nhiều predictors

Chọn và ghi rõ một phương án trước khi tính endpoints mới:

**Phương án ưu tiên:** fixed collection f_k của từng fold, weights pi_k công bố và Q_k trên domain×label. Target là `sum_k pi_k sum_sy Q_k(s,y) a_f_k(s,y)`. Support đánh giá phải là test support theo từng k; registry/train support và test support xuất riêng. Không dùng predictions trên bệnh nhân training để lấp test cells. Missing test cells ở một fold có thể làm envelope rộng hơn 0.5.

Q_k class-balanced và fold weights không phụ thuộc Y giữ baseline site-only bằng 1/K. Nếu chọn hỗn hợp OOF có model allocation phụ thuộc site/label, phải tính lại analytic baseline; không áp dụng máy móc 1/K.

**Fallback đúng khoa học:** giữ pooled OOF accuracy như descriptive performance; trình bày plug-in envelope cho observed cross-fitted procedure với weighting rõ, bỏ claim population sharp identification của một f. Đưa proof/known-truth validation vào simulation fixed predictor. Không đánh tráo OOF thành external holdout.

### 6.4. Q sensitivity bắt buộc

- Q_obs: empirical patient distribution, được đo nhưng không có bảo đảm domain generalization. Không gọi Q_obs “invalid” nếu đó đúng mục tiêu nghiên cứu.
- Q_uniform: domain-uniform × label-uniform, diagnostic reference.
- Q_siteweighted: patient-marginal domain weights × label-uniform.
- Q_restricted: chỉ domain có đủ **tất cả nhãn được yêu cầu**, công bố retained mass/patients/domains. Empty set → NOT_DEFINED; không âm thầm đổi nhãn để target tồn tại.
- Q_alpha = (1-alpha)Q_obs + alpha Q_uniform, alpha = 0, .25, .5, .75, 1. Với O_n cố định chứa support Q_obs, omega_alpha = alpha*omega_uniform. Dùng kiểm thử identity này; gọi là sensitivity path, không deployment model.
- External target chứa site/label chưa có trong registry phải giữ mass đó là unsupported, không re-normalize bỏ đi.
- Weighting patient/slide không được trộn. Domain coarsening và đổi Q là hai thao tác riêng.

### 6.5. Sampling uncertainty

Ưu tiên một phương án đơn giản, minh bạch hơn việc gắn tên phương pháp cao cấp chưa thực hiện đúng:

- Trong simulation fixed predictor và independent test: interval từng observed cell, điều chỉnh simultaneous coverage, rồi propagate vào target envelope; báo conservativeness.
- Chỉ dùng binomial interval khi patient outcomes/conditional assumptions phù hợp. Không áp nó như exact population inference cho pooled OOF với models training chồng lấp.
- Real OOF: báo plug-in bounds và uncertainty ước lượng có nhãn approximate/conditional, cùng cluster sensitivity ở W4. Nếu không chứng minh valid population CI, không gắn nhãn exact/nominal 95% guarantee.
- Không nói population identified interval nhất thiết rộng hơn plug-in interval theo quan hệ tập hợp. Confidence set mới là đối tượng xử lý sampling uncertainty.

Đầu ra: `revision_v3/THEORY_SPEC.md`, theorem/proof sửa trong `theory.md` và paper; shared bounds engine; `target_sensitivity.csv`, `predictor_bounds.csv`, `bound_assumptions.json`, toy counterexample tests.

Nghiệm thu: site-only và constant cases đúng; full support đúng; multi-class đúng; arbitrary Q đúng; test metadata không lấp missing evaluation cells; headline >94% không còn trong bản thảo hiện hành.

## 7. W3 — Hoàn thiện CABV thành artifact thực sự dùng được

Ngân sách: 1 ngày. Có thể thiết kế contract cùng W2, nhưng không đóng logic trước khi W2 thống nhất.

### Contract đề xuất

- Registry: sample_id, optional patient_id, label, domain_id; optional fold/split. Có `unit` và `domain_definition`.
- Task schema riêng khai báo label universe; target CSV `domain_id,label,weight`, không suy tất cả nhãn chỉ từ subset được đưa vào.
- Optional predictions: model_id, fold, sample/patient_id, label, probability/prediction; kiểm tra unique keys và coverage trước join.
- Missing patient IDs → patient-level findings NOT_ASSESSED, không đổi slide_id thành patient_id rồi certify sạch.
- Missing domain → báo tỷ lệ/nguồn; không treat mọi UNKNOWN là một site tạo support giả.
- Config gồm loss/metric, unit aggregation, target, min occupancy, contrasts, tolerance normalization và provenance.

Hai lớp đầu ra phải phân biệt:

1. Metadata certificate: support matrix, omega_n, pair support, effective support, partition overlaps, target mismatch, warnings/assumptions; không có model endpoints khi thiếu predictions.
2. Prediction evaluation: observed cell counts/accuracy, predictor structure, bounds type, endpoints, inference type, fold target và provenance.

Trạng thái cần tách: PATIENT_OVERLAP; TRAIN_TEST_DOMAIN_OVERLAP (thông tin về familiarity, không tự động là leakage); EMPIRICAL_TARGET_CELLS_MISSING; LOCAL_CONTRAST_UNSUPPORTED; SUPPORT_COMPLETE_FOR_DECLARED_TARGET; PATIENT_IDENTITIES_NOT_AVAILABLE; DOMAIN_METADATA_UNRESOLVED; CAUSAL_IDENTIFIABILITY_NOT_ASSESSED. Có thể giữ tên v2 để compatibility nếu giải thích rõ semantics; schema mới versioned, migration note bắt buộc.

Chi tiết phải sửa:

- Pair(a,b) supported khác any-pair và khác all-label. 3-class site có A,B hỗ trợ A vs B nhưng không full A,B,C.
- Overlap kiểm đủ ba cặp train/val/test; bản không có split → NOT_ASSESSED.
- Domain/label từ target vắng hoàn toàn khỏi registry phải có zero rows trong support grid.
- Deterministic scientific payload có stable sort/hash; execution timestamp ở wrapper riêng, không claim cả file byte-identical khi timestamp thay đổi.
- Thêm human-readable report + một heatmap gọn; các số lấy từ cùng JSON, không hard-code bảng.
- Không có target truyền vào thì đánh dấu DEFAULT_DIAGNOSTIC_TARGET, không gọi là declared deployment target.

Test quan trọng: negative/NaN weights, zero-sum Q, missing columns, labels lạ, duplicate predictions, multislide patients, conflicting labels, patient leakage chỉ ở train–val, 2/3 classes, unseen target site, empty restricted target, unknown domains, site-only, row-order invariance, duplicate-slide invariance của patient support.

Tạo CLI commands minh họa trong README và smoke test thực sự chạy. `--metadata-only` không cần torch/features; không để dependency GPU cản certificate. Các script target/bounds/named MIL phải gọi cùng engine.

Đầu ra: API/CLI sửa, `schema/cabv-3.x.json` hoặc tương đương, examples, integration tests, `revision_v3/ARTIFACT_CONTRACT.md`.

## 8. W4 — Sửa suy luận thống kê và kiểm chứng model predictions

Ngân sách: 0.5–1 ngày sau W1/W2.

1. Giữ estimand chính là trung bình gap seen-minus-unseen qua fold×label strata, với patient weighting trong strata, nếu phù hợp câu hỏi. Ghi rõ weights và strata thiếu.
2. Site-weighted statistic là sensitivity riêng với estimate/CI riêng. Không lấy p của nó ghép vào patient-weighted estimate.
3. Patient bootstrap cũ chỉ xử lý multislide bằng aggregation; chưa xử lý tương quan giữa bệnh nhân cùng source. Bổ sung cluster sensitivity ở mức domain, giữ tất cả records và folds của domain cùng nhau. Với D0 single-label có thể resample domain trong label; với D1 multi-label phải giữ toàn cụm, không tách một domain theo nhãn rồi giả độc lập.
4. Với bootstrap draw bị mất strata: ghi tỷ lệ không tính được, không âm thầm đổi estimand. Nếu sparse quá, dùng phương pháp khác có giải thích hoặc chỉ báo descriptive. Bootstrap/site-resampling là approximate inference theo population domain giả định, không inference exact cho fixed sites.
5. Không tự hoán vị seen flag như randomized exposure. Familiarity do train split quyết định. Chỉ giữ permutation p nếu mô tả exchangeability hợp lệ và simulation type-I kiểm chứng; nếu không, bỏ p chính và dùng interval/sensitivity có giới hạn rõ.
6. Có thể dùng regression sensitivity với fold×label fixed effects và domain-clustered uncertainty, nhưng phải nói nó là conditional association và không tự đồng nhất coefficient với standardized gap. Cụm ít → báo rõ và kiểm tra small-cluster sensitivity.
7. Null simulation có shared domain effects, nhiều patients/domain, repeated domains qua folds, lệch site size/class; kiểm tra false-positive rate/coverage và Monte Carlo uncertainty. Không thử nhiều inference rồi chọn cái giữ significance.
8. Điều chỉnh family thực sự được khai báo: primary accuracy của các models đã chọn; secondary Brier/NLL/confidence hoặc mô tả không kiểm định. Thêm model mới thì tính lại family, không set Holm_p=p nếu có nhiều hypotheses.
9. Kiểm tra xác suất sát 0/1: raw logits/probabilities, clipping ở reader/export, precision CSV, label orientation và softmax. Nếu file chỉ lưu hard labels, NLL/calibration không hợp lệ; phải replay probabilities thật hoặc bỏ các claim đó.
10. Site-size sensitivity dùng registry patient count và training patient count (hai biến khác nhau), overlap/common-support diagnostics. Median tương tự không loại được size/domain confounding. Không biến adjusted association thành causal attribution.

Đầu ra: `inference_patient.csv`, `inference_domain.csv`, `inference_null_validation.csv`, `probability_audit.json`, revised Table 4; `revision_v3/INFERENCE_SPEC.md` ghi statistic, null, weights, resampling và scope.

Tham khảo nền tảng cho phụ thuộc khi permutation: [Winkler et al., Multi-level block permutation](https://ora.ox.ac.uk/objects/uuid%3Af18e2a8e-c302-433d-b5dd-ff35a495f1b1). Không coi trích dẫn này là chứng minh tự động cho thiết kế cụ thể của mình.

## 9. W5 — Mở rộng thực nghiệm có giá trị cao

### E5.1. Simulation: hỗ trợ đầy đủ thì đánh giá đúng target cải thiện được gì?

P1 lõi, CPU, 0.5–1 ngày bao gồm phân tích. Dùng generator hiện có nhưng tách train / independent evaluation / oracle, namespaces bệnh nhân không trùng giả.

- Giữ fixed predictor trong mỗi replicate; rho, signal strength, sample size và seeds đóng băng trước chạy mới.
- So sánh pooled accuracy; direct cell-standardization cho cùng Q; optionally IPW với known sampling probabilities trong simulation; CABV envelope khi cell thiếu; oracle độc lập.
- Các chế độ: full support và cân bằng; full population support nhưng correlated labels; rare cells có sampling zeros; population structural zeros; multi-class; correlated patients/domain để kiểm uncertainty.
- Hai số support riêng: population support biết từ generator và realized evaluation support. Certificate không được nhìn oracle support/outcomes khi audit empirical data.
- Empty empirical cell → missing-cell bound/NOT_ESTIMABLE, không tự gán accuracy=0, không quietly drop site.
- Báo absolute error với target, đúng-target CI coverage, interval width, empirical omega, runtime, kết quả theo signal regime (không chỉ pooled 4,500 cấu hình).
- Oracle Monte Carlo error cần đủ nhỏ hoặc được lượng hóa; không gọi oracle finite sample là exact truth.
- Dùng coarse pilot 10 seeds để kiểm logic/runtime, không chọn headline. Final seeds định trước và báo Monte Carlo SE. Thêm regimes có thể dùng grid nhỏ hơn để không phình compute; không giữ “4,500” nếu thiết kế thay đổi.

Giá trị cần chứng minh: CABV không chỉ cảnh báo; khi support đủ và Q khác pooled composition, estimator đúng Q là lựa chọn khả thi. Khi support thiếu, báo uncertainty hợp lý hơn một point estimate sai target. Không đặt acceptance criterion là mọi standardized estimator đều tốt hơn pooled ở mọi n.

Đầu ra: `simulation_v3/runs.csv`, `summary.csv`, `config.json`, `coverage_diagnostics.csv`, figure “target error / envelope width / support” chung.

### E5.2. Breadth audit: chuyển metadata-readiness thành audit có kiểm chứng

P1 lõi, metadata-only; 0.5–1 ngày và timebox truy tìm từng nguồn.

Snapshot Patho-Bench đã kiểm tra có 33 datasets/95 tasks, gồm PANDA và nhiều CPTAC; **không có thư mục TCGA trong inventory này**. Không giả định barcode TCGA có sẵn ở 95 tasks. Dùng parser theo dataset; barcode recovery chỉ dùng nơi ID thật sự encode provenance. [Released Patho-Bench tree](https://huggingface.co/datasets/MahmoodLab/Patho-Bench/tree/main)

1. Giữ kết quả cũ ở mức “không có cột thuộc allowlist trong split files đã kiểm tra”, chưa kết luận không thể audit.
2. Phân bốn trạng thái: EXPLICIT_FIELD, DERIVABLE_ID với specification, JOINABLE_PUBLIC_METADATA với key/source đã xác minh, UNRESOLVED_WITHIN_AUDIT_SCOPE. Báo match rate, ambiguity và confidence.
3. Đọc schema/config/dataset documentation và kiểm tra giá trị, không chỉ tên cột hoặc 5 dòng đầu. Không gán `primary_tumor_site` làm acquisition center. Không gán folder dataset hoặc cohort code thành hospital nếu không có căn cứ.
4. PANDA là ứng viên join tốt vì nghiên cứu gốc có hai nguồn thu thập; kiểm tra source mapping tới released IDs trước khi gọi recovered. Không tự tạo nhãn source từ ISUP grade. [PANDA study](https://www.nature.com/articles/s41591-021-01620-2)
5. Lập danh sách tất cả classification tasks có label universe rời rạc và domain map kiểm chứng được. Đặt tiêu chí chọn trước khi tính purity; chạy tất cả tasks đủ điều kiện trong ngân sách. Survival/regression không áp trực tiếp site×class audit nếu chưa định nghĩa estimand khác; không binarize hậu nghiệm.
6. Mục tiêu 3–5 registry/thiết kế tự nhiên ngoài local TCGA nếu truy cập được, gồm ít nhất một classification task không đơn thuần ghép cancer-project labels. Nếu không đủ, báo số thực và giữ limitation; không biến mục tiêu số lượng thành điều kiện bịa evidence.
7. Giữ PathoROB như positive/partial controls; 94 quartets có dữ liệu chồng lấp, không gọi 94 independent datasets. DANTA là protocol replication trên cùng population, không external cohort.
8. Với mapping không hoàn chỉnh, công bố tỷ lệ bị loại và estimand conditional-on-mapped; không gọi bound trên subset là bound toàn registry.

Đầu ra: `registry_inventory.csv`, `metadata_recoverability.csv`, `external_support_audit.csv`, `source_joins/` manifests, bảng kết quả coverage/omega/effective counts theo task và domain definition.

### E5.3. Baseline CPU trên features hiện có

P1 lõi, 0.25–0.5 ngày nếu cache đầy đủ.

- Dùng mean-feature logistic regression với frozen canonical folds, patient-level evaluation, scaler fit train-only, hyperparameter chọn validation-only.
- Baselines cùng patients/folds: class prior, train-only TSS lookup, source-name lookup (nếu W1 đủ mapping), logistic trên mean UNI2-h features; HIER/IER giữ như audited models có tên/mô tả.
- Báo pooled accuracy/balanced accuracy, descriptive pooled AUROC khi có hai lớp, seen/unseen theo D0/D1, Q bounds đã sửa và runtime. Không dùng AUROC loss formula của accuracy.
- TSS/site baseline ties và unseen-site fallback phải deterministic; baseline fit từ training, không từ full registry.
- Tận dụng raw baseline trong `evaluate_site_subspace.py` nếu provenance khớp; audit trước khi reuse để tránh chạy lại vô ích.
- Nếu chỉ một seed và một encoder, ghi đúng phạm vi; không nói kết quả đại diện mọi MIL/foundation model.

Đầu ra: `models/mean_logistic/`, model/config/validation metrics, standardized OOF predictions và bảng tổng hợp gọi shared evaluator.

### E5.4. External support-masking validation có outcomes thật

P1 có điều kiện, quyết định khả thi trong 2 giờ khảo sát. Budget 0.5–1 ngày sau khi có data/features. Không chặn P0 hoặc E5.1 nếu inaccessible.

PathoROB có đường dẫn public data/code; guide chính thức mô tả extraction tải khoảng 100K images (~2GB), không xác nhận có sẵn mọi precomputed features. Không giả định đây là thí nghiệm CPU miễn phí nếu thiếu encoder/features. [PathoROB code và user guide](https://github.com/bifold-pathomics/PathoROB)

Thiết kế ưu tiên: balanced dataset có true center, labels, patient/slide grouping và frozen feature/prediction outputs được phép dùng.

1. Tách training, validation và evaluation theo grouping thật. Nếu chỉ biết slide ID, group theo slide và công bố patient independence chưa xác minh; patch-level support không được trình bày như patient-level clinical evidence.
2. Fit/freeze một classifier trước khi tạo masks. Không retrain mỗi mask ở primary experiment: mục tiêu là mất evaluation support của cùng model.
3. Đóng băng Q từ full held-out evaluation population/reference set. Tạo mask patterns full/partial/nested và rare-cell thinning, deterministic seeds. Ẩn toàn bộ outcomes/predictions của cells bị mask khỏi evaluator nhưng giữ target cell universe.
4. CABV tính support/envelope từ phần còn thấy. Sau đó reveal hidden outcomes để tính full-evaluation target accuracy. Đây là reference finite-set value, không population ground truth.
5. So sánh pooled-visible score, complete-case score (estimand thay đổi phải ghi rõ), target standardization khi đủ support, và CABV bounds. Báo value error, envelope width và detection of missing cells.
6. Containment finite-set dưới complete-cell masking có tính chất đại số, không quảng cáo như khám phá thống kê. Thí nghiệm hữu ích ở độ lớn sai lệch và hành động báo cáo; population CI coverage vẫn phải kiểm riêng trong simulation.
7. Chứng minh target/predictor-aware bounds xử lý đúng site-only và constant baselines. Không tạo missing image cells bằng cách đổi nhãn ảnh.

Fallback: dùng simulation E5.1 + balanced metadata controls; chỉ ghi real masking “deferred, features unavailable”, không mô tả đã validation real predictions ngoài TCGA.

### E5.5. Named MIL replication — chỉ sau các gate

P2. ABMIL trước, CLAM-SB sau. Baseline gọi tên phải khớp công trình hoặc ghi rõ reimplementation/variant. [ABMIL](https://proceedings.mlr.press/v80/ilse18a.html), [CLAM official implementation](https://github.com/mahmoodlab/CLAM).

Không chạy `train_named_mil.py` nguyên trạng. Cần sửa hard-coded feature root, 68 sites, K=2 và omega=.5; loại local inference duplicates; thực hiện Holm thật; lưu checkpoints/config/logs; output giữ slide + patient IDs, fold, probabilities, labels, site definition và split hashes. Validation hiện ở slide-level phải kiểm tra/đổi sang patient-level nếu paper tuyên bố selection patient-level.

Kiểm tra CLAM instance-loss weight/convention, loss family, subtype behavior, top/bottom-k handling và architecture so với bản chính thức. Không gắn “exact canonical protocol” chỉ vì dùng đúng folds/feature dimension. Feature cache toàn bộ bags có thể tốn RAM lớn; dùng bounded cache/streaming hoặc budget rõ.

Chạy smoke một fold trước, ghi runtime, GPU RAM và RAM. Nếu GPU không dùng được hoặc dự báo hoàn tất sau cutoff, dùng mean logistic + in-house models được mô tả đầy đủ. Không silently chuyển training dài sang CPU.

Nếu khả thi: 5 folds × 1 seed cho coverage đầu tiên; thêm seeds chỉ với danh sách cố định và đủ thời gian. Không chọn best seed, không đếm model-seed như cohort độc lập. Tính lại hypothesis family nếu các tests là confirmatory; báo exploratory nếu thêm sau khi đã xem kết quả.

### E5.6. Sensitivity assumptions / data acquisition report

P2 tùy thời gian, không phải theorem mới mặc định.

- Cho người dùng khai báo khoảng [a_c,b_c] của missing-cell accuracy có lý do khoa học; quét độ rộng giả thiết để xem kết luận ranking thay đổi ở đâu. Không suy missing cells từ observed cells cùng source mà giấu assumption.
- Báo model difference bounds so với site-only analytic benchmark, không dùng tỷ lệ overlap marginal intervals.
- Metadata-only có thể liệt kê cells mang Q mass lớn để ưu tiên thu thập. Thêm 1 patient chỉ đổi empirical presence, chưa bảo đảm precision; xếp hạng hỗ trợ acquisition không được hứa giảm uncertainty bằng đúng Q(c) trong thực tế hữu hạn.
- Coarsening domains không phải thu thập dữ liệu mới; patient split/site split không tạo missing cells.

## 10. W6 — Viết lại paper quanh kết quả cuối cùng

Ngân sách: 1–1.5 ngày, làm sau W1/W2 và có thể cập nhật bảng khi E5 chạy.

### Câu chuyện mục tiêu

1. Patient disjointness kiểm tra identity leakage; target-support và source semantics là kiểm tra khác.
2. Domain definition có thể ảnh hưởng support certificate mạnh; raw registry codes không tự là acquisition institutions.
3. CABV minh bạch hóa target, provenance, empirical coverage và phần performance chưa được ràng buộc, có predictor-aware exceptions.
4. Simulation và audits thực chỉ ra khi nào cần standardization, bounds, metadata recovery hoặc thêm dữ liệu.

Title gợi ý, chốt theo kết quả: **What Does a Pathology Benchmark Identify? Auditing Targets, Provenance, and Empirical Support**. Có thể giữ “When Patient-Disjoint Is Not Site-Independent” nếu phần còn lại không suy rộng raw TSS thành physical site.

### Bố cục 12 trang dự kiến

| Phần | Ngân sách trang |
|---|---:|
| Title/authors/abstract + Introduction | 1.5 |
| Related work / contribution boundary | 0.75 |
| Estimand, empirical support, predictor-aware bounds | 1.75 |
| CABV contract + provenance resolution | 1.25 |
| Known-truth/actionability validation | 1.5 |
| Registry breadth + resolution sensitivity | 1.75 |
| Model case study + inference | 1.5 |
| Limitations/reporting/conclusion/disclosures | 1.0 |
| Buffer cho float/author block | 1.0 |

Tổng 12; references ngoài ngân sách. Kiểm trên PDF thật, không ước lượng bằng section count. Nếu cần cắt: WISP negative-result detail và phụ lục seed/grid dài chuyển artifact; không cắt điều kiện theorem, domain semantics hoặc inference assumptions.

Figure ưu tiên: (1) source-resolution/support comparison thật; (2) target sensitivity hoặc simulation error/width. Không thêm nhiều heatmaps có cùng thông tin. Tối đa khoảng 3 bảng chính: registry audit, model targets/bounds, inference hoặc simulation. Số float điều chỉnh theo layout thực, không mục tiêu hình thức.

### Claim rules và sửa diễn đạt

- Xóa mọi claim “any predictor width = omega”, “MIL equivalent to lookup vì 94% overlap”, “sample empty cell proves P=0”.
- Không nói patient-random/LOSO luôn sai; accuracy trên single-label held-out domain vẫn tính được, within-domain AUROC cần cả hai lớp. Pooled LOSO AUROC là một đại lượng khác, không tự là within-domain discrimination.
- Site information trong embeddings là association, không chứng minh HIER/IER causally dùng site.
- Brier/NLL là proper scoring rules; không tự tách calibration/discrimination. NLL unbounded về lý thuyết nên không áp [0,1] bounds engine cho NLL nếu chưa định nghĩa clipped bounded loss riêng.
- Thay lý do “only locally available” bằng phạm vi khoa học cụ thể và limitation; có model configs thật và provenance.
- Nêu foundation encoder pretraining-overlap provenance nếu biết; không khẳng định không leakage pretraining khi không xác minh được.
- Tách DANTA cùng population, PathoROB controls, recovered metadata audit và real external model evaluation.
- 95 tasks không phải 95 independent cohorts; thông tin source/provider trong metadata không đồng nghĩa lab/scanner.
- Ghi protocol sửa là retrospective reanalysis. Future experiments mới có prospective analysis freeze; không backdate preregistration.
- Trích đúng phiên bản encoder UNI2-h/model card; paper UNI 2024 không tự mô tả đầy đủ checkpoint UNI2-h đang dùng.
- Mỗi số trong abstract có một artifact/row/assertion; chưa có kết quả thì không viết con số dự kiến.

Đầu ra: `manuscript/paper.tex`, `paper.pdf`, bibliography cập nhật; `claim_evidence_matrix.md` viết lại quanh kết quả cuối, không để bảng VERIFIED cũ che lỗi mới; `submission_readiness.md` cập nhật trung thực.

## 11. W7 — Tái lập và kiểm tra submission

Ngân sách: 0.5–1 ngày. Sửa `run_pipeline.sh` thành stages có config/out-dir và chế độ smoke/full, hoặc tạo runner mới rồi chuyển README tới entrypoint đúng.

- Stage metadata không tải images; stage model training opt-in; external sources pin commit/checksum. Clone main không đủ tái lập.
- Chạy unit/integration tests mới và smoke end-to-end trên toy dataset từ môi trường sạch. Dùng cached analysis để kiểm số bảng; không retrain toàn bộ chỉ để kiểm LaTeX.
- Test các bất biến khoa học, không chỉ mirror implementation. Đặc biệt constant/site-only, zero target mass, outside-registry target cells, repeated patients, multiclass partial support, estimator weighting và Q push-forward.
- Build bảng từ versioned artifacts. CI/bounds headings phân biệt, rounding thống nhất, figure axes/units đọc được.
- Kiểm warnings LaTeX, undefined refs, citations, embedded fonts, author block, không số trang, không placeholder/TODO hiện trên PDF. Xem trực quan toàn bộ PDF khi chốt.
- Disclosure/funding/acknowledgments thuộc nội dung ngoài references cần nằm trong 12 trang. Không chỉ tắt page numbers ở trang đầu; kiểm mọi trang sau maketitle.
- Thông tin author/ORCID/affiliation/funding phải lấy từ người dùng/nguồn được họ xác nhận; không tự điền. Agent báo một lần danh sách thiếu cụ thể và tiếp tục phần khác.
- Artifact release chỉ chuẩn bị local package/README; không public raw patient identifiers/features hoặc tài liệu không có quyền phân phối. Metadata source licences phải được ghi đúng; không tự gửi email xin quyền trong phiên triển khai.

Venue: tối đa 12 trang ngoài references, CCIS/LNCS, single-blind, không số trang. Abstract deadline 09/09/2026, full paper 16/09/2026. Timezone deadline chưa được xác minh; kiểm EasyChair/website khi chuẩn bị nộp, không mặc nhiên coi là AoE. [SOICT instructions](https://soict.org/submission/paper-submission/), [dates](https://soict.org/submission/).

## 12. Lịch triển khai và điều kiện cắt scope

Đây là lịch mục tiêu từ 05/09, agent phải cập nhật theo ngày bắt đầu thực và benchmark runtime. Đừng giữ deadline nội bộ đã qua rồi tiếp tục mọi stretch task.

| Ngày mục tiêu | Việc chính | Gate / báo cáo |
|---|---|---|
| 05–06/09 | W0, W1, theorem/bounds specification W2 | G0: data integrity; G1: domain-resolution finding và narrative quyết định |
| 06–07/09 | W2/W3; W4 specification; freeze experiments mới | G2: math tests pass, target/OOF contract rõ |
| 07–08/09 | W4, E5.1, E5.2, mean logistic | G3: inference không dùng lại p sai; interim evidence table |
| Trước 09/09 | Chuẩn bị title/abstract đã phản ánh P0, tác giả thật | Người dùng đăng ký abstract; không chờ mọi stretch experiment |
| 08–10/09 | E5.4 nếu có dữ liệu; ABMIL nếu GPU khả thi | Quyết định stop/go sau smoke; không đụng canonical test selection |
| 10–11/09 | Hoàn tất bảng/figures và draft W6 | G4: evidence freeze, không mở hướng training mới |
| 12–13/09 | Adversarial re-review + sửa kết quả cần thiết | Báo cáo về người review với issue closure + before/after |
| 14–15/09 | Clean reproduction, PDF/format, citation và artifact packaging | G5: submission candidate đủ 12 trang và không lỗi P0 |
| 16/09 | Deadline chính thức, chừa buffer timezone/upload | Chỉ người dùng/agent được ủy quyền riêng thực hiện submit |

Nếu bắt đầu muộn hoặc bị giới hạn tài nguyên:

1. **Minimum defensible submission:** W0–W4 + sửa W6/W7, simulation đúng-target, CPU baseline, truthful external metadata audit. Tất cả lỗi P0 phải đóng; không được giảm tiêu chuẩn đúng để giữ deadline.
2. **Gói nên đạt:** minimum + W1 resolution findings rõ + ít nhất một audit classification tự nhiên ngoài hai local tasks + E5.4 nếu truy cập được.
3. **Stretch:** named ABMIL/CLAM, nhiều seeds/encoders, data-acquisition sensitivity. Dừng trước evidence freeze nếu chưa khả thi.
4. Không lấy việc p không significant hoặc benchmark audit không phát hiện confounding làm blocker. Đó là kết quả cần báo; đổi claim theo evidence.
5. External credentials/data/GPU thiếu: báo blocker cụ thể, timebox, chuyển fallback. Không yêu cầu người dùng duyệt lại các bước sửa CPU đã được giao.
6. Nếu theorem/OOF/domain semantics không chốt được trước freeze, bỏ các headline nhận dạng/ranking phụ thuộc chúng và viết paper thực nghiệm hẹp hơn; không nộp một theorem biết sai.

## 13. Definition of done và báo cáo để reviewer kiểm tra lại

Không tự đánh dấu “ready” chỉ vì tests pass hoặc PDF compile. Hoàn tất cần:

- R01–R23 đều có resolution hoặc limitation + claim removal tương ứng; không còn Critical mở.
- Domain mapping evidence đã kiểm; raw-TSS và source-name được phân biệt xuyên suốt.
- Bound engine xử lý predictor structure, declared Q và OOF đúng specification đã chọn.
- Estimate, CI và p (nếu có) cùng statistic, hoặc trình bày rõ là analyses khác nhau; inference assumptions và null checks có artifact.
- CABV metadata-only CLI chạy được; prediction stage khớp paper; unit identity không bị giả tạo.
- Các kết quả mới có manifests, seeds, configs, logs, exclusions và source hashes. Bảng paper sinh từ chúng.
- Bài trong format venue, có author block thật, references đúng và không còn claim quá evidence.

Agent cập nhật `revision_v3/STATUS.md` sau mỗi work package, không chỉ cuối đợt. Nếu cần đổi kế hoạch: ghi lý do, bằng chứng và impact; không quietly skip.

### Báo cáo cuối bắt buộc: `revision_v3/IMPLEMENTATION_REPORT.md`

1. **Verdict hiện tại:** READY_FOR_REVIEW / NEEDS_FIX / BLOCKED; đây là technical readiness, không dự báo accept.
2. **Snapshot:** source state, diff/hash, dataset/split/feature hashes, env và thời gian chạy.
3. **Issue closure:** mỗi R-ID, before, fix, file/function, test/artifact, residual risk. Không ghi FIXED chỉ vì thêm disclaimer nếu code/claim vẫn sai.
4. **Scientific changes:** TSS vs source-name, theorem, empirical/population distinction, fixed/OOF target, site-only baseline, inference unit, metadata readiness.
5. **Before/after table:** accuracy, target weights, omega, lower/upper, bound type, gap, CI, p-family; số nào thay đổi và vì sao. Số cũ sai được đánh dấu superseded.
6. **Experiments:** completed/failed/deferred, config/seed/grid, runtime, n_patients/n_domains, kết quả âm cũng phải có.
7. **Novelty check:** liên hệ PathoROB, site-decoding prior art, partial-identification evaluation prior art; đóng góp mới thực tế còn lại.
8. **Reproduction:** exact commands đã chạy, exit codes, tests output, clean smoke và build output. Không ghi command dự kiến như đã chạy.
9. **Submission:** trang body/references, authors, numbering, unresolved citation, data/code availability.
10. **Outstanding:** còn việc gì, deadline/cost, thông tin nào cần người dùng, có ảnh hưởng claim nào.

File bàn giao tối thiểu:

```text
soict_siteconfound/
  SOICT2026_MASTER_IMPLEMENTATION_PLAN.md
  revision_v3/
    STATUS.md
    IMPLEMENTATION_REPORT.md
    BASELINE_SNAPSHOT.md
    THEORY_SPEC.md
    INFERENCE_SPEC.md
    ARTIFACT_CONTRACT.md
    input_manifest.csv
    issue_tracker.csv
    environment.txt
  results/revision_v3/
    data_integrity.json
    source_mapping.csv
    domain_resolution_audit.csv
    metadata_recoverability.csv
    target_sensitivity.csv
    predictor_bounds.csv
    inference_patient.csv
    inference_domain.csv
    inference_null_validation.csv
    probability_audit.json
    simulation_v3/
    models/
  manuscript/
    paper.tex
    paper.pdf
    claim_evidence_matrix.md
```

Tên file có thể điều chỉnh hợp lý nhưng báo cáo phải link được tới đầu ra thật; task chưa chạy thì đánh dấu không có artifact, không tạo CSV số giả cho đủ cây thư mục.

## 14. Prompt có thể giao nguyên văn cho agent triển khai

> Đọc và triển khai `soict_siteconfound/SOICT2026_MASTER_IMPLEMENTATION_PLAN.md` trong `/mnt/data/minhtt/Gmmamba_ours`. Đây là kế hoạch sửa và mở rộng paper CABV để nộp SoICT 2026. Ưu tiên W0–W4 và đóng các lỗi Critical trước khi chạy thêm models; audit mapping TSS→source-name là gate bắt buộc. Bảo toàn dữ liệu, canonical splits/predictions/checkpoints và các thay đổi ngoài phạm vi. Ghi outputs mới vào `results/revision_v3/`, cập nhật `revision_v3/STATUS.md` và issue tracker sau mỗi work package. Làm core CPU dù GPU/external data không có; dùng stop/go và fallback của kế hoạch. Không tối ưu để giữ headline cũ hoặc p-value. Viết lại paper, bảng và claim-evidence theo kết quả thật; chỉ chuẩn bị submission local, không tự submit/publish/email. Cuối cùng tạo `revision_v3/IMPLEMENTATION_REPORT.md` với before/after, command logs, tests, residual issues và file PDF để tôi chuyển cho reviewer rà soát lại. Nếu nội dung kế hoạch sai hoặc giả thiết không hợp lệ, nêu phản ví dụ/bằng chứng, sửa specification trước và giải thích trong báo cáo; không thực hiện máy móc.

## 15. Nguồn cần giữ trong research/citation log

Các nguồn dưới đây được tra cứu ngày 05/09/2026. Khi trích theorem/method cụ thể, agent phải đọc phần phương pháp liên quan; danh sách này không thay cho kiểm tra applicability.

- [GDC TSS mapping](https://gdc.cancer.gov/resources-tcga-users/tcga-code-tables/tissue-source-site-codes) và [barcode specification](https://docs.gdc.cancer.gov/Encyclopedia/pages/TCGA_Barcode/): provenance semantics, không nhầm TSS với center field của sequencing.
- [PathoROB paper](https://www.nature.com/articles/s41467-026-73923-2), [code](https://github.com/bifold-pathomics/PathoROB): nearest empirical robustness benchmark và nguồn thiết kế kiểm chứng.
- [Kömen et al. 2024](https://arxiv.org/abs/2411.05489): hospital signatures trong FM embeddings đã được nghiên cứu.
- [Polo et al. 2024](https://arxiv.org/abs/2312.04601): model evaluation bằng partial identification đã có prior art.
- [Imbens–Manski 2004](https://doi.org/10.1111/j.1468-0262.2004.00555.x): confidence intervals khác identified sets.
- [Winkler et al. 2015](https://ora.ox.ac.uk/objects/uuid%3Af18e2a8e-c302-433d-b5dd-ff35a495f1b1): permutation với dependence/exchangeability constraints.
- [Barnard et al., author research record](https://jaredhuling.org/research/): tham khảo estimand choice khi thiếu overlap; đây là causal setting, không tự chuyển tất cả kết quả sang predictor evaluation.
- [Patho-Bench released splits](https://huggingface.co/datasets/MahmoodLab/Patho-Bench/tree/main): audit đúng phạm vi files/releases; không kết luận toàn bộ nguồn metadata absent.
- [PANDA original study](https://www.nature.com/articles/s41591-021-01620-2): ứng viên provenance recovery thực, cần xác minh keys/permissions.
- [ABMIL](https://proceedings.mlr.press/v80/ilse18a.html), [CLAM code](https://github.com/mahmoodlab/CLAM): baseline fidelity.
- [SOICT submission](https://soict.org/submission/paper-submission/): kiểm lại format/dates trước nộp.
