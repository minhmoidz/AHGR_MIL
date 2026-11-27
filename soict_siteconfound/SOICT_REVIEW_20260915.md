**Rà soát bản thảo CABV để nộp SOICT 2026 — 15/09/2026**

**Đánh giá:** Bài có vấn đề nghiên cứu phù hợp và có thể phát triển thành một bài về phương pháp đánh giá benchmark thuyết phục. Tuy nhiên, tôi chưa khuyên nộp nguyên trạng: bản chính, phụ lục và artifact còn một số mâu thuẫn có thể làm phản biện nghi ngờ độ tin cậy của toàn bộ kết quả. Ưu tiên cao nhất là sửa các mâu thuẫn này và giới hạn kết luận đúng theo giả định; sau đó mới tăng số thí nghiệm.

Bản được rà soát: `manuscript/paper.tex`, `abstract_revised.tex`, `theory_revised.tex`, `supplementary.tex`; PDF `soict2026_paper.pdf` và `soict2026_supplementary.pdf`; các kết quả TCGA, Phase 2A, PathoROB và mã tạo bảng/hình. Tôi đã đọc nội dung PDF, xem trực quan các trang chứa hình/bảng chính, đối chiếu một số số liệu quan trọng bằng Python, và chạy 33 kiểm tra liên quan. Đây là rà soát bản thảo và artifact hiện có; không phải chạy lại toàn bộ huấn luyện hay xác minh độc lập mọi tài liệu tham khảo.

**1. Điều nên giữ và cách định vị bài**

Vấn đề “patient-disjoint chưa đủ để trả lời câu hỏi so sánh trên các site–label cells chưa quan sát” có giá trị thực tế. Việc phân biệt target Q, độ phân giải site, support uncertainty và sampling uncertainty là phần có thể giúp người dùng benchmark ra quyết định tốt hơn. Các kết quả D0/D1, lookup baseline và thí nghiệm che dữ liệu có đáp án tham chiếu là những thành phần đáng giữ.

Tôi khuyên định vị CABV là **giao thức kiểm tra mức độ bằng chứng hỗ trợ một so sánh mô hình**, dựa trên partial identification đã có. Sức mạnh của bài nằm ở việc vận hành nguyên lý này một cách đúng, rõ và tái lập được trên pathology. Công thức độ rộng 2ω, dominance graph và missing-first riêng lẻ khó tạo thành tuyên bố phương pháp mới mạnh.

Tên bài có thể gọn hơn: **“Support-Aware Model Comparison in Multi-Site Pathology Benchmarks”**. Hook “When Patient-Disjoint Is Not Site-Independent” vẫn dùng tốt trong mở bài. Đổi tên là lựa chọn biên tập, không phải điều kiện bắt buộc.

Nên gom thành ba đóng góp: (i) target-aware certificate và quy tắc quyết định với phạm vi bảo đảm rõ; (ii) audit trên các registry và thí nghiệm masked-reference cho thấy tác động đến kết luận; (iii) công cụ tái lập và minh họa thu thập thêm bằng chứng. Tránh trình bày bốn đóng góp ngang nhau khi hai phần chỉ là hệ quả trực tiếp của cận.

**2. Các điểm bắt buộc sửa trước khi nộp**

**P0-A — Phụ lục chưa phản ánh đúng thí nghiệm đã chạy.**

Đối chiếu `manuscript/supplementary.tex:122`, `:130`, `:143`, `:160`, `:179` với `phase2a_config.json`, `results/phase2a/confirm_report.json`, `results/phase2a/confirm_aggregated.csv.gz` và cấu hình các run:

| Nội dung | Phụ lục hiện viết | Bằng chứng trong workspace / cách sửa |
|---|---|---|
| Seed Phase 2A | 50 seeds, 100–149 | Run confirm dùng L1: 200 seeds 0–199; L2: 100 seeds 0–99. |
| Các cặp predictor | Invariant/Shortcut/Uniform | 36 blocks H2 dùng `bio_vs_site`, `refit_pair`, `constructed_gap_pair`; protocol rộng hơn còn có các cặp kiểm soát. |
| 36 blocks | Dễ hiểu thành 36 blocks oracle | Có 9 blocks L1 và 27 blocks L2. |
| Abstention 84.3% | Gắn vào một hàng oracle ω=0.25 | 84.3346% là macro-average của 32/36 blocks heterogeneous-ω có giá trị hợp lệ, gộp cả hai layer. Riêng L1 khoảng 84.9844%. Bốn blocks không có oracle gap vượt δ nên metric này không xác định. |
| Các số 78.4%, 76.2%, 85.6%, 0.0142… | Bảng tổng hợp viết trực tiếp trong TeX | Chưa xác lập được nguồn tương ứng từ giao thức/artifact được dẫn. Cần tái tạo bảng bằng script với định nghĩa hàng và mẫu số rõ; không giữ số chỉ vì chúng trông hợp lý. |
| MIL-A: learning rate / epoch / patience | 2e-4 / 50 / 15 | Config lưu `epoch: 100`; mã `Meta_Ours/run_ours.py` hiện tại dùng lr=1e-4, patience=20. Phải truy về training provenance trước khi xác nhận giá trị lịch sử, do model card đã ghi có khoảng trống provenance. |
| Số bệnh nhân Lung theo lớp | 477 / 469 | Split canonical và OOF hiện có 468 class-0, 478 class-1. Cần dùng mapping cohort để ghi đúng LUAD/LUSC. |
| Feature probe | Chỉ mô tả probe dự đoán site | Cần mô tả riêng Mean-Logistic dự đoán nhãn bệnh và probe dự đoán site; đây là hai nhiệm vụ khác nhau. |

Cách sửa hiệu quả: viết lại phụ lục từ các config và artifact đã đóng băng, sinh bảng tự động, ghi số seed, denominator, estimand và đường dẫn nguồn cho từng bảng. Kiểm tra lại cả số bệnh nhân Kidney thay vì sao chép từ bản trước.

**P0-B — Phần đóng góp gắn nhầm 21% với thiếu một cell.**

`manuscript/paper.tex:74` viết “missing a single cell (ω=0.10) causes … up to 21.0%”. Trong `results/pilot_camelyon_mask_audit.csv` và `pilot_study_results.json`:

| Cells bị che | Số masks | Pooled: tỷ lệ kết luận ngược reference | Standardized: tỷ lệ kết luận ngược reference | CABV: tỷ lệ quyết định |
|---|---:|---:|---:|---:|
| 1 | 10 | 0% | 0% | 0% |
| 2 | 45 | 2.22% | 4.44% | 0% |
| 3 | 120 | 5.00% | 15.00% | 0% |
| 5 | 252 | 11.90% | 21.03% | 0% |

Tất cả tỷ lệ lỗi ở bảng này lấy **mọi mask trong nhóm k** làm mẫu số. Tỷ lệ lỗi có điều kiện trên các lần đã quyết định là đại lượng khác.

Câu sửa đề xuất: “A single missing cell already prevents certification by the support-aware rule. With five cells masked, observed-support standardized rankings contradict the complete-reference ordering in 21.0% of masks.”

Giữ “CABV abstains in all 427 masks” ngay cạnh kết quả 0% lỗi. Nếu báo lỗi có điều kiện trên quyết định cho CABV, ghi N/A khi không có quyết định.

**P0-C — Mô tả thí nghiệm complete support không đúng cho toàn bộ 300 trials.**

`manuscript/paper.tex:105` và `:110` nói tất cả 8×2 cells đều được quan sát. Nhưng tại ρ=0.9, `results/simulation_trials_rho_0.9.csv` có **2/50 trials thiếu một cell**, ω=0.0625; 48 trials còn lại có ω=0. Toàn bộ grid do đó có 298/300 trials complete support.

Ngoài ra, regret 0.2085 là kết quả tại ρ=0.9; không phải giá trị chung cho mọi ρ≥0.4. Ở ρ=0.4 regret pooled là 0.036235. Kết quả 0% false superiority của standardized/support-aware phải giới hạn vào các điều kiện được báo: tại ρ=0 và 0.2, artifact ghi lần lượt 4% và 2% so với Monte Carlo reference.

Hai cách sửa hợp lệ: mô tả trung thực grid là “predominantly complete empirical support”, báo các ngoại lệ và phân tích riêng complete-support trials; hoặc chạy một thí nghiệm stratified mới bảo đảm n_c>0, giữ riêng với grid cũ. Không loại trial âm thầm. Cần ghi rõ reference ở thí nghiệm này là Monte Carlo sample 16,000, khác analytic oracle của Phase 2A.

**P0-D — “Outer envelope chứa 0” chưa chứng minh ranking thật không được định danh.**

Theorem 1 cho một outer envelope hợp lệ. Điều đó đủ để nói quy tắc CABV chưa chứng nhận superiority. Nó chưa đủ để khẳng định mọi ranking đều không thể được nhận diện, trừ khi chứng minh có các completion hợp lệ cho các kết luận khác nhau.

Sửa cách diễn đạt tại running example (`paper.tex:67`), các takeaway và abstract theo hướng: **“not certified by this envelope under the declared completion model”**. Chỉ dùng “ranking is non-identified” khi có chứng minh thích hợp. Với margin δ, phân biệt không chứng nhận superiority với equivalence.

Điểm này xuất hiện ngay trong kết quả TCGA. Corollary về site lookup cho accuracy đúng bằng 0.5. Vì vậy có thể dùng trực tiếp cận của MIL-A trừ 0.5:

\[
\Delta_Q(\mathrm{MIL\!-\!A},g)\in[0.337543-0.5,\;0.965481-0.5]
= [-0.162457,\;0.465481].
\]

Độ rộng chỉ 0.627938, trong khi `paper.tex:209` báo cận tổng quát khoảng [-0.624, 0.632], rộng 1.255876. Cận đang báo vẫn là outer bound hợp lệ, nhưng bỏ qua thông tin chính bài đã chứng minh. Nên dùng cận có xét cấu trúc predictor cho các cặp với lookup. Kết luận Unresolved vẫn giữ nguyên, nhưng lập luận mạnh và nhất quán hơn.

**P0-E — Đồng bộ định nghĩa và chứng minh toán học.**

Các điểm cụ thể:

- Main định nghĩa ℓ=I{f(x)=y} như accuracy, còn proof pairwise trong `supplementary.tex:95` dùng ℓ(B)−ℓ(A), ngược dấu với Δ=Acc(A)−Acc(B). Chọn xuyên suốt một quy ước: correctness utility A−B, hoặc error loss B−A và Acc=1−Risk.
- `supplementary.tex:74` nói unrestricted completions luôn cho a_c=0, b_c=1. Điều này không đúng cho mọi predictor cố định, ví dụ constant predictor hoặc site-only lookup. Giữ [L,L+ω] là outer bound; thêm điều kiện attainability khi gọi là sharp identified set.
- Variation independence tự nó không đủ để khẳng định identified set là một **closed interval** trong một completion class tổng quát. Cần thêm tính lồi/connectedness và điều kiện đạt endpoints, hoặc phát biểu về infimum/supremum hay closure. Đồng bộ Proposition 1 và proof với corollary có điều kiện connectedness.
- Bỏ câu “competing models can independently diverge” tại `theory_revised.tex:73`: hai predictor được đánh giá trên cùng completion của X. Chính điều kiện sharpness cần xét sự tương thích chung này.
- Với một cặp A/B, Bonferroni α/(2|O|) cho các cell intervals là phù hợp dưới giả định đã nêu. Nếu muốn bảo đảm đồng thời cho toàn dominance graph gồm M mô hình, cần một family chung, chẳng hạn α/(M|O|) cho M×|O| accuracy intervals. Không chuyển bảo đảm pairwise thành bảo đảm toàn graph mà không điều chỉnh.

**P0-F — Tách support của quần thể, support của mẫu và dữ liệu reference bị che.**

`theory_revised.tex:11` định nghĩa O bằng P_SY(c)>0; Protocol 1 lại dùng n_c>0. Một cell chưa xuất hiện trong mẫu không tự chứng minh xác suất quần thể bằng 0. Ví dụ hai trials thiếu cell tại ρ=0.9 chính là sampling zeros dù DGP có positive support.

Cần định nghĩa riêng O_P và O_n. Với TCGA, nếu giữ cell means thực nghiệm cố định rồi hoàn thiện các cell vắng, hãy gọi rõ đây là **empirical-reference completion envelope**, không phải population confidence interval. Với PathoROB, reference universe hữu hạn đã biết và outcomes bị che là một thiết kế khác; cần định nghĩa estimand hữu hạn của nó.

Phần OOF đã làm đúng một bước quan trọng khi tách registry ω=0.500 và fold-mixture ω=0.628; nên giữ và giải thích ngắn gọn vì sao đây là câu hỏi về các predictor f_k khác nhau. Không diễn giải ω=0.628 như structural missing mass của toàn registry.

**P0-G — Hình acquisition dùng đại lượng khác công thức được viện dẫn.**

`make_budgeted_audit_figure.py:50` vẽ `mean_primary_width`: độ rộng finite-reference **single-model** từ `revision_v5/run_e8_multimask.py:140`:

\[
W_b^{\rm single}=\sum_cQ(c)\left(1-\frac{m_c(b)}{N_c}\right),
\]

trong đó N_c là số slide reference của cell và m_c là số slide đã reveal. Độ rộng này vẫn dương khi một cell mới chỉ được reveal một phần. Nó không đồng nhất với missing-cell mass ω_b.

Ví dụ thật: k=5, primary target, missing-first tại b=10 có mean missing-cell mass **0**, nhưng width vẫn **0.113392**. Tại b=0 hình bắt đầu ở 0.5, trong khi pairwise 2ω là 1.0. Vì vậy `paper.tex:235` không thể giải thích đường cong hiện tại chỉ bằng pairwise width=2ω.

Cách sửa: nêu công thức finite-reference này, định nghĩa đơn vị slide/patch và gọi đúng tên trục; nếu dùng pairwise width, tạo lại từ paired outcomes hoặc trình bày rõ outer width 2W_single dưới completion không ràng buộc. Phân biệt che toàn cell trong ranking audit với reveal cả slide trong acquisition audit.

Missing-first đạt AUWBC nhỏ nhất ở 16/16 điều kiện, nhưng chỉ **12/16 là nhỏ nhất duy nhất**, 4 điều kiện hòa (`results/revision_v6/e8_policy_tie_summary.json`). Tại k=5 và b=10, uniform-cell có width 0.110083, thấp hơn missing-first 0.113392. Do đó viết “lowest mean AUWBC over the tested horizon”, tránh “fastest” nếu người đọc có thể hiểu là tốt hơn ở mọi budget.

Nên gọi đây là **retrospective reveal experiment on a fixed candidate pool**. Nó minh họa hướng thu thập dữ liệu, chưa phải xác nhận hiệu quả của prospective clinical acquisition. Hình (b) hiện hardcode các tỷ lệ; nên sinh trực tiếp từ CSV masking để tránh lệch ở lần sửa sau.

**P0-H — Cam kết tái lập chưa khớp với bản phát hành được dẫn.**

`paper.tex:253` dẫn repository tại commit `055cbd8e`. Kiểm tra git tree cho thấy commit này **không chứa `soict_siteconfound/`, `run_audit.py` hoặc `environment.yml`**. Các file này đang có ở working tree nhưng chưa thuộc commit được dẫn. Phản biện checkout commit đó sẽ không chạy được lệnh trong paper.

`run_audit.py --all` tái dựng một số bảng/hình từ artifact và chạy tests; nó không chạy lại toàn bộ training hoặc Phase 2A. `environment.yml` cũng thiếu ít nhất scikit-learn và h5py mà các module/tests của workflow cần. Cần phân biệt rõ artifact reproduction với end-to-end experiment reproduction.

Model card `revision_v3/MODEL_CARDS.md` đã ghi mismatch hash của training-time `IMM.py` và thiếu checkpoint hash UNI2-h. Phụ lục nên giữ mức minh bạch tương ứng, thay vì tạo cảm giác mọi chi tiết huấn luyện đều đã xác minh. Hai MIL là hai biến thể cùng backbone, không phải hai họ phương pháp độc lập.

Trước khi nộp: chuẩn bị một release thật gồm mã, manifest, artifact được phép chia sẻ, environment đã kiểm tra và hướng dẫn download; chạy thử từ checkout sạch rồi mới cập nhật commit trong paper. Không cần phát hành dữ liệu bị hạn chế để hứa tái lập đầy đủ: có thể công bố rõ phạm vi audit từ frozen predictions.

**3. Những sửa đổi làm bài thuyết phục hơn**

**P1-A — Cho thấy khi nào CABV ra quyết định hữu ích.** Cả TCGA và 427 masks PathoROB đều cho Unresolved, nên câu hỏi phản biện dễ đặt là: “Tại sao không luôn abstain?” Cần một panel resolution–error–budget, không chỉ error hoặc width. Bao gồm always-abstain, pooled, observed-support standardized, support-only và confidence-aware khi giả định cho phép. Báo quyết định, containment, sign/margin violations và chi phí abstention cùng nhau.

Thí nghiệm bổ sung có giá trị nhất là trên reference đã có: giữ Q và margin cố định, reveal dần dữ liệu và đo budget đầu tiên đủ chứng nhận winner, hoặc xem các mức missing mass nhỏ đã định trước. Không chọn riêng mask/target sau khi thấy chúng tạo lợi thế. Nếu phần lớn điều kiện vẫn không quyết định được, đó là kết quả cần báo và là lý do thu hẹp lời hứa của phương pháp.

427 masks tái sử dụng cùng 28 slides; 30 seeds acquisition mô tả độ ngẫu nhiên của policy trên collection đó. Chúng không phải 427 cohort độc lập hoặc 30 lần xác nhận trên bệnh viện mới. Ghi giới hạn này cạnh các kết quả tổng hợp; không lấy 5,459 patches làm các đơn vị độc lập cho suy luận quần thể.

**P1-B — Trình bày kết quả Phase 2A bất lợi đầy đủ.** `PHASE2A_RESULTS.md` và artifact cho thấy không có strict improvement trước fixed-threshold family trên grid đã đánh giá; hindsight-selected threshold có regret thấp hơn trong cả 36 blocks. Main nên nêu trực tiếp phạm vi này. Đồng thời báo finite-sample plug-in containment **0.9969**, khác oracle 1.000. Điều này làm rõ vì sao tầng sampling là cần thiết.

Ưu tiên một bảng hoặc hình từ kết quả đã có hơn việc chạy thêm grid lớn. Không gọi 84.3% là tỷ lệ chung không có mẫu số; ghi đây là macro-average trên heterogeneous-ω blocks có oracle gap vượt margin và metric xác định.

**P1-C — Làm rõ Q và độ phân giải site có ý nghĩa gì.** Uniform site×label risk là một trung bình chuẩn hóa; nó không tự kiểm tra tính bất biến performance giữa bệnh viện. Thay câu tại `theory_revised.tex:13` bằng mô tả đúng đại lượng này. D0 raw TSS là administrative proxy; label-purity không tự chứng minh mô hình đã học hospital shortcut. Probe và seen/unseen gap là bằng chứng về thông tin site và mối liên hệ với hiệu năng, chưa phải bằng chứng nhân quả về cơ chế.

Nên đưa D1 institution-name mapping gần kết quả chính: Lung có 41 D1 domains, registry ω≈0.171 và OOF ω≈0.383, vẫn Unresolved. Đây là đối chứng quan trọng trước câu hỏi “kết luận chỉ do mã TSS được chia theo disease project?”. Ghi rõ mapping D1 cũng chưa xác minh scanner/acquisition process; gộp domain thay đổi estimand và không tạo thêm dữ liệu cho các raw cells bị thiếu.

Một sensitivity target có diễn giải thực tế, được chọn trước khi đánh giá, hữu ích hơn danh sách conceptual targets chưa chạy. Nếu không đủ thời gian, rút phần conceptual xuống phụ lục và giải thích giới hạn ngay cạnh uniform target.

**P1-D — Tăng minh bạch thay vì tăng số model bằng mọi giá.** Có thể giữ hai MIL cùng backbone làm audited objects, và ghi đúng như vậy. Nếu có thời gian và frozen predictions sẵn, thêm một phương pháp phổ biến như ABMIL/CLAM trên cùng features/splits sẽ tăng độ bao quát. Ưu tiên thấp hơn P0 và thí nghiệm resolution. Không cần triển khai một pipeline foundation model mới chỉ để thêm tên vào bảng trước hạn nộp.

**P1-E — Sửa cách kể chuyện và những chỗ quá mạnh.**

- Pooled accuracy vẫn là metric hợp lệ cho observed mixture; nó không nhất thiết trả lời target Q. “Observed-support standardized” sau masking thường là Q được renormalize trên phần còn lại. Giải thích estimand mismatch thay cho kết luận mọi pooled/standardized metric đều “break down”.
- “Complete support deficiency” tại ecosystem audit dễ hiểu là không có support nào; thay bằng tỷ lệ missing target mass và số domain thiếu within-site contrast cụ thể.
- Kết quả site probe hiện có 0.9154 và 0.9006 trong `site_probe_summary.json`, tương ứng các tập con 15 và 16 sites. Main ghi 0.91–0.92 chưa phản ánh giá trị thấp; dùng 0.90–0.92 và mô tả site inclusion criterion.
- Patho-Bench: nói các release/split đã audit không chứa trường acquisition-site cần thiết, kèm revision đã kiểm tra. Đừng suy ra mọi dataset của họ không thể có thông tin site ở nguồn khác.
- Occupancy≥5 là diagnostic hữu ích trong stress test này; không biến thành bảo đảm chung rằng site metadata sai vẫn được phát hiện.

**4. Bố cục đề xuất trong giới hạn 12 trang**

Hiện bài dành khoảng bảy trang đầu cho mở bài, related work, lý thuyết và certificate; kết quả thực nghiệm bắt đầu trang 8. Intro kéo sang trang 3, trong khi bảng/hình kết quả dùng chữ khá nhỏ. Với độc giả SOICT, nên đưa vấn đề và kết quả thực tế đến sớm hơn.

| Thành phần | Ngân sách gợi ý |
|---|---:|
| Title, abstract, introduction | 1.5 trang |
| Related work | 0.75 trang |
| Target, assumptions, bounds và protocol | 2.5 trang |
| Experimental setup | 0.75 trang |
| Results: simulation, D0/D1, masked comparison/acquisition | 4.5 trang |
| Discussion, limitations, reproducibility, conclusion | 1.5 trang |

Rút running example còn khoảng một đoạn và một biểu thức; đưa proof dài, derivation của CP và chi tiết model cards vào phụ lục. Giữ các giả định cốt lõi trong main để bài vẫn hiểu được độc lập. Không giả định hội nghị chắc chắn nhận supplementary upload: trang submission đã kiểm tra chưa xác nhận chính sách đó.

Hình overview hiện đặt TARGET sau UNCERTAINTY INTERVAL, trái với việc Q phải được khai báo trước. Nên vẽ Q và registry/predictions như inputs; outputs là support mass, envelope, decision, rồi mới có vòng acquire–update. Hình phương pháp nên thể hiện rõ certificate không cần pixels, còn prediction evaluation là module khác.

Hình kết quả nên có (a) resolution/contradiction cùng mẫu số, (b) acquisition theo budget với định nghĩa width. Tăng cỡ chữ bằng cách bỏ thông tin ít giá trị và dùng thêm chiều rộng; tránh thu nhỏ toàn bộ bảng để giữ mọi hàng conceptual. Loại đường dẫn nội bộ như `tables/tab_simulation_comparison.tex` khỏi prose, thay bằng Table/Figure/Supplement reference.

**5. Câu chữ thay thế có thể sử dụng**

Thông điệp chính đề xuất:

> Patient-disjoint evaluation addresses patient leakage, but it may leave a declared site–label target unsupported. CABV reports this support deficit and returns conservative comparison certificates, distinguishing failure to certify a ranking from statistical evidence of equivalence.

Đoạn kết quả PathoROB:

> Across 427 masks of a fixed PathoROB-Camelyon reference collection, CABV certifies no pairwise ordering. Observed-support standardized rankings contradict the complete-reference ordering in 21.0% of the 252 five-cell masks. These results expose a trade-off between ranking resolution and protection against unsupported extrapolation; they do not establish improved model-selection utility over always abstaining.

Đoạn Phase 2A:

> Across nine oracle and 27 finite-sample heterogeneous-support blocks, the support-only rule makes no observed sign or margin violations. Oracle containment is 1.000 by construction, whereas finite-sample plug-in containment is 0.9969. The rule abstains on a macro-average of 84.3% of comparisons with an oracle gap above the declared margin, and does not improve the pre-specified regret objective over the hindsight-selected fixed-threshold baseline.

Sau khi chốt estimand và mẫu số trong bảng sinh tự động, cần đọc lại các đoạn này một lần nữa để bảo đảm cách tổng hợp đúng với phiên bản artifact cuối.

**6. Kế hoạch ưu tiên đến hạn nộp**

Ngày 15–16/09: giải quyết P0-A đến P0-H; tái tạo phụ lục và bảng từ artifact; thống nhất loss/accuracy, completion class, target và đơn vị đánh giá. Chỉ tiếp tục mở rộng thực nghiệm sau khi số liệu có một nguồn nhất quán.

Ngày 17–18/09: tạo bảng/figure resolution–error–budget từ kết quả sẵn có; bổ sung thí nghiệm reveal nhỏ nếu cần để trả lời câu hỏi utility; viết lại abstract, contributions, discussion theo kết quả thật. Ưu tiên fixed-reference audit có thể hoàn tất và kiểm tra trong thời gian còn lại.

Ngày 19/09: chốt source release, kiểm tra từ checkout sạch, đồng bộ paper/supplement/ZIP, rà tiếng Anh và xem PDF ở kích thước đọc thực tế. Cập nhật `VALIDATION_REPORT.md` và `UNRESOLVED_ITEMS.md` vì hai tài liệu hiện còn thông tin cũ.

Ngày 20/09: dành thời gian dự phòng upload và kiểm tra bản tải lên. Xác nhận giờ/múi giờ đóng cổng trong EasyChair; trang web hiện chỉ cho ngày.

**7. Quy định SOICT và phạm vi đã kiểm tra**

Đã truy cập [trang chính SOICT 2026](https://soict.org/) và [Paper submission](https://soict.org/submission/paper-submission/) trong lần rà soát này. Website đang hiển thị abstract và full-paper deadline được gia hạn đến **20/09/2026**; tối đa **12 trang không tính references**; Springer CCIS/LNCS; single-blind có tên/affiliation; PDF không có số trang.

PDF hiện có 14 trang A4: nội dung kết thúc trang 12, references bắt đầu trang 13. Các trang đã xem không có số trang. Ba compliance tests qua. Track phù hợp nhất về nội dung hiện tại là **Applied AI, Big Data Analytics, and Data-Driven Applications**, nhất là evaluation/trustworthy AI trong healthcare. **AI Foundations, Foundation Models, and Generative AI** cũng đúng scope, nhưng đòi hỏi định vị đóng góp phương pháp đặc biệt rõ.

Lệnh kiểm tra đã chạy:

```bash
rtk proxy python -m pytest \
  soict_siteconfound/test_paper_pdf_compliance.py \
  soict_siteconfound/test_pairwise_bounds.py \
  soict_siteconfound/test_revision_v6_audits.py \
  -q -p no:cacheprovider
```

Kết quả: **33 passed**. Đây không phải lần xác nhận lại “493/493” trong báo cáo cũ. Tests qua không xác nhận các số viết trực tiếp trong phụ lục.

Các source/PDF chính được so sánh trong ZIP hiện khớp với bản manuscript đang đọc. Tuy nhiên, `VALIDATION_REPORT.md` trỏ đến `results/revision_v6/phase2a_summary.csv` và `tables/tab_v5_mask_performance.tex` không tồn tại, còn đường dẫn `results/simulation/headline.json` chứa một grid khác với grid ρ trong main. Vì vậy cần sửa lineage của báo cáo xác minh trước khi coi đó là bằng chứng submission-ready.

**Khuyến nghị cuối:** Chất lượng bản nộp sẽ tăng nhiều nhất nếu tác giả biến CABV thành một bài audit có kết luận chặt, số liệu thống nhất và trường hợp sử dụng rõ. Sửa các điểm P0, công khai trade-off và cho người đọc thấy khi nào certificate thay đổi quyết định sẽ có ích hơn việc thêm nhiều thí nghiệm nhưng để lại các mâu thuẫn hiện tại.
