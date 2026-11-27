**Bản cuối cho SOICT — hoàn tất 20/09/2026**

Tên bài: **Support-Aware Model Comparison in Multi-Site Pathology Benchmarks**.

Đã biên tập nội dung chính và phụ lục để làm rõ câu hỏi, giả định, kết quả và giới hạn. Giữ tên tác giả và affiliation hiện có.

- Phân biệt target với observed mixture, sample support với population support; thống nhất correctness utility, chiều so sánh, điều kiện sharpness và ý nghĩa của Unresolved.
- Sửa bảng, seed và mô tả provenance theo artifact; trình bày cả tỷ lệ quyết định, đảo thứ hạng và chi phí abstention.
- Bổ sung phân tích hồi cứu về chứng nhận thứ hạng theo ngân sách: 64,050 trajectories, năm policy; tại nhóm thiếu 5 cells, mass-greedy chứng nhận 18.8% so với 13.2% của missing-first trong ngân sách 10 slide.
- Chứng minh mass-greedy tối thiểu hóa độ rộng tại mọi ngân sách khi chi phí slide bằng nhau và trọng số target cố định. Không suy rộng thành tối ưu thời gian chứng nhận hoặc hiệu quả lâm sàng.
- Bổ sung hình tỷ lệ chứng nhận theo ngân sách, bảng chính và bảng phụ lục có censoring. Xem `DECISION_UPGRADE_20260919.md` để biết phạm vi và giới hạn.

Các file xuất cùng phiên bản ở thư mục gốc:

- `soict2026_paper.pdf`: 14 trang, gồm 12 trang nội dung và 2 trang tài liệu tham khảo.
- `soict2026_supplementary.pdf`: 7 trang.
- `soict2026_overleaf_package.zip`: nguồn LaTeX và asset đang dùng; biên dịch `paper.tex` hoặc `supplementary.tex`.
- `soict2026_reproducibility.zip`: mã replay, input tổng hợp, script sinh bảng/hình và checksum.

Bản trước nâng cấp đã qua 200 tests; phần nâng cấp qua 33 tests liên quan. Số liệu replay trong thư mục độc lập khớp từng byte; bảng và manifest sinh lại khớp, hình sinh lại có nội dung hiển thị giống nhau. ZIP Overleaf đã được giải nén và biên dịch cả hai tài liệu: không có overfull box hoặc tham chiếu thiếu.

Không chạy lại training. Khoảng trống provenance của MIL/UNI2-h vẫn được nêu rõ trong phụ lục. Phân tích mới là exploratory, retrospective trên fixed reference; các mask/seed lặp lại không phải cohort độc lập.

Nguồn đang dùng: `manuscript/body_final.tex`, `theory_final.tex`, `abstract_revised.tex`, `supplementary_content.tex`. Các bản nháp cũ được giữ làm lịch sử và không đưa vào ZIP Overleaf.

Bản sao trước chỉnh sửa nằm ở `snapshots/pre_final_20260919/`; bản trước nâng cấp nằm ở `snapshots/pre_decision_extension_20260919/`. Chưa nộp bài hoặc phát hành lên dịch vụ bên ngoài.
