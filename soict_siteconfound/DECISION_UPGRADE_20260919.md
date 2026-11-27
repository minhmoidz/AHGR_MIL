**Nâng cấp sau bản cuối — phân tích chứng nhận theo ngân sách**

Đã bổ sung một phân tích có giá trị trực tiếp cho câu hỏi sử dụng CABV: khi nào dữ liệu mới giúp chứng nhận thứ hạng, thay vì chỉ thu hẹp cận?

Phạm vi: replay bốn policy E8 từ lịch sử chọn slide đã lưu; thêm mass-greedy dùng riêng trọng số metadata. Giữ nguyên target chính, 427 masks, 30 seeds, margin 0.01 và budget 10 slide. Tổng cộng 64,050 trajectories. Đây là mở rộng hồi cứu mang tính khám phá; không chạy lại huấn luyện và không gọi là preregistered.

Kết quả tại nhóm thiếu 5 cells:

| Policy | AUWBC | Chứng nhận được trong budget 10 |
|---|---:|---:|
| Mass-greedy | 0.2486 | 18.8% |
| Missing-first | 0.2847 | 13.2% |
| Uniform-cell | 0.2898 | 14.7% |
| Target-weighted | 0.3110 | 13.5% |
| Uniform-slide | 0.3192 | 11.1% |

Mỗi tỷ lệ tính trên 252 masks × 30 seeds. Mọi chứng nhận của mass-greedy trong nhóm này xuất hiện khi vẫn còn reference mass chưa reveal. Có 81.2% lượt mass-greedy chưa chứng nhận được ở budget 10, được ghi là censored thay vì gán thời gian thành công bằng 10.

Đã thêm mệnh đề: khi giá mỗi slide bằng nhau và trọng số target cố định, chọn slide theo trọng số giảm dần tối thiểu hóa độ rộng ở mọi budget và AUWBC. Đây là đối chứng tối ưu về width, không phải tuyên bố tối ưu thời điểm chứng nhận hay utility lâm sàng. Các cận paired hữu hạn lồng nhau theo budget; chứng nhận có thể được giữ khi dừng tại thời điểm đầu tiên vượt margin.

Kiểm tra: đối chiếu đúng toàn bộ đường cong width cũ; kiểm tra containment và tính lồng nhau tại mọi bước; tái tạo toàn bộ lựa chọn mass-greedy chỉ từ metadata; kiểm tra greedy bằng vét cạn trên bài toán nhỏ; 33 tests liên quan qua. Tính đúng trên một fixed reference không phải bằng chứng khái quát hóa sang cohort mới.

Đã cập nhật abstract, đóng góp, mục acquisition, một bảng chính, hình certification–budget và phụ lục có phân tích censoring. Bản chính giữ 12 trang nội dung + 2 trang references; phụ lục 7 trang. Bản trước nâng cấp nằm ở `snapshots/pre_decision_extension_20260919/`.

Tái lập phần mới:

```bash
python soict_siteconfound/decision_extension.py
python soict_siteconfound/finalize_submission.py
```

Gói tái lập chứa các input đã chuẩn bị, không cần raw images hay model checkpoints. Chỉ tùy chọn `--prepare` mới cần các parquet và lịch sử E8 gốc trong workspace. Các file PDF/ZIP cuối cùng ở thư mục gốc được cập nhật cùng phiên bản này.
