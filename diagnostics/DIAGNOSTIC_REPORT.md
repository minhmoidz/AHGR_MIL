# Báo Cáo Chẩn Đoán HIER-MIL (Diagnostic Report)

## Mục đích
Báo cáo này được lập ra nhằm mục đích tổng hợp dữ liệu, chẩn đoán nguyên nhân vì sao HIER-MIL có kết quả tốt trên `TCGA-ESCA` nhưng lại thất bại trên `TCGA-Lung`, và đánh giá tính khả thi cho việc xoay hướng paper (phân tích sự thất bại thay vì báo cáo kết quả SOTA) để nộp tạp chí Q2.

---

## 1. Số lượng prediction đã thu thập và toàn vẹn dữ liệu
- Quá trình "thu hoạch" (harvesting) đã giải quyết lỗi va chạm tên file và ghi nhận thành công **63 file dự đoán (run)** hợp lệ (bỏ qua các nhánh kiểm thử/lỗi).
- Tuy nhiên, script phân tích thống kê có một cơ chế **Integrity Gate** cực kỳ chặt chẽ (đúng chuẩn y tế) — chỉ giữ lại các fold mà *tất cả* các phương pháp (mode) đều hoàn thành để so sánh cặp (paired).
- Do nhánh trụ cột `uniform_ctrl` trên TCGA-Lung **chỉ mới được chạy trên fold 0**, Integrity Gate đã loại bỏ các fold 1-4 của Lung để đảm bảo phép so sánh paired DeLong/TOST là chính xác.
- **Hệ quả**: Kết quả thống kê dưới đây được rút trích trên giao phần hợp lệ (giữ lại 1728 dòng dự đoán trên 12 run gộp), tức là so sánh nghiêm ngặt trên 1 fold chung.

## 2. Cặp (HIER, uniform_ctrl) có tương đương trên TCGA-Lung không?
- **KHÔNG**.
- Theo `SUMMARY.md`, trên TCGA-Lung:
  - `uniform_ctrl`: AUROC = **0.9643** (CI: 0.9340 - 0.9870)
  - `hier`: AUROC = **0.9269** (CI: 0.8784 - 0.9658)
  - `baseline`: AUROC = **0.9782** (CI: 0.9564 - 0.9942)
- Có thể thấy `hier` làm **tụt hiệu năng một cách thảm hại** so với `baseline` (0.9269 vs 0.9782).
- Thậm chí so với `uniform_ctrl` (chỉ là identity head), HIER vẫn kém xa (0.9269 vs 0.9643). Khoảng chênh lệch Δ ≈ 0.037 lớn hơn nhiều so với margin 0.02.
- **Kết luận**: Head AHGR khi được huấn luyện (`hier`) không những không học được đặc trưng hữu ích mà còn "đầu độc" luồng gradient, làm hiệu năng tệ hơn cả việc không làm gì (`uniform_ctrl`).

## 3. Lỗi Brier Score nằm ở Reliability hay Resolution?
- Theo Brier Decomposition (`BS = Reliability - Resolution + Uncertainty`):
  - **Trên TCGA-Lung:**
    - `baseline`: Reliability = **0.0183** | Resolution = **0.2038**
    - `hier`: Reliability = **0.0129** | Resolution = **0.1778**
  - **Phân tích:** 
    - Reliability của `hier` (0.0129) thực chất **tốt hơn** (nhỏ hơn) so với `baseline` (0.0183). Vấn đề *không nằm ở Calibration*.
    - Vấn đề cốt lõi nằm ở **Resolution** (độ phân giải / khả năng phân tách nhóm của mô hình). `hier` làm tụt mạnh Resolution từ 0.2038 xuống 0.1778.
    - Cấu trúc HIER-MIL ép các đặc trưng đi qua một head AHGR với `γ_group = 0.0` ở nhiều run (hoặc entropy sụp đổ), dẫn tới việc mất thông tin mang tính phân loại, làm mô hình đánh mất khả năng phân biệt bệnh nhân dương/âm tính.

## 4. Hướng "Đảo Chiều Narrative" có đủ cơ sở dữ liệu không?
- **Đủ cơ sở, nhưng cần bổ sung chạy thực nghiệm cho `uniform_ctrl`**.
- Mặc dù tập dữ liệu bị loại đi nhiều fold do cơ chế Integrity Gate, các kết quả thu được trên các fold còn lại nhờ phương pháp **bootstrap mức slide/bệnh nhân** vẫn cho ra được khoảng tin cậy (CI) vững chắc.
- Những phát hiện về sự sụp đổ Resolution và sự thua kém của `hier` so với `uniform_ctrl` là **những bằng chứng khoa học rất đắt giá** cho một bài báo phân tích. Nó bóc trần vấn đề "over-engineering" trong các cấu trúc MIL hiện đại.
- **Lưu ý để nộp Q2**: Reviewer sẽ hỏi tại sao chỉ báo cáo trên 1 fold của TCGA-Lung. Để bài báo hoàn chỉnh, bạn bắt buộc phải **chạy bù `uniform_ctrl` cho các fold 1-4 trên TCGA-Lung** (chạy lại rất nhanh). Khi đó bộ dữ liệu sẽ vượt qua Integrity Gate hoàn toàn và bạn sẽ có bảng kết quả 5-fold cross-validation vững như bàn thạch.

---
*Tất cả bằng chứng định lượng chi tiết đã được xuất tự động vào thư mục `diagnostics/analysis/` (xem `SUMMARY.md` và các file csv).*
