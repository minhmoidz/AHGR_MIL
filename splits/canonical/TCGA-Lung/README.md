# Canonical split — TCGA-Lung (LUAD vs LUSC)

FROZEN 2026-07-30. Không sửa. Mọi thay đổi phải tạo thư mục phiên bản mới
(`canonical_v2/`) và ghi lý do ở đây.

## Nguồn
Copy từ `Meta_Ours/w8yi_suite/common/splits/TCGA-Lung/`.
Checksums: xem `CHECKSUMS.md5`.

## Đặc tả
- 1043 WSI chẩn đoán, 946 bệnh nhân. Có 31 bệnh nhân multi-slide
  (12 có 2 slide; số slide tối đa/bệnh nhân là 10), tạo 97 slide dư so với
  ánh xạ 1:1. Không diễn giải nhầm "1043−946=97" thành 97 bệnh nhân có 2 slide.
- Class: 531 / 512 (prevalence 49%)
- 5-fold CV, phân tầng theo BỆNH NHÂN — không bệnh nhân nào xuất hiện ở
  hai split trong cùng một fold
- 5 test set rời nhau, hợp lại phủ toàn bộ 1043 slide
- Feature: UNI2-h (1536-D), patch 256 @20x, `data/TCGA-Lung/all_features/`
  — có sẵn cho toàn bộ 1043 slide

## Tại sao loại split 647-slide
Bộ 647 (`splits/TCGA-Lung/`) lọc bệnh nhân theo cách TƯƠNG QUAN VỚI NHÃN:
loại 242 slide class-0 so với 84 slide class-1, đẩy prevalence từ 49% lên 61%.
Mọi kết quả chạy trên bộ đó KHÔNG so sánh được với bộ canonical.
Các run cũ dùng bộ 647 được giữ ở `results/legacy_647/` chỉ để lưu vết.

## Quy tắc bắt buộc
1. Mọi run trỏ vào đây qua MỘT biến `SPLIT_DIR`. Không hardcode trong config.
2. Mọi run mới đặt `label_smoothing = 0.0`. LS làm sai lệch mọi so sánh
   calibration; nếu cần nghiên cứu LS thì làm thành một ablation riêng biệt.
3. Metric CHÍNH là mức bệnh nhân (gộp prediction của các slide cùng bệnh nhân).
   Slide-level là phụ. Mọi CI bootstrap theo bệnh nhân.
4. Prediction phải lưu đủ cột: slide_id, patient_id, y_true, prob, split.
