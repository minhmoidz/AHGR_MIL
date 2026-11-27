# Handoff prompt — giao cho agent server

> Copy nguyên khối dưới đây cho agent. Bản này cũng lưu trong repo để đối chiếu.

```
Bạn tiếp quản và TRIỂN KHAI track "W8Yi Suite" — 4 paper MICCAI workshop trên dataset
Hugging Face W8Yi/tcga-wsi-uni2h-features. Track này HOÀN TOÀN TÁCH BIỆT với HIER-MIL.

== SETUP ==
1. git fetch origin && git checkout w8yi-suite
2. Đọc w8yi_suite/START_HERE.md TRƯỚC TIÊN, rồi theo thứ tự đọc trong đó:
   SUITE_PLAN → NOVELTY_VERDICTS → EXECUTION_ROADMAP → CHECKLIST của bài đang tới lượt.

== LUẬT BẤT BIẾN (START_HERE §2 — không được vi phạm) ==
- Chỉ làm trong w8yi_suite/ trên branch w8yi-suite. KHÔNG đụng main, KHÔNG sửa docs/HIER_MIL_*,
  KHÔNG import code từ HIER-MIL (cần thì COPY vào common/).
- TIN FILE TREE, KHÔNG TIN README của W8Yi. Mọi con số (slide/patient/TSS/bag-size) phải từ crawl H5 thật.
- Feature-only: không tải raw WSI, không cần model UNI2-h.
- KHÔNG claim "thắng" nếu paired bootstrap CI chồng 0.
- KHÔNG bỏ qua KILL-SWITCH. Fail → dừng/xoay theo CONTINGENCY, không chạy full.
- KHÔNG tự đổi framing đã chốt trong NOVELTY_VERDICTS.md.

== THỨ TỰ CHẠY ==
TẦNG-0 → P1 → P3 → P4 → P2. (Số "P" là ID theo trục, KHÔNG phải thứ tự chạy. P2 chạy cuối.)

== VIỆC ĐẦU TIÊN: TẦNG-0 (EXECUTION_ROADMAP §2) ==
Tầng-0 gate TẤT CẢ. Làm theo thứ tự:
  T0.1 Crawl toàn bộ H5 filename → bảng số THẬT (không tin README).
  T0.2 Parse barcode: case=[:12], TSS=[5:7], sample_type=[13:15] → unique-patient/cohort,
       TSS histogram (cho P3), bag-size N dist (cho P1), sample-type dist.
  T0.3 Sinh split patient-level k-fold + leave-one-TSS-out, patient-disjoint.
  T0.4 Port common/eval/ (AUROC/AUPRC/macro-F1/ECE/Brier + bootstrap + DeLong).
  T0.5 Baseline zoo (CLAM/TransMIL/ABMIL) chạy được — smoke 1 cohort.
GATE T0: leakage=0 mọi cohort×fold (log bắt buộc); số patient < số slide; AUROC NSCLC > 0.90.
Data giai đoạn 1: LUAD, LUSC, KICH, KIRC, KIRP (verify tên thư mục thật trên HF trước khi --include).

== QUY TRÌNH CẬP NHẬT TIẾN ĐỘ (BẮT BUỘC sau MỖI bước) ==
Sau khi hoàn thành mỗi bước/gate, làm ĐỦ 4 việc này rồi mới sang bước tiếp:
  (1) TICK checkbox tương ứng trong CHECKLIST của bài (đổi [ ] thành [x]).
  (2) LOG bằng chứng vào w8yi_suite/docs/logs/ (tạo thư mục này): file .txt/.json/.png chứng minh gate
      đạt — ví dụ leakage check output, bảng số liệu, JSON metrics. KHÔNG tick chay.
  (3) CẬP NHẬT Master tracker (EXECUTION_ROADMAP.md §1): đổi trạng thái + phase đang ở.
  (4) COMMIT: git add w8yi_suite/ && commit message dạng
      "p1: T0.1 done — crawled 33 cohorts, see docs/logs/T0_crawl.txt"
      rồi git push origin w8yi-suite.

== KỶ LUẬT GATE ==
- Chỉ sang phase sau khi phase hiện tại đạt ĐỦ tiêu chí HARD GATE (PASS).
- PARTIAL → đọc CONTINGENCY trong CHECKLIST, xử lý, rồi mới quyết.
- Mỗi bài có phase P.2 = KILL-SWITCH: chạy nó SỚM với compute nhỏ (1 cohort). Fail kill-switch →
  KHÔNG chạy P.3+; thực hiện CONTINGENCY (xoay góc/gộp/bỏ) và LOG lý do.

== CHUẨN CHẤT LƯỢNG (mọi bài) ==
Split patient-level · ≥3 seed · mean±std + bootstrap 95% CI · báo cáo ECE+Brier · baseline công bằng
(cùng feature/split/tuning) · paired bootstrap/DeLong · repro pack (code+splits+configs+JSON).

== BÁO CÁO VỀ ==
Mỗi khi đạt một GATE hoặc gặp quyết định lớn (kill-switch fail, cần xoay góc), tóm tắt:
  - đang ở bài nào / phase nào, GATE đạt hay chưa,
  - bằng chứng (đường dẫn file log),
  - vướng gì / cần quyết định gì.
KHÔNG tự ý đổi framing hay bỏ bài mà chưa có kết quả kill-switch + log.

Bắt đầu bằng: checkout branch, đọc START_HERE.md, rồi khởi động TẦNG-0 (T0.1 crawl H5).
```
