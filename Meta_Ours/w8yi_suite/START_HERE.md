# START HERE — onboarding cho agent triển khai W8Yi Suite

> Đọc file này TRƯỚC TIÊN. Mất ~5 phút để nắm toàn bộ dự án + biết làm gì ngay.

## 1. Đây là gì
Track nghiên cứu độc lập: **4 paper MICCAI-workshop** khai thác dataset Hugging Face
`W8Yi/tcga-wsi-uni2h-features` (UNI2-h features 1536-D + `coords` + QC overlays, 33 project TCGA).
**Feature-only** — không raw WSI, không model UNI2-h, không dữ liệu lâm sàng ngoài.

## 2. ⚠️ LUẬT BẤT BIẾN (không được vi phạm)
- **TÁCH HẲN HIER-MIL.** Chỉ làm việc trong `w8yi_suite/`, trên branch `w8yi-suite`. KHÔNG đụng `main`,
  KHÔNG sửa `docs/HIER_MIL_*`, KHÔNG import code từ repo HIER-MIL (cần thì **copy** vào `common/`).
- **TIN FILE TREE, KHÔNG TIN README của W8Yi** (README mâu thuẫn nội bộ). Mọi con số slide/patient/TSS/bag-size
  phải lấy từ **crawl H5 thật**, không chép từ README/báo cáo.
- **Feature-only.** Không tải raw WSI, không cần UNI2-h model.
- **Không tuyên bố "thắng"** nếu paired bootstrap CI chồng 0.
- **Không bỏ qua KILL-SWITCH.** Fail kill-switch → dừng/xoay theo CONTINGENCY, KHÔNG chạy full.

## 3. Đọc theo thứ tự
1. `docs/SUITE_PLAN.md` — vì sao 4 bài, hạ tầng tầng-0, chuẩn chất lượng.
2. `docs/NOVELTY_VERDICTS.md` — ★ framing CHỐT từng bài (đã qua 2 vòng anti-scoop). **Đây là kim chỉ nam**:
   mỗi bài phải bán đúng góc này, KHÔNG bán góc đã bị scoop.
3. `docs/EXECUTION_ROADMAP.md` — master tracker + luật phase-gate + tầng-0.
4. `p{1,3,4,2}/CHECKLIST.md` — checklist thi hành từng bài (đọc bài đang tới lượt).
5. (tham khảo) `docs/P1_..P4_*.md` thiết kế chi tiết; `docs/research_inputs/` báo cáo deep-research gốc.

## 4. Thứ tự chạy (QUAN TRỌNG)
**TẦNG-0 → P1 → P3 → P4 → P2.**
Số "P" là **ID theo trục đóng góp, KHÔNG phải thứ tự chạy**. Thứ tự chạy là ưu tiên ở trên
(P2 pan-cancer chạy CUỐI, là ứng viên BỎ nếu lịch căng).

| Chạy | Thư mục | Bài | Kill-switch |
|---|---|---|---|
| #1 | `p1_token_economy/` | Token Economy | P1.2 |
| #2 | `p3_domain_generalization/` | LOSO-TSS DG | P3.2 |
| #3 | `p4_prototype_retrieval/` | Retrieval+Atlas | P4.2 |
| #4 | `p2_pancancer_openset/` | Pan-cancer Open-set | P2.2 |

## 5. VIỆC NGAY BÂY GIỜ: TẦNG-0 (mở khóa mọi bài)
Tầng-0 chưa làm. Nó gate TẤT CẢ. Các bước (chi tiết: `EXECUTION_ROADMAP.md §2`):
- `common/manifest/`: crawl H5 filename → parse barcode (`case=[:12]`, `TSS=[5:7]`, `sample_type=[13:15]`)
  → xuất unique-patient/cohort, **TSS histogram (cho P3)**, **bag-size N dist (cho P1)**, sample-type dist.
- `common/splits/`: sinh split patient-level k-fold + leave-one-TSS-out, **patient-disjoint**.
- `common/eval/`: port AUROC/AUPRC/macro-F1/ECE/Brier + bootstrap + DeLong (copy từ HIER-MIL `stat_compare.py`).
- `common/baselines/`: CLAM, TransMIL, ABMIL chạy được (smoke 1 cohort).
- **GATE T0**: leakage = 0 mọi cohort×fold (log bắt buộc), số patient < số slide, baseline AUROC NSCLC > 0.90.

Data tải giai đoạn 1 (đủ cho tầng-0 + P1): **LUAD, LUSC, KICH, KIRC, KIRP** (features). Xác minh tên thư mục
thật trên HF trước khi `--include`.

## 6. Kỷ luật thi hành (mỗi phase)
- Làm đúng phase hiện tại, đạt **HARD GATE** mới sang phase sau.
- Mọi GATE phải **log bằng chứng** vào `docs/logs/` (tạo thư mục này) hoặc JSON — không tick chay.
- Sau mỗi mốc: cập nhật **Master tracker** (`EXECUTION_ROADMAP.md §1`) + tick CHECKLIST.
- Chuẩn chất lượng (mọi bài): split patient-level · ≥3 seed · mean±std + bootstrap CI · ECE+Brier ·
  baseline công bằng · paired bootstrap/DeLong · repro pack (code+splits+configs+JSON).

## 7. Còn phải verify tay (ghi trong NOVELTY_VERDICTS §"kiểm tay")
arXiv ID nghi bịa (TC-SSA, Thiringer) · Howard et al. 2021 (related-work P3) · CFP workshop (chỉ DART đã xác nhận).

## 8. Khi bí / cần quyết định
Ghi rõ trạng thái phase + bằng chứng + chỗ vướng, KHÔNG tự ý đổi framing đã chốt ở NOVELTY_VERDICTS.
Quyết định lớn (xoay góc/bỏ bài) phải dựa trên kết quả kill-switch, log lại lý do.
