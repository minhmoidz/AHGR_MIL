# W8Yi Suite — 4-Paper Track (MICCAI Workshop)

> **Track độc lập, KHÔNG dính HIER-MIL.** Đây là một dự án song song khai thác dataset
> `W8Yi/tcga-wsi-uni2h-features` (UNI2-h features + `coords` + QC overlays cho 33 project TCGA).
> HIER-MIL (TMI flagship) chạy riêng trên `main`, không import/không phụ thuộc thư mục này.
>
> 👉 **Agent triển khai: đọc [`START_HERE.md`](START_HERE.md) TRƯỚC.**
> **Thứ tự chạy: TẦNG-0 → P1 → P3 → P4 → P2** (số "P" là ID theo trục, KHÔNG phải thứ tự chạy).

## Mục tiêu
4 paper chất lượng, mỗi paper **đóng góp rõ ràng**, đủ chuẩn nộp **MICCAI workshop**
(COMPAYL, MILLanD, GRAIL, DART/DALI, MOVI). Tất cả **feature-only** — không cần raw WSI,
không cần ghép dữ liệu lâm sàng ngoài → rủi ro thấp, khả thi.

## 4 paper (xem `docs/SUITE_PLAN.md` để biết vì sao chọn 4 cái này)

| ID | Paper | Trục đóng góp | USP W8Yi khai thác | Doc |
|----|-------|---------------|--------------------|-----|
| **P1** | Token Economy — bao nhiêu tile là đủ? | Hiệu năng/efficiency | **All tiles** (full coverage) | [P1](docs/P1_token_economy.md) |
| **P2** | Pan-cancer Hierarchical + Open-set | Độ chính xác + từ chối OOD | 33-project scale | [P2](docs/P2_pancancer_openset.md) |
| **P3** | Leave-One-Site-Out (TSS) DG benchmark | Robustness/độ bền | Barcode → TSS, scale | [P3](docs/P3_domain_generalization.md) |
| **P4** | Region-Prototype Retrieval + Atlas | Diễn giải/interpretability | `coords` + QC overlays | [P4](docs/P4_prototype_retrieval.md) |

## Ranh giới với HIER-MIL
- Branch riêng: `w8yi-suite`.
- Mọi tool dùng chung (`stat_compare`, leakage checker, eval) được **copy vào `common/`**, KHÔNG import từ repo HIER-MIL.
- Docs riêng trong thư mục này, không ghi vào `docs/HIER_MIL_*`.

## Cấu trúc
```
w8yi_suite/
├── START_HERE.md       # ★ điểm vào cho agent — đọc đầu tiên
├── README.md
├── docs/
│   ├── SUITE_PLAN.md           # vì sao 4 bài + hạ tầng tầng-0 + chuẩn chất lượng
│   ├── NOVELTY_VERDICTS.md     # ★ framing CHỐT từng bài (sau 2 vòng anti-scoop)
│   ├── EXECUTION_ROADMAP.md    # master tracker + luật phase-gate
│   ├── DEEP_RESEARCH_BRIEFS.md / _v2.md   # brief đã dùng để research
│   ├── P1_..P4_*.md            # thiết kế chi tiết từng bài
│   └── research_inputs/        # báo cáo deep-research gốc (provenance)
├── common/             # hạ tầng dùng chung (build 1 lần — chưa có code)
│   ├── manifest/       # crawl H5, parse barcode (case/TSS/sample_type)
│   ├── splits/         # patient-level k-fold + leave-one-TSS-out
│   ├── eval/           # AUROC/AUPRC/ECE/Brier + bootstrap/DeLong
│   └── baselines/      # CLAM / TransMIL / ABMIL (+ retrieval baselines cho P4)
├── p1_token_economy/   + CHECKLIST.md   (chạy #1)
├── p3_domain_generalization/ + CHECKLIST.md  (chạy #2)
├── p4_prototype_retrieval/   + CHECKLIST.md  (chạy #3)
└── p2_pancancer_openset/     + CHECKLIST.md  (chạy #4, ứng viên BỎ nếu căng)
```
