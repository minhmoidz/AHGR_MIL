# E — Vá lỗ hổng nhãn mode và chốt bảng thang ba bậc

Ngày: 2026-08-06 | seed=42 | TCGA-Lung | env gmmamba

---

## E1 — MODE_RULES

### E1.1 — Trước khi sửa (đã paste)
Bộ luật cũ chứa **nhiều luật dựa trên đường dẫn** (`"p6_lung" in p`, `"abl2_nowarmup" in p`, `"smoke_test"`, đủ loại `ablN_*`) và `graph` xuất hiện cả ở nhánh `hier` lẫn `UNRESOLVED`. Đỉnh điểm nguy cơ: `("hier", ... _gg(c)==0.0 and "p6_lung" in p)` — chính là cái làm **p6_lung → hier** dù thực chất là `hier_ahgr_untrained` (γ=0.0, LS=0.05). Xem mục E1.1 file code cũ trong câu này.

### E1.2 — Bộ luật mới (đúng thứ tự, bỏ mọi luật đường dẫn)
```python
MODE_RULES = [
    ("hier_identity",       lambda c: _ier(c) and _ahgr(c) and _truthy(_f(c, "ahgr_identity"))),
    ("uniform_ctrl",        lambda c: _ctrl(c) == "uniform"),
    ("random_ctrl",         lambda c: _truthy(_f(c, "use_random_routing"))),
    ("ACMIL",    lambda c: "acmil"    in _arch(c).lower()),
    ("TransMIL", lambda c: "transmil" in _arch(c).lower()),
    ("DSMIL",    lambda c: "dsmil"    in _arch(c).lower()),
    ("hier_ahgr_untrained", lambda c: _ier(c) and _ahgr(c) and _gg(c) == 0.0),
    ("hier",                lambda c: _ier(c) and _ahgr(c) and _gg(c) >  0.0),
    ("ier",                 lambda c: _ier(c) and not _ahgr(c)),
    ("ahgr_untrained",      lambda c: _ahgr(c) and not _ier(c) and _gg(c) == 0.0),
    ("ahgr",                lambda c: _ahgr(c) and not _ier(c) and _gg(c) >  0.0),
    ("baseline",            lambda c: not _ier(c) and not _ahgr(c)),
]
```
- `resolve_mode()` đã đổi sang gọi `pred(cfg)` (lambda 1 tham số).
- **0 luật nào dựa trên đường dẫn còn lại** (xác minh bằng regex).
- `_flag(c, "n","ahgr_identity")` dùng `_truthy` + `_f`.

### E1.3 — Lớp phòng vệ label_smoothing
Trong `do_emit`, sau khi resolve mode:
```python
for r in runs:
    ls = _num(_f(r["cfg"], "label_smoothing"), 0.0)
    if ls != 0.0:
        r["mode"] = f"{r['mode']}_ls{str(ls).replace('.', '')}"
```
→ 2 run khác LS luôn ra tên file khác nhau (`hier` vs `hier_ls005`).

### E1.4 — Kết quả 3 lệnh + điều kiện đạt
```
pred_p6_v2       : TCGA-Lung_baseline_42
                   TCGA-Lung_hier_ahgr_untrained_ls005_123
                   TCGA-Lung_hier_ahgr_untrained_ls005_42
                   TCGA-Lung_hier_ahgr_untrained_ls005_456
pred_canonical_v2: TCGA-Lung_hier_42, TCGA-Lung_hier_identity_42, TCGA-Lung_ier_42
pred_esca_v2     : TCGA-ESCA_baseline_42, TCGA-ESCA_hier_42, TCGA-ESCA_ier_42
```

| Điều kiện nghiệm thu | Kết quả |
|---|---|
| p6 → `hier_ahgr_untrained_ls005` (3 seed), không `hier` | ✅ |
| canonical → `hier, ier, hier_identity`, không hậu tố `_ls` | ✅ |
| esca → `baseline, ier, hier` (abl2_nowarmup γ=0.01) | ✅ |

**⚠️ ESCA abl2_nowarmup vẫn ra `hier` sau khi bỏ luật đường dẫn** (γ=0.01 → config đủ để phân loại). Không cần xử lý khác.

### E1 collateral — 2 run "lạ" đã chặn pipeline, đã xử lý bằng archive-mv
- `results/canonical/TCGA-Lung/{ACMIL,DSMIL}_seed42_fold0`: **không có** `model/arch/method` trong config → dưới bộ luật mới (không fallback đường dẫn) cả 2 đều ra `baseline` và tự gây collision. Chúng *không* thuộc suite canonical (hier/ier/hier_identity), **untracked bởi git**, không xác minh được chủ. → **`mv` sang `results/_archive_foreign_baselines/`** (không rm; nằm trong chuẩn `_archive_` dự án).
- `results/p5_esca/TCGA-ESCA/smoke_test`: run thử cũ, cùng config với `abl2_nowarmup_fold0` (γ=0.01) → collision; **`mv` sang `_archive_foreign_baselines/`**.
- → **ĐP3 đã xử lý** (ghi nhận "lạ, chủ sở hữu chưa rõ"), không ghi đè/xoá gì.

---

## E2 — Baseline cùng tập test (điều kiện nghiệm thu)

`06_brier` + `02_metrics` (analysis_ladder):

| mode | uncertainty | n_patients | n_slides |
|---|---|---|---|
| baseline | 0.2499 | 946 | 1043 |
| ier | 0.2499 | 946 | 1043 |
| hier | 0.2499 | 946 | 1043 |
| hier_identity | 0.2480 | 190 | 215 ⚠️ 1 fold |

**baseline/ier/hier cùng `uncertainty=0.2499` và `n_patients=946`** → cùng một test set. ✅
`hier_identity` lệch (215/1 fold) → **PARTIAL**, xem E5.

---

## E3 — SUMMARY.md tự khai nguồn

`write_summary()` đã thay header và dòng mục 7. 10 dòng đầu `SUMMARY.md` mới:
```
# SUMMARY — phân tích thống kê HIER-MIL

- **pred_dir**: `diagnostics/data/pred_ladder`
- **out_dir**: `diagnostics/analysis_ladder`
- **required_modes**: `baseline,ier,hier`
- **margin_auroc**: 0.02 | n_boot: 500
- **sinh luc**: 2026-08-06 03:00:56
- **runs**: 16 | dataset: ['TCGA-Lung']
- **modes**: ['baseline', 'hier', 'hier_identity', 'ier']
- **so fold moi mode**: {('TCGA-Lung', 'baseline'): 5, ('TCGA-Lung', 'hier'): 5, ('TCGA-Lung', 'hier_identity'): 1, ('TCGA-Lung', 'ier'): 5}
```
Dòng mục 7: `label_smoothing của các run trong phân tích này: **0.0**. Nếu có nhiều hơn một giá trị, KHÔNG so sánh calibration giữa chúng.` (thay text boilerplate cũ "label_smoothing=0.05" là D4 còn nợ).

---

## E4 — Bảng thang ba bậc (946 bệnh nhân, thang đo AUROC)

Từ `04_paired_bootstrap` / `05_tost` (margin AUROC=0.02, n_boot=500):

| Cặp | delta_point | ci_low | ci_high | p_two_sided | p_holm | equivalent | min_detectable_margin | underpowered |
|---|---|---|---|---|---|---|---|---|
| baseline↔hier | +0.0028 | −0.0090 | +0.0151 | 0.676 | 1.0 | ✅ | 0.0132 | ❌ |
| baseline↔ier | +0.0050 | −0.0102 | +0.0197 | 0.508 | 1.0 | ✅ | 0.0172 | ❌ |
| hier↔ier | +0.0022 | −0.0109 | +0.0144 | 0.784 | 1.0 | ✅ | 0.0131 | ❌ |

→ **Cả 3 cặp tương đương** (CI 90% đều nằm trong ±0.02), **không cặp nào underpowered**, không cặp nào khác biệt sau Holm. **Bảng thang là: baseline ≡ ier ≡ hier** trên 946 lá.

### Sensitivity margin (n_boot=2000, chỉ AUROC, required_modes=baseline,ier,hier):

| margin | số cặp equivalent | số cặp underpowered |
|---|---|---|
| 0.015 | 2/3 | 1/3 (baseline~ier) |
| 0.020 | 3/3 | 0/3 |
| 0.030 | 3/3 | 0/3 |

Diễn giải: kết luận "tương đương" bền vững cho M≥0.02. `baseline~ier` underpowered ở M=0.015 vì `min_detectable_margin=0.0172` > 0.015 — không thể bác bỏ cũng không thể kết luận ở ngưỡng 1.5pp.

---

## E5 — Đánh dấu `hier_identity` PARTIAL

- `02_metrics_pooled.csv` có dòng `hier_identity`: n_slides=215, n_patients=190, **1/5 fold** (fold0). KHÔNG so được với 3 mode kia (1043/946).
- Mọi cặp có `hier_identity` trong `04_paired_bootstrap` chạy trên **215** slide:
  `baseline↔identity (n=215, p=0.908)`, `hier↔identity (n=215, p=0.204)`, `identity↔ier (n=215, p=0.100)` — all `p_holm=1.0`, **không dùng để kết luận**.
- Trong báo cáo này: dòng `hier_identity` ở E2 được in đậm ⚠️ 1 fold và không tham gia khung thang ba bậc.

---

## Trạng thái D1/D2/D3/D5

| Mục | Trạng thái | Ghi chú |
|---|---|---|
| **D1** phân vị w | ⚠️ CHƯA | C1 (`dump_routing_stats.py`) đã đo `w_std` / `w_ratio_max_min` / `H_std` per-fold trên 5 fold hier — phủ một phần. Chưa có bảng phân vị `w` dạng percentile chính thức. |
| **D2** dose-response | ⚠️ CHƯA | Không có script/artifact dose-response. |
| **D3** ACMIL/DSMIL lạ | ✅ **LÀM** | Đã archive-mv sang `results/_archive_foreign_baselines/`; chủ sở hữu chưa xác định (untracked). |
| **D5** script counterfactual | ⚠️ CHƯA | Không có script counterfactual. |

## Trạng thái P1 + ETA

- IER Lung ×5 xong (0.9430±0.019); HIER ×5 xong (0.9376±0.030).
- `hier_identity` Lung: fold0 xong (0.9428), **fold1 RUNNING (ep≈2)**, fold 2–4 + ESCA ×5 chờ (tmux `p1resume`, MAX_JOBS=1). ETA toàn P1 ~09–10/08.
- Không đụng job đang chạy.

---

## Tự kiểm tra
- [x] `pred_p6_v2` ra `hier_ahgr_untrained_ls005`, không phải `hier`
- [x] ESCA `abl_2_nowarmup` vẫn ra `hier`
- [x] MODE_RULES không còn luật nào dựa trên đường dẫn (0)
- [x] baseline cùng `uncertainty` và `n_patients` với ier/hier (0.2499 / 946)
- [x] SUMMARY.md mới có dòng `pred_dir` ở đầu
- [x] `hier_identity` đánh dấu PARTIAL (E5 + E2 ⚠️)
- [x] Không đụng job đang chạy (chỉ mv các thư mục lạ chưa được track)