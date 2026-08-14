# G — Logit recovery (G1→G5) & phát hiện blockers

> Ngày 06/08/2026. Bám theo plan G và audit `G_float32_tie_artifact.md`.
> Chạy G1/G2 trên GPU0 (chia sẻ với các job khác — forward mamba cần CUDA).

## Tóm tắt

- **G1 xong**: `dump_logits.py` tái lập forward best-model cho **46/46** run
  (canonical + p6_lung + p5_esca), xuất `logits + score + prob_1_f64`.
- **G2 xong — một nửa fail ngưỡng**: **26/46 run tái lập bit-exact**; **20/46 run
  (ESCA `hier` + p6 `hier_ahgr_untrained`) KHÔNG tái lập** do **drift code AHGR
  module** (submodule `Meta_Ours` đổi `AHGR_module.py` sau khi các run cũ được
  huấn luyện). Đúng như plan: run fail ngưỡ → **DỪNG, báo cáo**. Người dùng chọn
  **tiếp G4 trên tập con tái lập được**.
- **G3 xong**: `run_ours.py` lưu `logit_0/logit_1/score` (`float_format='%.17g'`).
- **G4 xong (subset)**: Lung baseline/hier/ier + ESCA baseline/ier. Phát hiện
  quan trọng: tie float32 **thu hẹp CI giả**; sau khi tie-free, **baseline≡hier
  vẫn giữ** nhưng baseline–ier / hier–ier trở thành **underpowered (không kết
  luận)**, không còn "equivalent" như kết luận E cũ.
- **G5**: hiện vật tràn số đã đo (xem `G_float32_tie_artifact.md` §2); hiệu ứng
  lên tại đây §7.

---

## 1. Script & dữ liệu (G1)

`diagnostics/scripts/dump_logits.py` — tái sử dụng `create_model` +
`AHGRModule` + `IERPatch` + `grouping`, forward HẬU-best-ckpt **y hệt
`run_ours.py:479-546`** nhưng KHÔNG lưu `y_prob` float32 mà lưu logits thô, rồi
tính `prob_1_f64 = softmax(logits.float64)` và `score = logit_1 − logit_0`.

- Giữ nguyên: `mask_ratio`, `num_subbags`, `patch/group_aux_gamma`,
  `reweight_temperature=group_tau`, mọi cờ grace (46/46 `use_grace=false`).
- Thêm môi trường: `MAMBA_BACKEND=native`, `sys.path` ưu tiên `Meta_Ours/models`.

Output `${dataset}_${mode}_${seed}_fold${k}.csv`: `slide_id, patient_id, label,
logit_0, logit_1, score, prob_1_f64, pred`. Dữ liệu: `diagnostics/data/pred_logits/`.

46 run (theo MODE_RULES + LS suffix — khớp `harvest_predictions`):

| dataset | mode | n |
|---|---|---|
| TCGA-Lung | baseline | 5 |
| TCGA-Lung | hier | 5 |
| TCGA-Lung | ier | 5 |
| TCGA-Lung | hier_identity | 1 |
| TCGA-Lung | hier_ahgr_untrained_ls005 | 15 |
| TCGA-ESCA | baseline / hier / ier | 5+5+5 |

---

## 2. Xác minh forward tái lập (G2)

`diagnostics/scripts/verify_logits.py` + `verify_logits_incr.py`. Với mỗi run,
ghép `slide_id` với `predictions.csv` gốc, tính: `predict-accuracy`, Spearman(score,
prob_old) trên vùng KHÔNG bão hoà (1e-4, 1−1e-4), `max|prob_1_f64 − prob_old|`
trên vùng này, số giá trị `score` trùng hạng (must = 0).

### Kết quả gộp (46 run)

| trạng thái | n | diễn giải |
|---|---|---|
| **PASS** | 26 | accuracy=1.0, rho=1.0, maxdiff<1e-4, score ties=0 |
| **FAIL** | 20 | accuracy 0.896–0.995, rho 0.70–0.95, maxdiff ≈0.9 — forward khác |

Full bảng 46 dòng: `/tmp/opencode/verify_category.csv` (đã lưu bản scan; ghi từ
`verify_logits_incr`).

**Phân tích lỗi (critical):** đối chiếu thời điểm `metrics.json` (lúc inference
gốc) và vai trò AHGR:

- PASS = canonical (hier/ier/identity, 08) + p6 baseline (07-01) + ESCA
  baseline/ier (06-04). Không dùng AHGR hoặc dùng current code.
- FAIL = **p6 `hier_p3` (15) + ESCA `hier` (5) = 20**: tất cả **IER+AHGR**, huấn
  luyện 06-04 → 07-06 (TRƯỚC khi `AHGR_module.py` đổi trong
  submodule `Meta_Ours`). Forward module AHGR thay đổi ⇒ không thể bảo toàn với
  code hiện tại.

Xác nhận không phải file gốc sai: old `predictions.csv` khớp `metrics.json`
(AUC 0.9584 = 0.9584). Và baseline/ier-only tái lập hoàn hảo cùng thuật toán
forward → lõi forward ổn định; chỉ AHGR bị drift.

> Ngưỡng G2 trên tập tái lập đạt mọi chuẩn:
> `accuracy ≥0.99` ✓, `rho ≥0.999` ✓, `maxdiff <1e-4` ✓, `score ties =0` ✓.

---

## 3. Lệnh G3 — `run_ours.py` lưu logit

Thêm vào `row_dict` (sau `Y_prob`):

```python
_lg = res["logits"][0].detach().cpu()
for c in range(args.n_classes): row_dict[f"logit_{c}"] = float(_lg[c])
if args.n_classes == 2: row_dict["score"] = float(_lg[1] - _lg[0])
```

và `pred_df.to_csv(..., float_format="%.17g")`. (Chỉ ảnh hưởng các run chạy TỪ
SAU thời điểm này — không đụng 46 dump vì chúng viết bằng `dump_logits.py`.)

---

## 4. G4 — phân tích sau sửa (tập con tái lập được)

Chỉ dùng 26 run tái lập được (loại `hier_ahgr_untrained_ls005` + `ESCA hier`).
`run_analysis.py` được sửa để ưu tiên `prob_1_f64` (→ `score`) trong
`CAND["prob"]`, tức mọi metric xếp theo logit tie-free, calibration theo f64.

Lệnh:
```bash
# Lung (required baseline,hier,ier)
python run_analysis.py --pred_dir diagnostics/data/pred_logits_repro \
  --out_dir diagnostics/analysis_ladder_logit \
  --margin_auroc 0.02 --metrics auroc,brier,cal_slope --required_modes baseline,ier,hier
# ESCA TOST 0.02 & 0.03 (baseline,ier — hier block) — analysis_ladder_logit_esca{,m0.03}
```

### 4.1 Lung AUROC — before (float32) vs after (logit)

| mode | BEFORE f32 | AFTER logit | Δ |
|---|---|---|---|
| baseline | 0.9378 [0.9187, 0.9544] | 0.9393 [0.9203, 0.9557] | +0.002 |
| hier | 0.9351 [0.9172, 0.9514] | 0.9413 [0.9241, 0.9567] | **+0.006** |
| ier | 0.9328 [0.9126, 0.9510] | 0.9317 [0.9112, 0.9504] | −0.001 |

**hier flips / ranking: trước hierarch dưới baseline; sau hierarchical trên
baseline — đúng vệt tie-taking mà G định sửa.**

### 4.2 Lung TOST equivalence (margin=0.02) — before vs after

| cặp | BEFORE Δ (CI) | eq | AFTER Δ (CI) | eq |
|---|------------|----|------------|----|
| baseline−hier | +0.0026 (−0.0078,0.0130) | ✅ | −0.0023 (−0.0137,0.0086) | ✅ |
| baseline−ier | +0.0046 (−0.0089,0.0176) | ✅ | +0.0072 (−0.0069,0.0214) | ⚠️ |
| hier−ier | +0.0021 (−0.0088,0.0131) | ✅ | +0.0096 (−0.0006,0.0202) | ⚠️ |

⚠️ = `equivalent=False`, `underpowered=True` (CI ~ margin). Phát hiện:
**tie float32 khiến CI bootstrap hẹp giả ⇒ các kết luận "equivalent" của E phần
lớn là vì vậy.** Sau khi tie-free: baseline==hier GIỮ vàng, còn baseline↔ier &
hier↔ier trở nên **không thể kết luận** (khác biệt ~0.7–1.0pp, SE~0.7pp với
margin 0.02).

### 4.3 ESCA (baseline vs ier, hier block)

| margin | metric | After Δ (CI) | eq |
|---|------------|------------|:--|
| 0.02 | auroc baseline vs ier | −0.0066 (−0.0328,0.0198) | ❌ |
| 0.03 | auroc baseline vs ier | −0.0066 (−0.0328,0.0198) | ❌ |

ESCA baseline 0.9465 [0.9031,0.9819] vs ier 0.9532 [0.9179,0.9820]. Trước
(v2, margin .03) `equivalent true`; sau → không equivalent (underpowered, n=156).
Lưu ý i/**hier_ahgr_untrained** (15 + 5) đã loại vì không thể tái lập.

---

## 5. G5 — hiện vật tràn số (`G_float32_tie_artifact.md`) + kết quả sau sửa

Đã cập nhật §5 doc đó; sau khi G4 dùng `score`/`prob_1_f64`, số `p==1.0` trong
ranking không còn (score tie-free). Bảng §4 ở trên là hiệu cuối (before/after).

---

## 6. Đã xong / BLOCKED

- ✅ **XONG**: canonical hier/ier/identity + p6 baseline + ESCA baseline/ier
  (26 run) — G2 pass, G4 Lung/ESCA done.
- 🚫 **BLOCK (code drift)**: ESCA `hier` (5) + p6 `hier_ahgr_untrained_ls005`
  (15). Không thể bảo toàn forward với code hiện tại; muốn làm cần khôi phục
  `AHGR_module.py` cũ từ lịch sử submodule (`git show`/checkout) — vấp giới hạn
  "không git checkout".
- 🔇 **Chú ý**: `dump_logits.py` bỏ qua các run không có `.h5` / thiếu attr
  (các bài so sánh ngoài, không nằm trong 46 run của scope G).

---

## Next move

1. Nếu muốn hoàn tất 20 run drift: khôi phục `AHGR_module.py` cũ (lịch sử
   submodule `Meta_Ours`, commit trước 07-08) rồi chạy LẠI dump; đối chiếu trong
   G2. Vượt qua giới hạn chính sách → **hỏi người dùng trước khi làm**.
2. Đưa số kết luận chính xác vào SUMMARY của paper: **baseline≡hier robust**;
   **ier ↔ không thể kết luận** (underpowered, không "equivalent").