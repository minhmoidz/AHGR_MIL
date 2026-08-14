# C — Đo lường routing học được của AHGR (C1+C2+C3)

Ngày: 2026-08-05 | seed=42 | dataset=TCGA-Lung | checkpoint: `best_model.pth` | env gmmamba

**Trạng thái:** ĐỦ 5 FOLD cho C1 + C3 (cập nhật 2026-08-05 sau khi `hier_fold4` xong). Chỉ thiếu fold còn lại của `hier_identity` (Lung 1–4, ESCA ×5) — những mục đó đánh dấu rõ.

---

## C1. Đo entropy + weight của AHGR trên test

Script: `diagnostics/scripts/dump_routing_stats.py` (reuse `create_model` + `AHGRModule.forward(return_aux=True)` + KMeans `grouping` + IERPatch trước IMM, y hệt `run_ours.py`), test set từ `split_csv`. Dữ liệu: `diagnostics/data/routing_stats.csv` (per-slide, 1043 slides × 5 fold) + `routing_stats_fold_summary.csv`.

| fold | n_slides | H_std_within_slide_median | w_std_within_slide_median | w_ratio_max_min_median | pct_groups_clamped |
|------|---------:|--------------------------:|--------------------------:|-----------------------:|-------------------:|
| 0    | 215 | 0.0107 | 0.0122 | 1.040 | 0.0 |
| 1    | 202 | 0.0002 | 0.0003 | 1.001 | 0.0 |
| 2    | 211 | 0.0201 | 0.0228 | 1.077 | 0.0 |
| 3    | 205 | 0.0003 | 0.0004 | 1.001 | 0.0 |
| 4    | 210 | 0.0039 | 0.0044 | 1.015 | 0.0 |
| **pooled** | **1043** | — | — | — | 0.0 |

Diễn giải (ngưỡng theo kế hoạch):
- `w_std_within_slide` median < 0.02 ở fold 0,1,3,4 và ≈ 0.02 ở fold 2 → **trọng số áp dụng hầu như không lệch khỏi 1** (routing gần đồng nhất).
- `w_ratio_max_min` median < 1.05 ở 4/5 fold (fold 2 = 1.077 — mức nhẹ) → **không có định tuyến thực chất**.
- `H_std` < 0.05 mọi fold → **entropy head cho ra gần như hằng số trong slide** (collapse); fold 1,3 ≈ 0.
- `pct_groups_clamped` = 0 → không bão hòa biên w_min/w_max.
- Lưu ý: `w` được chuẩn hóa mean=1 per-slide (`AHGR_module.py:140–142`) nên `w_std_across_all_groups` ~4e-8 là do cấu tạo, không dùng.

## C2. Xác minh `hier_identity` là control sạch

1. **Flag mới + hiệu lực:** `--ahgr_identity` (`run_ours.py:720–723`, action=store_true). Trong `AHGRModule.forward` (`AHGR_module.py:144–152`): giữ `w_eff=1` khi identity_mode, còn `logits/entropy/aux` giữ nguyên.
2. **φ head vẫn nhận gradient từ aux:** group CE trên pooled logits (`core_ours.py:388,415–421`) — `pooled_g = mean_g(z_g)`, `z_g=φ(h_g)`; `group_aux_gamma=0.1` trong config hier_identity (parser-diff bên dưới). identity_mode không đổi `logits` → gradient chảy y hệt run hier.
3. **`aux['weight']` trả w gốc:** `AHGR_module.py:159` `weight=w` (w đã học, chuẩn hóa), KHÔNG phải `w_eff`. Logging/đo C1 trên run hier bình thường không bị nhiễu.
4. **Diff config bằng parser thật** (`/tmp/cfgdiff/run.py`, command line đúng `run_canonical_lung.sh:198–200` vs `215–217`):

```
n_diff_keys: 1
  ahgr_identity: hier=False  hier_identity=True
```

   Khác đúng **1 key**; `group_aux_gamma=0.1`, `patch_aux_gamma=0.1`, `use_ier_patch=True`, `w=[0.5,2.0]` giống hệt nhau. → control sạch.

## C3. Pipeline OOF (đủ 5 fold)

Harvest + analysis chạy lại full 5 fold (`pred_p1_full`, `analysis_p1_full`; expected_runs=11 vì gộm `hier_identity`).

**Lỗi đã bắt được & xử lý:**
- (a) `dump_routing_stats.py` thiếu `mamba` khi không source `env.sh`, và `models` bị shadow bởi `GMMamba/GMMamba/models` → đổi `sys.path.append` → `insert(0, ...)`.
- (b) `run_analysis.py` fail lúc viết SUMMARY vì thiếu `tabulate` → đã `pip install tabulate`.
- (c) Harvest lôi kèm 2 baseline lạ `ACMIL/DSMIL` (fold0) → bỏ 2 file copy trong `pred_*` (bản gốc không đụng).
- (d) `hier_identity` hoàn thành gây trùng tên file với `hier` trong MODE_RULES → đã thêm luật `("hier_identity", ... _ahgr(c) and _gg(c)>0.0 and ahgr_identity==true)` trước rule `hier` (`harvest_predictions.py:149–153`).

**5 câu hỏi (5 fold):**
1. MODE_RULES gán đúng → **Có**: `ier` 5, `hier` 5, `hier_identity` 1 fold (TCGA-Lung).
2. Integrity gate giữ **5/5 fold** hợp lệ (0 loại) cho ier+hier.
3. Brier decomposition (`06_brier_decomposition.csv`): uncertainty hier=ier=0.2499 (ngang); reliability hier 0.0068 > ier 0.0060 (ier ngon hơn ~0.0008); resolution hier 0.1738 > ier 0.1712 (hier cao hơn ~0.0026). Chênh rất nhỏ, trong nhiễu.
4. `n_patients` trong `02_metrics_pooled.csv` = **946** cả 2 mode (pooled 5-fold). (Giá trị 758 ở bản partial là do chỉ 4 fold hier.)
5. `min_detectable_margin` (auroc, `05_tost_equivalence.csv`) = **0.0131**, `underpowered=False`. TOST auroc **hier vs ier**: Δ=+0.0019, CI 90% [−0.0086, 0.0131] ⊂ ±0.02, p_tost=0.0 → **tương đương** (5 fold). Brier Δ=−0.0064, p=0.042 equivalent=True. AUPRC/ECE/BalAcc underpowered (không dùng).

**Bonus (KHÔNG dùng kết luận, chỉ 1 fold):** `hier_identity` fold0 (215 slides) auroc=0.9428, vs hier fold0 0.9261 / ier 0.9647; TOST hier vs hier_identity Δ=−0.017 CI [−0.039, 0.003] không tương đương — nhưng dưới sức (1 fold).

Lưu ý: SUMMARY.md có dòng boilerplate "label_smoothing=0.05" là text cũ của template — run canonical thật dùng LS=0.0, bỏ qua.

## P1 status (cập nhật 2026-08-05)

- IER Lung ×5 xong: test AUC 0.9430±0.019 (0.965/0.942/0.952/0.909/0.947).
- HIER Lung ×5 xong: 0.9376±0.030 (0.926/0.958/0.963/0.883/0.959). Δ hier−ier per-fold: −0.039/+0.016/+0.010/−0.026/+0.011, mean −0.005, dấu không nhất quán (3/5 dương).
- `hier_identity` Lung: fold0 xong (0.9428), fold1 RUNNING (ep~0), fold 2–4 + ESCA ×5 chờ (p1resume nối, MAX_JOBS=1). ETA toàn P1 ~09–10/08.

## UNKNOWN

- 4 fold còn lại của `hier_identity` (Lung 1–4) + ESCA ×5 — chưa chạy.
- Gốc của `ACMIL/DSMIL` trong `results/canonical` (2 run lạ, cần làm rõ chủ sở hữu).
- Chênh lệch nhỏ hier vs ier ở reliability/resolution có bền không (cần Q2 chính thức + 5 fold hier_identity).
