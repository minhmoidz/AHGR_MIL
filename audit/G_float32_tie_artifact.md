# G — Hiện vật tràn số (float32) trong statement prediction

> Nguồn bằng chứng: `diagnostics/scripts/dump_logits.py` (G1) + `predictions.csv` gốc.
> Ngày 06/08/2026.

## 1. Gốc rễ

Trong `run_ours.py`, test prediction lưu `prob = float(y_prob[1])` với `y_prob` là
softmax **float32` từ `res["Y_prob"]`. Max giá trị float32 dưới 1 là `1 - 2^-23 =
0.999999880791...`; mọi logit đủ lớn tràn về **1.0**:

```
prob == 1.0  ⟺ không còn "chênh lệch nhỏ" giữa logit_1 và logit_0.
```

Do đó mọi metric xếp hạng (AUROC / AUPRC / DeLong) thấy đồng hạng false (ties) ở
p=1.0 — nhập nhằng khi phá vỡ thứ hạng, làm méo CI bootstrap và so sánh các mode.

## 2. Bằng chứng định lượng (`pred_ladder` — Lung, `pred_esca_v2` — ESCA)

Bảng: % slide có `prob==1.0` và % giá trị `prob` trùng lặp (ties):

| dataset | mode | n_slide | pct == 1.0 | p trùng lặp |
|---|---|---|---:|---:|
| TCGA-Lung | baseline | 1043 | **34.7%** | 36.1% |
| TCGA-Lung | hier | 1043 | **45.8%** | 45.5% |
| TCGA-Lung | hier_identity | 215 | 27.9% | 36.3% |
| TCGA-Lung | ier | 1043 | 27.6% | 35.6% |
| TCGA-ESCA | baseline | 156 | 32.7% | 32.7% |
| TCGA-ESCA | hier | 156 | 48.1% | 44.8% |
| TCGA-ESCA | ier | 156 | 36.5% | 37.8% |

→ 28–48% số dòng chạm trần, 33–45% xác suất trùng — tie-breaking mạnh.

## 3. Hậu quả lên AUROC bất định (đồng hạng)

Các CI bootstrap (mức bệnh nhân, N_BOOT=2000) tính trên prob float32 cũ —
SE ~1pp nhưng nhiễu chính từ tie: mode có nhiều tie (hier) có SE lớn hơn
các mode ít tie, che giấu ý nghĩa so sánh giữa các mode.

## 4. Sửa (G1–G4)

- G1: `dump_logits.py` xin ra **logits thô** + `score = logit_1 - logit_0` + `prob_1_f64`
  (softmax float64). `score` không bao giờ tràn/teâ — ranking một các tie-free.
- G2: xác thực forward tái lập khớp old (xem `G_logit_recovery.md`).
- G3: `run_ours.py` lưu thêm `logit_0/logit_1/score` (float_format=%.17g).
- G4: `run_analysis.py` ưu tiên cột `prob_1_f64` (→ `score`) cho mọi metric.

## 5. Kết quả sau sửa

- `dump_logits.py` xin ra logits/score/prob_1_f64; forward tái lập bit-exact
  (accuracy=1.0, Spearman non-sat=1.0, maxdiff<1e-4, score ties=0) cho **26/46
  run** — toàn bộ run không-AHGR + canonical (xem `G_logit_recovery.md` §2).
  20/46 run (p6 `hier_p3` + ESCA `hier`, IER+AHGR cũ) **KHÔNG tái lập** do drift
  code AHGR trong submodule — xem §6.
- `score` (logit_1 − logit_0) luôn tie-free: trên mọi run tái lập, `score` có
  đủ giá trị unique (0 dup) ⇒ AUROC/AUPRC hết hiện vật đồng hạng.
- G4 (Lung, margin 0.02): baseline 0.9393 [0.9203,0.9557], hier 0.9413
  [0.9241,0.9567], ier 0.9317 [0.9112,0.9504]. So với float32 cũ (0.9378 /
  0.9351 / 0.9328): **hier tăng +0.006 và vượt baseline** — thứ hạng trước bị
  tie làm méo. TOST: baseline≡hier GIỮ; baseline↔ier & hier↔ier thành
  **underpowered (không kết luận)** do CI tie-free rộng hơn CI bị hẹp giả.