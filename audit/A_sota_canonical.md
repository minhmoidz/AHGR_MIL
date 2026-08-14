# A — SOTA re-run on CANONICAL split (fair protocol)

> Ngày 06/08/2026. Bối cảnh: bảng SOTA hiện tại KHÔNG công bằng — các
> competitor (ACMIL/DSMIL/TransMIL/IBMIL/MambaMIL/GMMamba) chạy trên
> `splits/TCGA-Lung/fold_*.csv` (**647 slide**, test 130, trùng 27/130 với
> canonical) trong khi HIER-MIL chạy trên `splits/canonical/TCGA-Lung/`
> (**1043 slide**, test 215). AUC 0.97–0.98 (competitor) vs 0.94 (HIER) là
> KHÔNG so sánh được.

## Quyết định
- Người dùng chọn: chạy lại SOTA trên **canonical split** (phương án A) trước,
  nếu chưa đủ thì mới cải thiện model.
- Phạm vi: TCGA-Lung.
- GPU đang chia sẻ 3 chiều (P1 4.8GB + vnson 6.3GB + run mới 6GB, ~22 min/epoch
  → 1 fold 100-epoch ≈ 25–37h). Chọn **screen fold_0 × 6 methods @ 30 epochs**
  (~8–11h) để lấy tín hiệu xếp hạng nhanh; nếu cần con số cuối sẽ chạy full.

## Kỹ thuật
- Script mới: `scripts/run/run_one_baseline_lung_canonical.sh`
  (6 methods) + `scripts/run/run_sota_canonical_screen.sh` (fold_0 only, skip
  nếu `metrics.json` có).
- `SPLIT_CSV = splits/canonical/TCGA-Lung/fold_${FOLD}.csv`,
  `FEAT_DIR = data/TCGA-Lung/all_features` (UNI2-h, dim 1536).
- Output: `results/sota_canonical/${METHOD}/TCGA-Lung/fold_${FOLD}`.
- Tất cả method load h5 qua cột `slide_id`/`label`/`split` bằng tên ⇒ tương
  thích canonical format (`slide_id,patient_id,split,label,cohort`).
- Smoke test: ACMIL fold_0 2-epoch OK (feat_dim 1536, val_auc 0.93 @ ep0).
- Launcher: nohup, log `logs/sota_canonical_screen.log`, PID kiểm bằng
  `ps aux | grep run_esca`. Trình tự: GMMamba → ACMIL → IBMIL → MambaMIL →
  TransMIL → DSMIL.

## Kết quả tạm (cập nhật dần)
- GMMamba fold_0 (100-epoch lần chạy đầu bị hủy) ep0: val_auc 0.842 @ ~22min.
- Screen 30-epoch bắt đầu 14:37 06/08.

## So sánh sẽ làm (A4)
- AUROC fold_0 từng method vs HIER fold_0 (từ `analysis_ladder_logit` / pred
  logits). Nếu competitor vẫn ≫ HIER trên cùng split ⇒ model yếu thật → chuyển
  phương án cải thiện (B/D/E). Nếu ngang ⇒ paper có leaderboard công bằng.
