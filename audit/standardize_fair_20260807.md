# CHUẨN HOÁ PROJECT — So sánh đồng bộ OURS vs Baselines (2026-08-07)

Mục tiêu: loại bỏ nguồn "khập khiễng" trong so sánh, chuyển project về một
giao thức chuẩn, và quarantine mọi kết quả cũ/sai (không xoá).

## 1. NGUỒN "KHẬP KHIỄNG" đã tìm ra

| # | Vấn đề | Chi tiết |
|---|--------|----------|
| 1 | Split không đồng nhất | Baseline cũ chạy `splits/TCGA-Lung/` (647 slide, lọc theo nhãn, prev 49→61%). Canonical = 1043 slide, patient-stratified. AUC 0.97-0.98 (647) vs 0.94 (canonical) không so sánh được. |
| 2 | Model-selection khác | ACMIL/Mamba/Trans/IBMIL/DSMIL chọn `val_auc` từ ep0. GMMamba/OURS dùng `val_auc+val_f1`, gate khác (GMM>5, OURS≥15). |
| 3 | Epoch khác | Screen SOTA 30-ep vs OURS 100-ep. |
| 4 | Augmentation khác | ACME `mask_drop=0.6`, GMMamba `mask_ratio=0.3`, OURS không mask tương đương. |
| 5 | Metric level | Mọi method slide-level; README canonical yêu cầu patient-level. |
| 6 | Schema predictions | DSMIL dùng `probability/prediction` (không `prob/pred/fold/split`). |
| 7 | common_evaluator | Chỉ có ở `scripts/audit/`, không root; không tính patient-level. |

## 2. Đã sửa (này session)

### common_evaluator (root, mới)
`common_evaluator.py`:
- Đọc mọi schema (thêm fallback probability/prediction, DSMIL).
- Map `slide_id -> patient_id` từ `--split_csv`.
- Metric: **patient_*** (gộp theo patient, primary) + **slide_*** (secondary).
- output metrics.json chứa cả hai.

### Selection ĐỒNG BỘ — joint val_auc+val_f1, gate >= 15
Sửa logic best-checkpoint trong:
- `ACMIL/ACMIL/run_esca.py`
- `GMMamba/GMMamba/run_esca.py` (đổi `>5` → `>=15`)
- `IBMIL/IBMIL/train_esca.py`
- `MambaMIL/MambaMIL/run_esca.py`
- `TransMIL/TransMIL/run_esca.py`
- `dsmil-wsi/run_esca_uni.py` (thêm patient_id + schema chuẩn `prob/pred/fold/split`)
Đồng bộ với OURS (`Meta_Ours/run_ours.py`) vốn đã dùng joint + gate15.

**Phải `py_compile`:** đã chạy `python -m py_compile` cho cả 6 file → OK.

## 3. Quarantine kết quả cũ (DI CHUYỂN, không xoá)

`results/` hiện struct:
- `canonical/` — ez OURS (ACTIVE — P1 đang ghi, ko đụng)
- `sota_canonical/` — screen 30-ep (ACTIVE — screen đang ghi, ko đụng)
- `fair/` — KẾT QUẢ CHUẨN MỚI (chưa có; tạo bằng run_fair_all.sh)
- `_quarantine_20260807/` — KẾT QUẢ CŨ/sai/experiment
- `_archive/`, `_archive_foreign_baselines/` — giữ nguyên
- `README.md` — mô tả quy tắc chuẩn

Đã chuyển vào `_quarantine_20260807/`:
grace_*, smoke_*, _smoke, p2_5fold, p2_ablations, parallel_logs*, retrain_156_logs,
diagnosis_lung, p5_esca, p6_lung, candidate_e, CandidateA_Rebuild, CandidateE_v2,
legacy_647_splits/{ACMIL,GMMamba,IBMIL,MambaMIL,TransMIL,DSMIL}.

LƯU Ý: `results/canonical` và `results/sota_canonical` được GIỮ NGUYÊN vì đang được
job p1resume + sota_canonical ghi. Sau khi screen 30-ep xong đủ 6 → quarantine tiếp.

## 4. Giao chuẩn (mọi method phải theo)

Split canonical, feats UNI2-h 1536, epoch 100, seed 42, workers 0, LS 0.0,
joint selection gate>=15, patient-level primary.

## 5. Chạy công bằng tất cả (WRAPPER MỚI)

`scripts/run_fair_all.sh` — chạy 7 method (OURS + 6 baseline) × fold × epoch với CÙNG
thiết lập, output `results/fair/<DATASET>/<METHOD>/fold_<FOLD>/{predictions.csv,metrics.json}`.

Lưu ý xuất: nếu `metrics.json` + `predictions.csv` đã có → SKIP (resume được).
Run: `bash scripts/run_fair_all.sh TCGA-Lung ALL` (mặc định cần GPU).

## 6. GIỚI HẠN / CHUYỂN TIẾP

- **TransMIL screen đang chạy với code CŨ (val_auc)** vì process đã load code vào RAM
  trước khi tôi sửa. → Screen này vẫn là 30-ep không fair ⇒ **sẽ quarantine**.
- Chưa bắt đầu chạy `run_fair_all` (đợi bạn; chiếm GPU > người faster Ctrl).
- (6) transes: chọn + gate đã đồng bộ; NÉU muốn, đồng bộ luôn lr/weight_decay
  (TransMIL/DSMIL hiện dùng lr=2e-4, các method 1e-4; qs giữ 2 spin riêng không,
  hay ép về 1e-4 đồng bộ? Đề nghị để nguyên từng method mặc định cho đúng "method").

## B. Chưa rõ / OPEN

- `common_evaluator.py`: metric patient-level nên dùng **mean** hay **max** slide-prob
  khi gộp bác nhân? (mặc định mean). Chạy lệch chiếu cả 2 nếu cần.
- `Meta_Ours/run_ours.py`: đã thêm patient_id; nên thêm --lr/--weight_decay arg để đồng
  bộ tương lai (hiện cứng 1e-4/1e-5).