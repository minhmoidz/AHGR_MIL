# WSI MIL Benchmark — Project README
> Last updated: 2026-05-10 | Container: `wsi_esca_cu128`

---

## Mục tiêu dự án

So sánh các phương pháp MIL cho phân loại Whole Slide Image (WSI) trên TCGA-ESCA và TCGA-Lung, sau đó đề xuất cải tiến **Ours-GMMamba (AHGR)** vượt trội baseline GMMamba.

**Paper story:**
1. GMMamba + ResNet18 — từ paper gốc, chỉ cite, không chạy lại
2. GMMamba + UNI2-h — baseline đang chạy (`results/GMMamba-native/`)
3. **Ours-GMMamba + UNI2-h** — AHGR method, code đã implement ở `Ours-GMMamba/`

---

## Môi trường

```
Container:  wsi_esca_cu128
GPU:        RTX 5070 Ti, 16GB VRAM
PyTorch:    2.7.1+cu128 (CUDA 12.8)
Mamba:      native sm_120 (Blackwell), không dùng fallback
Features:   UNI/UNI2-h, dim=1536
```

---

## Datasets

| Dataset | Task | Slides | Feature path |
|---------|------|--------|--------------|
| TCGA-ESCA | EAC vs ESCC | 152 | `/data/TCGA_FEATURES/TCGA-ESCA/TCGA-ESCA/features` |
| TCGA-Lung LUAD | LUAD vs LUSC | 251 | `/data/TCGA_FEATURES/TCGA-LUAD/TCGA-LUAD/features` |
| TCGA-Lung LUSC | LUAD vs LUSC | 396 | `/data/TCGA_FEATURES/TCGA-LUSC/features` |
| TCGA-BRCA | — | — | **BLOCKED** (không có ILC features) |

- Splits: `/workspace/splits/{TCGA-ESCA,TCGA-Lung}/fold_{0..4}.csv`
- 5-fold, patient-level stratified, không leakage (verified)
- Label ESCA: 0=EAC, 1=ESCC | Label Lung: 0=LUAD, 1=LUSC

---

## Cấu trúc thư mục

```
/workspace/
├── GMMamba/GMMamba/          ← source code baseline (KHÔNG sửa trực tiếp)
│   ├── models/               ← IMM.py, CSS.py, classmodel.py
│   ├── utils/core.py         ← training loop
│   └── run_esca.py           ← patched runner (có reload best_model.pth)
├── ACMIL/, IBMIL/, TransMIL/, MambaMIL/  ← baseline repos
├── Ours-GMMamba/             ← METHOD CỦA MÌNH
│   ├── run_ours.py           ← main runner (entry point)
│   ├── core_ours.py          ← training loop + AHGR hooks
│   ├── ours_models/
│   │   └── AHGR_module.py    ← AHGRModule class (~60 lines)
│   ├── configs/default_ours.yaml
│   ├── OURS_IDEA_DESIGN.md   ← design doc đầy đủ
│   ├── RESEARCH_SYNTHESIS.md ← phân tích SOTA + toán học
│   └── IDEA_SUMMARY.md       ← tóm tắt 1 trang
├── results/                  ← kết quả training
│   ├── GMMamba-native/       ← CANONICAL GMMamba results
│   ├── GMMamba/              ← legacy source (folds 1-4 đã migrate sang native)
│   ├── ACMIL/, IBMIL/, TransMIL/, MambaMIL/
│   └── Ours-GMMamba/         ← kết quả AHGR (chưa có full run)
├── splits/                   ← CSV splits đã tạo sẵn
├── full_benchmark_logs/      ← log từng fold
│   └── master_gmmamba_baseline.log  ← log của master run đang chạy
├── run_all_gmmamba_baseline.sh  ← master sequential script (ĐANG CHẠY)
├── run_one_baseline_esca.sh     ← chạy 1 fold, 1 method
├── run_gmmamba_dataset.sh       ← chạy 1 fold GMMamba
├── collect_results.py           ← tổng hợp kết quả tất cả methods
├── collect_gmmamba_only.py      ← tổng hợp chỉ GMMamba
├── common_evaluator.py          ← evaluator chuẩn (dùng chung)
├── prepare_esca_splits.py       ← tạo splits ESCA (đã chạy xong)
├── prepare_generic_splits.py    ← tạo splits Lung (đã chạy xong)
└── run_esca.py                  ← GMMamba runner (patched)
```

---

## Kết quả hiện tại (2026-05-10)

### GMMamba-native TCGA-ESCA — ⚠️ INCOMPLETE (fold_4 MISSING)

| Fold | ACC | AUC | F1 | Ghi chú |
|------|-----|-----|----|---------|
| 0 | 0.9677 | 1.0000 | 0.9714 | OK |
| 1 | 0.9677 | 0.9872 | 0.9730 | OK |
| 2 | 0.8667 | 0.9774 | 0.8889 | OK |
| 3 | 1.0000 | 1.0000 | 1.0000 | OK |
| 4 | — | — | — | **MISSING** |

### ACMIL TCGA-ESCA — 5/5 folds DONE ✅

| Fold | ACC | AUC | F1 |
|------|-----|-----|----|
| 0 | 1.0000 | 1.0000 | 1.0000 |
| 1 | 0.9032 | 0.9915 | 0.9143 |
| 2 | 0.7667 | 0.9367 | 0.8205 |
| 3 | 0.9667 | 0.9955 | 0.9697 |
| 4 | 0.9667 | 0.9954 | 0.9730 |
| **Mean** | **0.9207** | **0.9838** | **0.9355** |

### IBMIL TCGA-ESCA — ⚠️ fold_0 là smoke test (epoch=3), cần rerun

| Fold | ACC | AUC | F1 | Ghi chú |
|------|-----|-----|----|---------|
| 0 | 0.9355 | 0.9957 | 0.9444 | **SMOKE TEST — EXCLUDE từ mean** |
| 1 | 0.9355 | 1.0000 | 0.9474 | OK |
| 2 | 0.9000 | 0.9774 | 0.9189 | OK |
| 3 | 0.8667 | 0.8824 | 0.8889 | OK |
| 4 | 0.8667 | 0.9722 | 0.9000 | OK |

### TransMIL TCGA-ESCA — ⚠️ fold_0 là smoke test (epoch=3), cần rerun

| Fold | ACC | AUC | F1 | Ghi chú |
|------|-----|-----|----|---------|
| 0 | 0.9677 | 1.0000 | 0.9714 | **SMOKE TEST — EXCLUDE từ mean** |
| 1 | 0.9677 | 0.9915 | 0.9730 | OK |
| 2 | 0.9333 | 0.9955 | 0.9444 | OK |
| 3 | 0.8000 | 0.9638 | 0.8421 | OK |
| 4 | 0.9333 | 0.9954 | 0.9444 | OK |

### MambaMIL TCGA-ESCA — ⚠️ INCOMPLETE (fold_0 smoke test, fold_3,4 MISSING)

| Fold | ACC | AUC | F1 | Ghi chú |
|------|-----|-----|----|---------|
| 0 | 1.0000 | 1.0000 | 1.0000 | **SMOKE TEST — EXCLUDE** |
| 1 | 0.9677 | 1.0000 | 0.9730 | OK |
| 2 | 0.9333 | 0.9909 | 0.9412 | OK |
| 3 | — | — | — | **MISSING** |
| 4 | — | — | — | **MISSING** |

### GMMamba-native TCGA-Lung — ⚠️ INCOMPLETE (mới xong fold_4)

| Fold | ACC | AUC | F1 | Ghi chú |
|------|-----|-----|----|---------|
| 0 | — | — | — | **MISSING** |
| 1 | — | — | — | **MISSING** |
| 2 | — | — | — | **MISSING** |
| 3 | — | — | — | **MISSING** |
| 4 | TBD | TBD | TBD | OK (chờ tổng hợp kết quả) |

---

## Training đang chạy (ĐỪNG KILL)

```bash
# Kiểm tra tình trạng:
docker exec wsi_esca_cu128 bash -c "tail -3 /workspace/full_benchmark_logs/master_gmmamba_baseline.log"

# Kiểm tra process còn sống không:
docker exec wsi_esca_cu128 bash -c "pgrep -fa run_esca"
```

**Master script** (`run_all_gmmamba_baseline.sh`) chạy tuần tự tự động:
- ESCA fold_0 → 1 → 2 → 3 → 4 (xong ~sáng 11/5)
- Lung fold_0 → 1 → 2 → 3 → 4 (xong ~trưa 13/5)

---

## Việc cần làm (theo thứ tự ưu tiên)

### Bước 1 — Sau khi ESCA master xong: hoàn thiện baselines còn thiếu
```bash
docker exec wsi_esca_cu128 bash -c "cd /workspace && bash run_one_baseline_esca.sh IBMIL 0 100"
docker exec wsi_esca_cu128 bash -c "cd /workspace && bash run_one_baseline_esca.sh TransMIL 0 100"
docker exec wsi_esca_cu128 bash -c "cd /workspace && bash run_one_baseline_esca.sh MambaMIL 3 100"
docker exec wsi_esca_cu128 bash -c "cd /workspace && bash run_one_baseline_esca.sh MambaMIL 4 100"
```

### Bước 2 — Chạy Ours-GMMamba ESCA 5 folds
```bash
for FOLD in 0 1 2 3 4; do
docker exec wsi_esca_cu128 bash -c "cd /workspace/Ours-GMMamba && python3 run_ours.py \
  --fold $FOLD \
  --split_csv /workspace/splits/TCGA-ESCA/fold_${FOLD}.csv \
  --feature_dir /data/TCGA_FEATURES/TCGA-ESCA/TCGA-ESCA/features \
  --output_dir /workspace/results/Ours-GMMamba/TCGA-ESCA/fold_${FOLD} \
  --dataset TCGA-ESCA --n_classes 2 --epoch 100 --seed 42 \
  --use_hard_group_reweight --reweight_alpha 0.5 --reweight_beta 0.3 \
  --reweight_min 0.5 --reweight_max 2.0 --group_entropy_weight 0.01"
done
```

### Bước 3 — Tổng hợp kết quả
```bash
docker exec wsi_esca_cu128 bash -c "cd /workspace && python3 collect_results.py --results_dir results --dataset TCGA-ESCA"
docker exec wsi_esca_cu128 bash -c "cd /workspace && python3 collect_gmmamba_only.py"
```

---

## Ours-GMMamba: AHGR Method

### Vấn đề giải quyết

CSS block trong GMMamba (`GMMamba/GMMamba/models/CSS.py`, line 31) dùng max-pool để chọn query group:
```python
max_super_feature, _ = x.max(dim=1, keepdim=True)
```
→ Bias về easy groups (homogeneous tissue, norm cao hơn sau IMM training). Hard groups (vùng heterogeneous, chứa diagnostic info) bị bỏ qua.

**Toán học:** norm gap 10% → dot product gap ~22.5 → softmax exp(22.5) >> 1 → 100% attention về easy group.

### Giải pháp (AHGR-v2)

```
z_i = phi(h_i)                        phi: R^512 -> R^2, shared auxiliary head
H_i_norm = entropy(softmax(z_i)) / log(2)   in [0, 1]
w_i = clamp(1 + 0.8*H_i_norm - 0.3, 0.5, 2.0)
h_i' = w_i * h_i                      reweighted group representation

L = L_slide + 0.01 * mean_i(CrossEntropy(z_i, y_slide))
```

- Hard (H=1): w=1.5 → upweight 50%
- Easy (H=0): w=0.7 → downweight 30%

### Intervention point

File: `/workspace/Ours-GMMamba/core_ours.py`
Giữa line `h = basedmodel(...)` và `memory.msg_states.append(h)`

### Hyperparameters mặc định

| Param | Default | Ý nghĩa |
|-------|---------|---------|
| alpha | 0.5 | hard upweight |
| beta | 0.3 | easy downweight |
| w_min | 0.5 | clamp tối thiểu |
| w_max | 2.0 | clamp tối đa |
| gamma | 0.01 | auxiliary loss weight (BẮT BUỘC > 0) |
| tau | 1.0 | temperature |

---

## Notes kỹ thuật quan trọng

1. **ĐỪNG KILL** process training — check trước khi làm gì
2. **GMMamba canonical results** = `results/GMMamba-native/` (không phải `results/GMMamba/`)
3. **run_esca.py đã patch** để reload `best_model.pth` — xác nhận bằng `grep load_state_dict /workspace/GMMamba/GMMamba/run_esca.py`
4. **IBMIL/TransMIL/MambaMIL fold_0** là smoke test 3 epochs — metrics.json tồn tại nhưng KHÔNG dùng để tính mean
5. **ESCA AUC ceiling ~99%** — mọi method đều cao, dùng Lung AUC làm test thực sự
6. **Feature dim = 1536** (UNI2-h). GMMamba project xuống 512 bên trong IMM.py (fc1) — đây là ALLOWED input adaptation
7. **Ours-GMMamba không sửa file nào trong GMMamba/** — hoàn toàn độc lập
8. **gamma=0 + detach=True** = phi không được train = entropy vô nghĩa → luôn dùng gamma >= 0.01
