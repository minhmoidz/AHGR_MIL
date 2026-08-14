# Audit toàn bộ — HIER-MIL

**Ngày:** 2026-08-02  
**Root commit:** `3edb5bcbe645239f69add9584bbc43e0b0b71286`  
**Meta_Ours commit:** `6779549d2c994fd88d973fbb097cd99d9e0817dd` (dirty worktree)  
**Phạm vi:** chỉ đọc CSV/YAML/JSON/log/code và kiểm tra filesystem. Không training, không inference, không load checkpoint/model và không khởi tạo CUDA. `nvidia-smi` ở Mục 8 chỉ là quan sát trạng thái hạ tầng.

> **Quy ước verdict của `run_inventory.csv`:** `SMOKE` ưu tiên nếu path có smoke/debug/retry/staging/test; tiếp theo `VOID_SPLIT`; sau đó `VOID_LS`; sau đó `VOID_UNTRAINED`; cuối cùng `VALID`. Nếu một run có nhiều lỗi, `ly_do` liệt kê tất cả lỗi dù verdict chỉ hiển thị lỗi ưu tiên. `UNKNOWN` nghĩa là thiếu provenance/cờ cần thiết, không phải kết luận là đúng hay sai.

## 0. BẢNG QUYẾT ĐỊNH

| Câu hỏi | Trả lời |
|---|---|
| Canonical split Lung có đúng 5-fold phân tầng bệnh nhân? | **YES (về membership)**: 5 fold có train/val/test patient-disjoint; OOF test union = 1,043 slide, mỗi slide đúng một lần. Không thể chứng minh thuật toán stratification chỉ từ CSV; prevalence test dao động 45.71–54.42%, phù hợp với cân bằng xấp xỉ, không hoàn toàn bằng nhau. |
| ESCA có bị vấn đề hai-split như Lung không? | **NO cho TCGA-ESCA 156**: chỉ một protocol 5-fold 156 slide được run đầy đủ. Có **TCGA-ESCA-152** là cohort khác 152 slide, không được gộp với 156. Một số directory tên ESCA-152 lại trỏ split ESCA-156 → `VOID_SPLIT`. |
| RCC có bị không? | **YES, có hai protocol khác nhau**: `splits/TCGA-RCC_Sample/` = 60 slide, chỉ OOF-test 30/60; `common/splits/TCGA-Kidney/` = 924 slide, 3-class, OOF đủ 924. Không được so sánh/gộp. |
| Tổng số run trong `results/` có predictions/test_predictions | **187** directory; mỗi directory đúng một dòng trong `audit/run_inventory.csv`. |
| Số run `VALID` | **60** theo rule cơ học; nhưng chỉ **ESCA baseline/IER/HIER và các direct baseline có provenance split** tạo nhóm 5-fold so sánh được. Các VALID GRACE/canonical Lung partial không tạo bảng 5-fold. |
| Số `VOID_SPLIT / VOID_LS / VOID_UNTRAINED / SMOKE / UNKNOWN` | **67 / 22 / 1 / 12 / 25**. Lưu ý 17 HIER-AHGR-untrained Lung khác bị `VOID_LS` theo precedence nhưng `ly_do` vẫn ghi `gamma_group=0`; tổng run có mode `hier_ahgr_untrained` là 18. |
| Nhóm so sánh ≥2 mode, 5 fold, cùng split, cùng LS — có mấy nhóm? | **1 nhóm đầy đủ đã xác minh bằng config**: TCGA-ESCA 156, seed 42, LS=0: baseline / IER / HIER (thực tế variant `abl2_nowarmup`). Direct GMMamba/MambaMIL/ACMIL/DSMIL/TransMIL cùng test IDs/labels, nhưng config direct runner không ghi LS; xem Mục 3. |
| Có bảng nào viết được vào paper ngay không? | **YES, hẹp**: TCGA-ESCA-156 5-fold với baseline/IER/HIER (LS=0, cùng split, test IDs/labels trùng khớp). Bảng 5 direct baseline cần ghi rõ LS provenance: predictions/split hợp lệ nhưng ACMIL/DSMIL/TransMIL configs không lưu LS. **NO** cho canonical Lung HIER paper table: HIER chỉ fold 0–1, IER/uniform chưa export predictions, và P6 HIER là AHGR-untrained + LS=.05. |
| Số run còn phải chạy | **Lung: 28 fold-run tối thiểu** để hoàn tất baseline/IER/trained-HIER/uniform/ACMIL/DSMIL/TransMIL trên canonical 1,043, LS=0 (baseline đã đủ 5; HIER còn 3; IER 5; uniform 5; ACMIL 5; DSMIL 5; TransMIL 5). **ESCA: 0 để có baseline/IER/HIER 5-fold;** uniform-control nếu là yêu cầu mở rộng thì thiếu 5. |
| Tổng GPU-h còn lại | **UNKNOWN**: 211 `train.log` không có timestamp start/end hoặc elapsed duration để suy ra GPU-h thật; filesystem mtime không phải duration. Không đoán. |
| Bao nhiêu con số trong audit cũ phải rút lại? | **Ít nhất 4 headline rows P1 Lung** (baseline/AHGR/IER/HIER) không còn artifact local; **P6 Lung HIER row** phải rút khỏi HIER/AHGR claim (LS=.05 và gamma-group=0); legacy Ours rows thiếu source directory. Bảng truy vết cụ thể ở Mục 6. |

## 1. Canonical split (A1)

### 1.1 Canonical TCGA-Lung 1,043 slide

Nguồn canonical đang được dùng có hai đường dẫn byte-identical:

- `Meta_Ours/w8yi_suite/common/splits/TCGA-Lung/fold_{0..4}.csv`
- `splits/canonical/TCGA-Lung/fold_{0..4}.csv`

SHA-256 từng fold tương ứng: `8f625972…` (f0), `bb22cd5e…` (f1), `0052b635…` (f2), `18958b90…` (f3), `f4205a5d…` (f4). `cmp` cho cả năm fold đều trả **IDENTICAL**.

Schema: `slide_id,patient_id,split,label,cohort`. Kiểm tra dùng `patient_id` chính thức, đồng thời quy tắc fallback TCGA (`TCGA-XX-YYYY`) tương thích với `diagnostics/scripts/check_leakage.py:30-37`. Script sẵn có chỉ kiểm train/val; audit này kiểm đủ ba cặp, tương tự hướng kiểm OOF trong `scripts/agent_a2_coverage.py:20-78`.

| Fold | Train slide/patient / prevalence(1) | Val slide/patient / prevalence(1) | Test slide/patient / prevalence(1) | train∩val / train∩test / val∩test patient |
|---:|---|---|---|---|
| 0 | 571 / 568 / 50.44% | 257 / 188 / 41.63% | 215 / 190 / 54.42% | 0 / 0 / 0 |
| 1 | 571 / 568 / 50.44% | 270 / 188 / 45.19% | 202 / 190 / 50.50% | 0 / 0 / 0 |
| 2 | 576 / 568 / 50.00% | 256 / 188 / 48.05% | 211 / 190 / 47.87% | 0 / 0 / 0 |
| 3 | 577 / 570 / 49.91% | 261 / 188 / 49.04% | 205 / 188 / 46.83% | 0 / 0 / 0 |
| 4 | 577 / 570 / 50.09% | 256 / 188 / 49.61% | 210 / 188 / 45.71% | 0 / 0 / 0 |

Cohort union: **1,043 slide / 946 patient**. Năm test-set có pairwise slide intersection = 0; OOF union = 1,043; 1,043 slide xuất hiện đúng một lần; thiếu = 0. Một patient có thể có nhiều slide nhưng không xuất hiện ở nhiều test folds: OOF test-patient repeat = 0.

**Kết luận:** Đây là 5-fold CV theo patient membership đúng chuẩn và có OOF slide coverage hoàn chỉnh. Không thể chứng minh tác giả dùng stratified splitter chỉ từ CSV, nhưng prevalence train/test quanh 50% và không có leakage là bằng chứng nhất quán với split phân tầng theo patient. Canonical Lung 1,043 được chấp nhận; root `splits/TCGA-Lung/` 647 là protocol khác và bị loại khỏi comparative paper evidence theo premise đã chốt.

### 1.2 Các split Lung/ESCA/RCC đang tồn tại

| Dataset/protocol | Đường dẫn | 5-fold size | OOF slide coverage | Nhận định |
|---|---|---:|---:|---|
| Lung root | `splits/TCGA-Lung/fold_*.csv` | 647 | 647/647, mỗi slide một lần | Patient-disjoint, nhưng **VOID_SPLIT** vì 647 là subset label-correlated của canonical 1,043. `*_train_val.csv` là train/val-only auxiliary, không phải evaluation fold. |
| Lung canonical | `Meta_Ours/w8yi_suite/common/splits/TCGA-Lung/` và `splits/canonical/TCGA-Lung/` | 1,043 | 1,043/1,043 | Canonical; hai bản identical. |
| ESCA | `splits/TCGA-ESCA/fold_*.csv` | 156 | 156/156, mỗi slide một lần | Patient-disjoint tất cả folds; test 31/32/31/31/31. Đây là một protocol 5-fold hợp lệ. |
| ESCA-152 | `splits/TCGA-ESCA-152/fold_*.csv` | 152 | 152/152, mỗi slide một lần | Patient-disjoint; cohort riêng, không gộp ESCA-156. |
| RCC sample | `splits/TCGA-RCC_Sample/fold_*.csv` | 60 | **30/60** | Không có `patient_id`, nên fallback slide ID. No within-fold overlap nhưng chỉ 30 slide xuất hiện test; **không phải 5-fold OOF hoàn chỉnh**. |
| RCC common | `Meta_Ours/w8yi_suite/common/splits/TCGA-Kidney/fold_*.csv` | 924 | 924/924 | 3-class KICH/KIRC/KIRP; patient-disjoint per fold. OOF patient union 894 và patient repeats 0. |

ESCA-156 per-fold test prevalence = 58.06%, 56.25%, 54.84%, 58.06%, 61.29%. Không có second **TCGA-ESCA 156** source split parallel như Lung. Có ESCA-152 distinct cohort, nên mọi comparison phải giữ label `ESCA-156` hoặc `ESCA-152` rõ ràng.

RCC common `TCGA-Kidney` có label 0/1/2. Các con số “class 1 prevalence” không mang ý nghĩa binary đầy đủ; audit chỉ dùng nó như count label=1, không dùng để suy luận balance đa lớp.

## 2. Kiểm kê run (A2)

File đầy đủ: [`audit/run_inventory.csv`](run_inventory.csv). Nó có đúng **187** hàng dữ liệu cho **187** directory dưới `results/` chứa `predictions.csv` hoặc `test_predictions.csv`; không có `split_csv_path` trống: 25 trường không truy được được ghi literal `UNKNOWN`, một số có `LOCAL_GMMAMBA_SPLIT:…` khi chỉ có file converted local.

`split_csv_path` lấy từ config trước. Khi HIER runner chạy, source split bị convert thành output-local file ở `Meta_Ours/run_ours.py:61-81,115-119`; vì file đó không giữ source pathname/hashing, nó không được dùng để bịa provenance. Runner thực tế xuất config/source pathname tại `run_ours.py:617-621`.

### 2.1 Tổng hợp dataset × mode suy ra × verdict

| Dataset | Mode | VALID | VOID_SPLIT | VOID_LS | VOID_UNTRAINED | SMOKE | UNKNOWN |
|---|---|---:|---:|---:|---:|---:|---:|
| TCGA-ESCA | baseline | 5 | 0 | 0 | 0 | 0 | 0 |
| TCGA-ESCA | ier | 5 | 0 | 0 | 0 | 0 | 0 |
| TCGA-ESCA | hier | 5 | 0 | 0 | 0 | 1 | 0 |
| TCGA-ESCA | ACMIL / DSMIL / GMMamba / IBMIL / MambaMIL / TransMIL | 5 each | 0 | 0 | 0 | 0 | 0 |
| TCGA-ESCA | UNKNOWN mode | 0 | 0 | 3 | 0 | 1 | 13 |
| TCGA-ESCA-152 | ACMIL / DSMIL / IBMIL | 0 | 5 each | 0 | 0 | 0 | 0 |
| TCGA-Lung | baseline | 9 | 5 | 0 | 0 | 3 | 0 |
| TCGA-Lung | hier | 2 | 16 | 0 | 0 | 1 | 0 |
| TCGA-Lung | hier_ahgr_untrained | 0 | 0 | 17 | 1 | 0 | 0 |
| TCGA-Lung | ahgr | 0 | 0 | 2 | 0 | 1 | 0 |
| TCGA-Lung | ier | 0 | 0 | 0 | 0 | 1 | 0 |
| TCGA-Lung | ACMIL / DSMIL / GMMamba / IBMIL / MambaMIL / TransMIL | 0 | 5 each | 0 | 0 | 0 | 0 |
| TCGA-Lung | uniform_ctrl | 3 | 1 | 0 | 0 | 0 | 0 |
| TCGA-Lung | UNKNOWN mode | 0 | 0 | 0 | 0 | 0 | 12 |
| TCGA-RCC | uniform_ctrl | 1 | 0 | 0 | 0 | 0 | 0 |
| TCGA-RCC | baseline / hier | 0 | 0 | 0 | 0 | 4 | 0 |

Grand total: **VALID 60; VOID_SPLIT 67; VOID_LS 22; VOID_UNTRAINED 1; SMOKE 12; UNKNOWN 25.** The per-row reason is authoritative for overlapping failures.

### 2.2 Mode derivation and critical provenance defects

Mode is derived from flags—not `method`—following the intended safety idea in `diagnostics/harvest_predictions.py:5-13`. Audit rules differ from its current implementation: `IER + AHGR + gamma_group=0` is always `hier_ahgr_untrained`, never `hier`.

- **All P6 Lung HIER** (`results/p6_lung/…/hier_p3_seed{42,123,456}_fold*`) are `hier_ahgr_untrained`: config example records `group_aux_gamma: 0.0`, `label_smoothing: 0.05`, `use_ahgr: true`, `use_ier_patch: true` at `results/p6_lung/TCGA-Lung/hier_p3_seed42_fold0/config.yaml:10,18,43-45`. Therefore no AHGR-trained claim can use them; primary verdict is `VOID_LS`, with untrained reason retained.
- **Diagnosis Lung is correctly Lung, not ESCA.** `results/diagnosis_lung/diag2_ahgr_only_seed42_fold0/config.yaml:7,24,38,43-45` has Lung feature/split/output, despite `dataset: TCGA-ESCA` at line 2. The inventory uses split/path → `TCGA-Lung`; existing `diagnostics/data/harvest_inventory.csv` lines 138–142 instead labels these runs TCGA-ESCA. This confirms the harvest metadata defect described by the user. The AHGR-only runs are additionally LS=.05 and `VOID_LS`.
- **Canonical HIER f0–f1 have valid split/LS/module config but incorrect `dataset: TCGA-ESCA`.** For example `results/canonical/TCGA-Lung/hier_seed42_fold0/config.yaml:2,7,23,31,51,56-59` says ESCA while source `splits/canonical/TCGA-Lung/fold_0.csv`, Lung features, LS=0, gamma-group=.1, IER/AHGR true. The split path controls dataset classification, but this is a provenance defect. Only f0–f1 have predictions; f2 has checkpoint only.
- **ESCA-152-named direct output paths point to the 156 split in their configs** (inventory row reason). They are `VOID_SPLIT` and cannot support ESCA-152 historical numbers.

## 3. Cái gì còn dùng được (A3)

### 3.1 Full 5-fold matched groups

**Paper-eligible now, subject to all claims being backfilled into the project evidence ledger:**

1. **TCGA-ESCA (156-slide), seed 42, LS=0**: HIER-family baseline, IER, and trained HIER/no-warmup all have folds 0–4, same `splits/TCGA-ESCA/fold_{0..4}.csv`, exact prediction IDs/labels equal to source test rows, and configurations record LS=0. Example baseline source provenance is `results/p5_esca/TCGA-ESCA/baseline_fold0/config.yaml:7,18,38-41`; trained HIER is `abl2_nowarmup_fold*`.
2. **TCGA-ESCA direct baselines:** GMMamba, MambaMIL, ACMIL, DSMIL, TransMIL each have five prediction files with test IDs/labels exactly equal to P5 baseline for all folds. Their per-fold row counts and prevalence are identical: `31/32/31/31/31` and `0.580645161/0.562500000/0.548387097/0.580645161/0.612903226`. Direct config example records actual split path (`results/ACMIL/TCGA-ESCA/fold_0/config.yaml:1-12`), but direct configs do **not** store a `label_smoothing` field. Current uncommitted source diff adds LS flags to ACMIL/TransMIL only (Mục 10); historical configs alone cannot prove LS. Treat direct comparisons as valid for discrimination on matched test data, but do **not** make a calibration claim requiring explicit LS equality without frozen code provenance/command.

**Not paper-eligible as a canonical Lung HIER table:**

- Canonical HIER has only f0–f1 (417 combined predictions), not five folds; canonical IER and uniform have no predictions/config/metrics, only checkpoint artifacts. `scripts/run_canonical_lung.sh:18-31`, `run_canonical_ier.sh:14-31`, `run_canonical_uniform.sh:14-31` specify the correct intended LS=0 protocol, but scripts are plans—not evidence that all runs completed.
- P6 baseline has 5 canonical folds and LS=0. P6 HIER has 3 seeds × five predictions, but all are AHGR-untrained and LS=.05, so they are not a trained-AHGR comparison and calibration is confounded.
- GRACE uniform outputs are f0/f1 only and are diagnostics, not a complete standard HIER uniform-control five-fold family.

### 3.2 Prediction prevalence / test-set cross-check

For ESCA baseline, IER, HIER and the five direct baselines, every fold has exactly identical test slide-ID→label mapping; therefore prevalence is necessarily identical. This directly confirms the user-stated ESCA observation; it is stronger than comparing a rounded uncertainty scalar.

| Dataset / mode family | f0 | f1 | f2 | f3 | f4 | Status |
|---|---:|---:|---:|---:|---:|---|
| ESCA-156: GMMamba, MambaMIL, ACMIL, DSMIL, TransMIL, HIER baseline, IER, trained HIER | .580645161 | .562500000 | .548387097 | .580645161 | .612903226 | identical test IDs and labels all modes |
| Lung canonical P6 baseline | .544186047 | .504950495 | .478672986 | .468292683 | .457142857 | complete reference baseline only |
| Lung canonical trained HIER | .544186047 | .504950495 | — | — | — | only f0–f1 |
| Lung uniform-control diagnostic | .544186047 | .504950495 | — | — | — | only f0–f1; diagnostic |

### 3.3 Paper decision

- **Can write now:** a clearly protocol-labeled **ESCA-156 five-fold** comparison. Safe fully-configured HIER table is baseline vs IER vs HIER/no-warmup at LS=0. The larger table with direct methods is matched by actual prediction split and presumably no LS for historical code paths, but LS is not recorded in their configs; report that limitation.
- **Cannot write now:** a 5-fold canonical Lung HIER comparison, any claim of trained AHGR effect from P6, cross-family pooled Lung statistics, ESCA-152 claims from the current ESCA-152-named direct outputs, or RCC claims across `RCC_Sample` and `TCGA-Kidney`.
- **No multi-seed trained-HIER evidence:** P6 has three full seeds, but each is `gamma_group=0`, LS=.05. It is useful only as an ablation/negative diagnostic, not trained AHGR evidence.

## 4. Trạng thái code AHGR/IER (A4)

### 4.1 AHGRModule.forward — full current function

Source: `Meta_Ours/models/AHGR_module.py:95-156` (unchanged relative to Meta_Ours commit `6779549`, per clean diff on that file).

```python
def forward(self, h: torch.Tensor, return_logits: bool = False, return_aux: bool = False):
    if not self.enabled:
        if return_aux:
            return h, None
        if return_logits:
            return h, None
        return h
    logits, probs, entropy = self.entropy_head(h)
    H_norm = entropy.squeeze(-1)
    if self.use_random_routing:
        H_norm = torch.rand_like(H_norm)
    w = self._compute_weight(H_norm)
    if h.shape[1] > 1:
        w = w / w.mean(dim=1, keepdim=True)
    h_prime = w.unsqueeze(-1) * h
    if return_aux:
        aux = dict(logits=logits, probs=probs, entropy=H_norm, weight=w)
        return h_prime, aux
    if return_logits:
        return h_prime, logits
    return h_prime
```

The weight formula is current at `AHGR_module.py:80-92`:

```python
if self.entropy_mode == "parabola":
    H_eff = 4.0 * H_norm * (1.0 - H_norm)
else:
    H_eff = H_norm
w = 1.0 + (self.alpha + self.beta) * H_eff - self.beta
return w.clamp(self.w_min, self.w_max)
```

**Answer:** yes, it has `w = w / w.mean(dim=1, keepdim=True)` at lines 138–141; it does **not** have a group-dimension softmax. The reweight is scalar per group (`w.unsqueeze(-1) * h`), not a feature vector.

The user-confirmed FP32 identity/invariance finding is consistent with this code and entropy saturation. This audit did not rerun an intervention test and therefore does **not** claim a new mathematical proof that the entire network is identity.

### 4.2 IERPatch.forward — full current function

Source: `Meta_Ours/models/IER_patch.py:81-149` (unchanged vs `6779549`).

```python
def forward(self, x: torch.Tensor, return_aux: bool = True):
    if not self.enabled:
        return (x, None) if return_aux else x
    added_batch = x.dim() == 2
    if added_batch:
        x = x.unsqueeze(0)
    B, N, D = x.shape
    patch_logits, patch_probs, patch_entropy = self.entropy_head(x)
    attn_logits = self.attention(x)
    ent = patch_entropy.detach() if self.detach_entropy else patch_entropy
    if self.use_random_routing:
        ent = torch.rand_like(ent)
    x_rw, W, scale = self.routing(x, ent, attn_logits)
    if added_batch:
        x_rw = x_rw.squeeze(0)
    if not return_aux:
        return x_rw
    if self.aux_pool == "weighted":
        pooled = (W * patch_logits).sum(dim=1)
    else:
        pooled = patch_logits.mean(dim=1)
    aux = dict(
        patch_logits=patch_logits, patch_probs=patch_probs,
        patch_entropy=patch_entropy, patch_weights=W, patch_scale=scale,
        pooled_patch_logits=pooled,
    )
    return x_rw, aux
```

IER generates entropy and attention logits separately (`IER_patch.py:110-121`), then calls `EntropyRouting(x, ent, attn_logits)`. It returns scalar `patch_scale [B,N,1]` and reweighted **features** `x_rw [B,N,D]`; it is not a vector channel gate and does not multiply attention logits directly in this method.

### 4.3 AHGR path and downstream aggregation

Current training path is `Meta_Ours/core_ours.py:357-400`:

```python
if use_ier:
    feat, aux = ier_patch_module(feat, return_aux=True)
h = basedmodel(feat, first=True)
group_embeddings.append(h)
h_all = torch.cat(group_embeddings, dim=1)
if use_ahgr:
    h_all, ahgr_aux = ahgr_module(h_all, return_aux=True)
for i in range(h_all.shape[1]):
    memory.msg_states.append(h_all[:, i:i+1, :])
x = torch.stack(memory.msg_states, dim=1).view(1, -1, 1, 512)
group_super_features = super_token_model.stoken_forward(x)
W_dict = classifymodel(group_super_features)
```

CSS source `GMMamba/GMMamba/models/CSS.py:23-43` applies max pooling, `bmm`, softmax affinity, MultiheadAttention, and residual addition:

```python
max_super_feature, _ = x.max(dim=1, keepdim=True)
affinity_matrix = torch.bmm(x, max_super_feature.transpose(1, 2))
affinity_matrix = F.softmax(affinity_matrix, dim=1)
cross_super_feature = torch.bmm(affinity_matrix.transpose(1, 2), x)
refined_features, _ = self.stoken_refine(...)
super_features = (matrix_MHA_super_feature + cross_super_feature).view(1,-1,512)
```

There is **no `LayerNorm`, `RMSNorm`, or `F.normalize` in `CSS_block.stoken_forward`**. That absence does not prove AHGR has an effect or is identity: MHA and classifier can still attenuate or amplify it. `GMMamba/GMMamba/models/IMM.py` is currently dirty and has a LayerNorm in its fallback, so exact historical runtime comparability is additionally uncertain (Mục 10).

### 4.4 Auxiliary loss — pooled slide-label CE confirmed

Current source `Meta_Ours/core_ours.py:413-440`:

```python
if use_ahgr and gamma_group > 0 and group_logits_list:
    stacked_g = torch.cat(group_logits_list, dim=0)   # [G, C]
    pooled_g  = stacked_g.mean(dim=0, keepdim=True)   # [1, C]
    group_loss = F.cross_entropy(pooled_g.float(), label)
else:
    group_loss = torch.tensor(0.0, device=device)

if use_ier and gamma_patch > 0 and patch_aux_list:
    group_pooled = [a['pooled_patch_logits'] for a in patch_aux_list if a is not None]
    if group_pooled:
        stacked_p = torch.stack(group_pooled, dim=0)  # [G, 1, C]
        pooled_p  = stacked_p.mean(dim=0).squeeze(0)
        if pooled_p.dim() == 1:
            pooled_p = pooled_p.unsqueeze(0)
        patch_loss = F.cross_entropy(pooled_p.float(), label)
```

So both branches mean-pool logits across groups before exactly one CE against the slide label. It is **not per-group/per-patch CE**. The loss is applied at `core_ours.py:449-455`, but that current block includes uncommitted GRACE terms; historical HIER corresponds to slide + gamma-group + gamma-patch + entropy regularizer.

### 4.5 Literal current `run_ours.py --help` parameter list

Command was `CUDA_VISIBLE_DEVICES='' PYTHONPATH=… python Meta_Ours/run_ours.py --help`; it only imported CLI code and did not train/use GPU. Required args and the relevant full flag list are exactly the parser at `Meta_Ours/run_ours.py:636-760`:

```text
--fold --split_csv --feature_dir --output_dir
--dataset --n_classes --num_subbags --mask_ratio
--epoch --seed --num_workers --label_smoothing --entropy_reg_weight
--use_ier_patch --patch_alpha --patch_tau --patch_entropy_mode
--patch_w_min --patch_w_max --patch_aux_gamma
--use_ahgr --use_hard_group_reweight --group_alpha --group_beta
--group_w_min --group_w_max --group_tau --group_entropy_mode
--group_aux_gamma --aux_warmup_epochs
--use_swa --swa_start --swa_lr --use_warm_restarts --t0 --t_mult
--use_random_routing
--use_grace --grace_mode --grace_lambda_unc --grace_tau
--grace_warmup_epochs --grace_alpha_floor --grace_base_ce_weight
--grace_control {none,random_reliability,reversed_reliability,uniform,no_unc_loss}
--grace_routing {off,on} --grace_beta --grace_beta_ramp_epochs
--grace_eps --grace_log_diagnostics --grace_export_group_diagnostics
```

The actual help confirms `--label_smoothing` default 0, `--patch_aux_gamma` default .01, `--group_aux_gamma` default .01 and the displayed grace controls. Source-specific help text is at `run_ours.py:654-675,678-698,720-749`.

## 5. Trạng thái code trong `diagnostics/` (A5)

### 5.1 Diff availability

`git status --porcelain` reports all three files as untracked:

```text
?? diagnostics/harvest_predictions.py
?? diagnostics/mil_stats.py
?? diagnostics/run_analysis.py
```

Therefore **there is no Git-original version in this repository to diff against**. A `git diff` cannot be manufactured for untracked files. Current content is audited below; author and reason are **UNKNOWN** unless documentary evidence exists.

- `mil_stats.py:1-455` supplies binary metrics, DeLong, patient-cluster bootstrap, TOST, calibration, Brier, risk-coverage, Holm. It is current-untracked.
- `run_analysis.py:170-212` contains the user-identified `required_modes` change:

```python
def integrity_gate(allp: pd.DataFrame, out_dir: str, required_modes: list = None):
    ...
    available_modes = sorted(gds["mode"].unique())
    if required_modes:
        modes = required_modes
    else:
        modes = available_modes
```

This change is potentially useful for a predeclared target family, but it can also hide available modes if used without disclosure. Existing `analysis*` summaries do not record `required_modes`, so their exact gate inputs are **UNKNOWN**.
- `harvest_predictions.py:149-156` currently contains the user-identified bad merge:

```python
("hier", lambda c, p: _ier(c) and _ahgr(c) and _gg(c) == 0.0 and "p6_lung" in p.lower()),
("hier", lambda c, p: "p5_esca" in p.lower() and "abl2_nowarmup" in p.lower()),
("UNRESOLVED", lambda c, p: _ier(c) and _ahgr(c) and _gg(c) == 0.0),
("hier", lambda c, p: _ier(c) and _ahgr(c) and _gg(c) > 0.0),
```

The first rule mislabeled P6 `gamma_group=0` runs as `hier`; this audit corrects that in the inventory as `hier_ahgr_untrained`. The P5 path-specific rule labels `abl2_nowarmup` as HIER despite its config gamma-group=.01; that label is mechanically consistent with trained HIER but should retain its explicit no-warmup variant name in any table.

### 5.2 Existing `analysis*` directories

| Directory | mtime | `SUMMARY.md` line 3 | Dataset line | Trust |
|---|---|---|---|---|
| `diagnostics/analysis/` | 2026-07-30 01:21 | `run_analysis.py | n_boot=2000 | margin AUROC=0.02` | ESCA + Lung, 63 runs | Secondary only: mode/source metadata not frozen in summary. |
| `diagnostics/analysis_esca_clean/` | 2026-07-30 02:41 | same | ESCA + Lung, 63 runs | Name conflicts with summary dataset line; provenance of `pred_dir` UNKNOWN. |
| `diagnostics/analysis_lung_clean/` | 2026-07-30 03:02 | same | ESCA + Lung, 63 runs | Latest by directory mtime, but still summary does not record `pred_dir`, manifest or `required_modes`; not authoritative. |

All first lines are `# SUMMARY — phân tích thống kê HIER-MIL`; all line 3 only gives bootstrap/margin, no command path. `run_analysis.py` normally requires `--pred_dir` at `:545-563`, but the output summary omits it. None is “most trustworthy” enough to override raw run configs/predictions in this audit.

### 5.3 Diagnostic prediction stores

| Directory | mtime | CSV count | Provenance finding |
|---|---|---:|---|
| `diagnostics/data/predictions_broken/` | 2026-07-30 01:38 | 39 | Historical broken harvest; not used. |
| `diagnostics/data/predictions_v2/` | 2026-07-30 02:54 | 64 | Produced by `harvest_predictions.py` inference + `harvest_manifest.csv`; secondary only. |

`harvest_predictions.py:334-414` does collision hard-stops and writes a manifest, which is a useful safety feature. But it derives dataset from path before config (`:234-253`) and current mode rules have the P6 untrained merge above. The manifest correctly reflects diagnosis-Lung AHGR paths under `TCGA-Lung` for rows 52–53, but `harvest_inventory.csv` still had the stale config labels. Do not use a harvested filename as primary provenance.

## 6. Đối chiếu báo cáo cũ (A6)

Reports read: `reports/audits/OFFICIAL_PRE_GRACE_RESULTS.md` and `reports/audits/GRACE_MIL_Q1_READINESS_AUDIT_V2.md`. They are historical audit documents, not replacement raw evidence.

| Con số / block trong báo cáo cũ | Nguồn claimed | Local trace / config finding | A2 verdict | Còn dùng được? |
|---|---|---|---|---|
| Legacy Lung GMMamba AUROC 96.80; Ours 97.05 (`OFFICIAL…:74-92`) | `results/GMMamba/TCGA-Lung` and `results/Ours-GMMamba/TCGA-Lung` | GMMamba dirs exist but use root 647 → VOID_SPLIT; Ours-GMMamba directory missing | VOID_SPLIT / UNKNOWN | **NO** |
| Legacy ESCA-152 GMMamba 98.83; Ours 99.47 (`OFFICIAL…:102-123`) | GMMamba + Ours ESCA-152 | GMMamba ESCA-152 dirs exist but configs point to ESCA-156; Ours directory missing | VOID_SPLIT / UNKNOWN | **NO** |
| P1 Lung baseline 94.65, AHGR 93.98, IER 95.52, HIER 96.12 (`OFFICIAL…:133-161`) | `results/p1_baselines/...` | `results/p1_baselines` absent; no archive hit | UNKNOWN locally unreproducible | **NO** |
| P2 fold-0 ablations 0.9705–0.9842 (`OFFICIAL…:165-190`) | `results/p2_ablations` | Artifacts exist but root Lung 647; one fold only | VOID_SPLIT | **NO for paper comparison**; diagnostic history only |
| P6 RCC baseline 98.14, P3 98.31, ensemble 98.84 (`OFFICIAL…:193-216`) | `results/p6_rcc/...` | directory absent; current RCC results are different GRACE/smoke family | UNKNOWN | **NO** |
| P6 Lung baseline 95.09, P3 seed42 93.57, ensemble 95.29 (`OFFICIAL…:220-243`) | `results/p6_lung` | baseline has canonical 1,043 and LS0; P3 HIER: LS=.05 + gamma-group=0; ensemble summary absent | baseline VALID; HIER VOID_LS/untrained | **Baseline only diagnostic reference; no trained-HIER claim** |
| P5 ESCA baseline 94.82, nowarmup 94.45 (`OFFICIAL…:247-264`) | `results/p5_esca` | five raw predictions/configs present; 156 split, LS0, exact test matching | VALID | **YES**, protocol-label it P5/ESCA-156 |
| GRACE learned routing / no-routing / uniform f0 values (`GRACE…:1158-1294`) | `results/grace_m4_lung_fold0/...` | outputs/provenance present, same f0 canonical split, but not five folds; some path names are intentionally excluded from harvest | VALID in inventory except test/smoke labels; no 5-fold | **Diagnostic only** |

**Retraction/quarantine count:** at least four P1 Lung headline rows must be withdrawn from locally reproducible claims; both legacy direct rows cannot be traced to complete local source pairs; P6 HIER must be quarantined as trained-AHGR evidence. P5 ESCA remains locally traceable and matched.

## 7. Công việc còn lại (A7)

### 7.1 Canonical Lung, LS=0 target matrix

| Mode | Existing usable canonical coverage | Missing fold-runs | Why |
|---|---|---:|---|
| Baseline | f0–f4 P6 baseline, LS0 | 0 | complete canonical baseline |
| IER | none with prediction-bearing canonical run | 5 | canonical IER f0 checkpoint exists but has no config/metrics/predictions |
| HIER, gamma-group>0 | canonical f0–f1 | 3 | f2 checkpoint has no outputs; f3–f4 absent |
| uniform_ctrl | none as a complete canonical standard family | 5 | canonical uniform f0 has checkpoint only; GRACE uniform is a different diagnostic family |
| ACMIL | canonical f0 only | 5 for strict frozen rerun | f0 output exists, but full five-fold absent; rerun all 5 to guarantee exact LS=0/command provenance |
| DSMIL | canonical f0 only | 5 for strict frozen rerun | same |
| TransMIL | none | 5 | none |

Total **28**. If retaining canonical ACMIL/DSMIL f0 after independently freezing command/code provenance, incremental count would be 26; this report uses the stricter user-requested canonical LS=0 matrix and counts all five reruns for those modes.

For ESCA, baseline/IER/HIER are already complete on ESCA-156, LS=0. A full same-family uniform-control is absent (5 required if desired); no split repair is needed. Direct baseline LS provenance should be frozen before calibration comparisons.

### 7.2 GPU-hour estimate

**UNKNOWN, not estimated.** The sampled `train.log` files contain epoch metric lines but no timestamp start/end, elapsed duration, or GPU-time field. The only available file mtimes—e.g., P6 baseline f0 `2026-07-01 04:52:19` and P6 HIER f0 `2026-07-02 05:58:17`—do not measure duration and cannot be used as a substitute. There are 211 `train.log` files, but none sampled exposed parseable duration. A future run launcher must log ISO start/end and GPU identity to make this computable.

## 8. Hạ tầng (A8)

Read-only check at audit time:

```text
GPU 0: NVIDIA GeForce RTX 4090, 24564 MiB total, 11861 MiB used, 92% utilization
Filesystem /: 915G total, 811G used, 58G free, 94% used
results/: 8.7G
prediction/test_prediction files: 187; zero-byte: 0
metrics.json files: 211; invalid JSON: 0
```

No GPU process was launched by this audit. GPU is actively busy; do not schedule compute without explicit user authorization and disk cleanup planning.

## 9. UNKNOWN — những gì không xác định được và vì sao

1. **Exact historical code commit for every result:** configs do not record Git SHA; root and Meta worktrees are dirty. Current source must not be assumed to have produced old artifacts.
2. **Original versions / diffs for diagnostics scripts:** all three requested diagnostics files are untracked, so Git has no baseline.
3. **Exact `required_modes`, `pred_dir`, and manifest passed to existing analysis directories:** summaries omit command invocation.
4. **GPU-h remaining:** no trustworthy elapsed timestamps.
5. **P1/P6 RCC/legacy Ours source artifacts:** expected directories are absent locally and no P1 archive was found.
6. **Direct baseline label smoothing fields:** direct output configs omit LS. Matched test set is verified; exact historical loss option is not recorded per run.
7. **Whether canonical split was generated by a formal stratified algorithm:** membership/OOF/patient-disjointness are verified, creator algorithm metadata is not present in the CSV.
8. **RCC Sample intended purpose:** it is only 60 slides and misses 30 from OOF test coverage; whether that was deliberate subset testing is not encoded.

## 10. Những thay đổi đã có trong worktree trước / trạng thái hiện tại

> This section reports observed diffs and untracked files, not actor attribution. **Author is UNKNOWN** for every change because Git diff/status does not identify who made it. Audit start already had a materially dirty worktree. This audit created only `audit/run_inventory.csv` and this report (then package in the final step).

### 10.1 User-identified diagnostics edits

No Git diff is available because all files are untracked. The exact current code is shown in Mục 5. The two identified effects are:

```diff
# current diagnostics/run_analysis.py:170
- integrity_gate(allp, out_dir)
+ integrity_gate(allp, out_dir, required_modes: list = None)
...
+ if required_modes:
+     modes = required_modes
+ else:
+     modes = available_modes
```

```diff
# current diagnostics/harvest_predictions.py:149-152
+ ("hier", lambda c, p: _ier(c) and _ahgr(c) and _gg(c) == 0.0 and "p6_lung" in p.lower()),
+ ("UNRESOLVED", lambda c, p: _ier(c) and _ahgr(c) and _gg(c) == 0.0),
+ ("hier", lambda c, p: _ier(c) and _ahgr(c) and _gg(c) > 0.0),
```

The first P6 rule is inconsistent with the requested audit taxonomy: it collapses `hier_ahgr_untrained` into `hier`. This audit does not modify it; `run_inventory.csv` corrects the classification independently.

### 10.2 Root tracked modifications relevant to comparability

1. `GMMamba/GMMamba/models/IMM.py` (69-line diff): moved `SRMambaFallback` to module scope and changed native import from project-local `mamba.mamba_ssm` classes to `mamba_ssm.Mamba`, falling back on ImportError. Excerpt:

```diff
- from mamba.mamba_ssm import SRMamba
- from mamba.mamba_ssm import BiMamba
- from mamba.mamba_ssm import Mamba
+ try:
+     from mamba_ssm import Mamba
+     SRMamba = Mamba
+     BiMamba = Mamba
+ except ImportError:
+     BiMamba = SRMambaFallback
+     Mamba = SRMambaFallback
+     SRMamba = SRMambaFallback
```

This affects backbone/runtime comparability if runs depended on a different backend.

2. `ACMIL/ACMIL/run_esca.py` and `TransMIL/TransMIL/run_esca.py`: add `--label_smoothing/--ls` and pass it to `CrossEntropyLoss`. Exact observed diff:

```diff
+ parser.add_argument("--label_smoothing", "--ls", type=float, default=0.0)
- criterion = nn.CrossEntropyLoss()
+ criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
```

Thus current code defaults to 0; it does not retroactively add LS provenance to prior configs.

3. `splits/TCGA-Lung/fold_{0..4}.csv`: each has **648 additions / 648 deletions** in current root diff. These 647-slide files are noncanonical anyway; changes prevent treating current working-tree version as immutable historic evidence.

4. Root also contains numerous tracked deletions (historical DAY1 reports, root copies of OFFICIAL/GRACE reports, scripts, README, `conference_101719.*`) and a dirty `dsmil-wsi` gitlink. Copies of key reports exist under `reports/audits/`, but deletion means older root file paths cannot be assumed available.

### 10.3 Meta_Ours dirty state relative to `6779549`

Status:

```text
M core_ours.py
M run_ours.py
M tests/run_p0_verify.py
M tests/smoke_test_hier.py
M utils/createmode.py
?? models/calibration_loss.py
?? models/focal_loss.py
?? models/grace.py
?? predict_candidate_e_fold.py
?? train_candidate_e_fold.py
?? tests/test_candidate_e_calibration.py
?? tests/test_candidate_e_trainer_contract.py
?? tests/test_grace_loss.py
```

Diff stat: **430 additions / 23 deletions** across five tracked files.

- `core_ours.py` and `run_ours.py`: GRACE loss/routing/config/prediction diagnostics added; current source lines `core_ours.py:442-455` and `run_ours.py:720-749` are not part of committed HIER baseline.
- `utils/createmode.py` current diff changes `create_model(args)` and hard `.cuda()` calls to optional device / `.to(device)`:

```diff
-def create_model(args):
+def create_model(args, device=None):
...
- basedmodel = model.cuda()
+ basedmodel = model.to(device)
```

- `tests/run_p0_verify.py`: group aux logits changed from `[1,G,C]` append to selecting `[:,0,:]`.
- `tests/smoke_test_hier.py`: imports GRACE and adds 59 lines of GRACE Phase-A test.

`AHGR_module.py` and `IER_patch.py` show no diff vs Meta commit `6779549`; therefore their code excerpts in Mục 4 are stable relative to that snapshot.

---

## Final conclusion

The project has **one immediately defensible evidence family: TCGA-ESCA-156 matched five-fold outputs**, especially baseline/IER/HIER at LS=0. Canonical Lung split itself is valid, but **there is not yet a complete trained-HIER canonical Lung comparison**. All 647-Lung comparisons are void by the frozen cohort decision; P6 “HIER” runs cannot support AHGR training because `gamma_group=0` and are LS-confounded; historical P1/P6 RCC and legacy Ours figures are not locally reproducible from their claimed artifacts.

The next paper-safe action is not training: freeze the ESCA-156 table provenance and repair/complete the evidence ledger. Any later compute should be a separately authorized canonical-Lung, LS=0, command+commit+duration-logged matrix.
