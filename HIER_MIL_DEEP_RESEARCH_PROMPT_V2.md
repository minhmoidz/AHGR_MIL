# HIER-MIL Deep Research Prompt (V2 — honest & protocol-frozen)

> Tài liệu này mô tả **chính xác** kiến trúc HIER-MIL, protocol chuẩn hoá (FROZEN 2026-07-30), và **kết quả trung thực hiện tại** trên split canonical. Mục tiêu: nhờ một agent deep-research (bên ngoài) phân tích **liệu có phương án tăng contribution khả thi (về cơ chế / loss / kiến trúc / protocol) cho method paper Q1**, hay phải pivot xuống analysis/MID-Q2. Yêu cầu **trung thực với bằng chứng** — hiện tại mọi thứ nói "learned routing ≈ uniform control" và "HIER ≈ baseline" trên TCGA-Lung.

---

## 1. Mục tiêu prompt này

Mô hình **HIER-MIL** = backbone **GMMamba** (Mamba-based, hiện đại, backend vốn đã mạnh) + hai module tự nghĩ là **IERPatch** (reweighting cấp patch) và **AHGR** (reweighting cấp group theo entropy). Tôi đã chuẩn hoá protocol và có bằng chứng 5-fold trên **TCGA-Lung** (1043 slide, canonical) và **TCGA-ESCA** (hỗ trợ). Vấn đề hiện trạng:

1. **Learned routing KHÔNG beat identity/uniform control** (bật reweight nhưng weight cưỡng bức = 1) — chứng minh bằng TOST equivalence.
2. Trên TCGA-Lung: **baseline ≈ hier ≈ ier** về AUROC; HIER beat baseline nhẹ (0.9413 vs 0.9393) nhưng nằm *trong* margin tương đương.
3. GMMamba thuần đã ~0.94 → cộng IER/AHGR khó có delta có ý nghĩa.

**Câu hỏi lớn cho bạn (deep-research):**
> HIER-MIL (GMMamba + IERPatch + AHGR) có thể sửa gì về mechanism / loss / architecture / protocol để cưỡng được **delta có ý nghĩa, replicable, và NOVEL** so với backbone GMMamba và so với baseline (TransMIL, DSMIL, ACMIL, MambaMIL, IBMIL)? Nếu không, lộ trình pivot xuống phân tích (MID/Q2) nào là trung thực nhất?

Cấm đề xuất "chạy nhiều seed khác nhau co tới khi có delta" — seed variance đã cao; cần **cơ chế có lập luận**, không phải metadata tricks.

---

## 2. Kiến trúc HIER-MIL (factsheet)

```
Slide H5 features (UNI2-h, 1536-D), grouping KMeans theo coord → G groups
   ▼
[IERPatch] (--use_ier_patch)
   Input  [G, N_p, D]        # N_p patches/group
   Patch-level attention → reweight patches
   Aux loss: patch-level CE  (target_γ_patch)
   Output: reweighted patch features
   ▼
[IMM] instance-level MIL encoder → [G, D] group embeddings   (h: [1, G, D])
   ▼
[AHGR] (--use_ahgr)
   MultiClassEntropyHead φ: Linear(D, C) → group logits z [1,G,C]
   p = softmax(z/τ); H_norm = ShannonEnt(p)/log(C) ∈ [0,1]
   w_g = clamp(1 + (α+β)·H_norm − β, w_min, w_max)   # α=0.5, β=0.3, [0.5,2.0]
   Chuẩn hoá: w = w / w.mean(dim=1)  (mean=1 → không thổi scale vector trung bình)
   identity_mode: buộc w_eff = 1 (h_prime = h) nhưng vẫn cho entropy_head học + aux loss → TỪ ĐÂY CÓ "identity control"
   h' = w_eff · h   [1, G, D]
   Aux loss: pooled-group CE = CE(mean_g φ(h_g), slide_label)   # KHÔNG phải per-group CE (tránh label noise cho nhóm mô bình thường)
   entropy_mode: "linear" (mặc định) | "parabola" g(H)=4H(1−H)
   ▼
[CSS] (Clustered Super Token) → super tokens
   ▼
Classifier → slide logits
```

**Loss tổng** (`core_ours.py`):
```
L = CE_slide + γ_group·(AHGR pooled-group CE) + γ_patch·(IERPatch patch CE)
γ_eff = target_γ · min(1, epoch/aux_warmup); target_γ_group=0.01, target_γ_patch=0.01, aux_warmup=5
```

**Quan trọng về "identity control"**: AHGR có flag `identity_mode`. Khi bật, entropy head vẫn học + vẫn có aux loss và logging, NHƯNG weight áp dụng lên h bị cưỡng = 1 (pass-through). Đây là meticulous control giúp hỏi đúng câu: *"Có học routing thực sự hiệu quả hơn cùng điều kiện đó nhưng KHÔNG rweight?"* — và câu trả lời trên Lung là **không thêm gì**.

**Thông số training chuẩn (canonical, đã đóng băng):**
- AdamW, lr=1e-4, wd=1e-5, CosineAnnealing, batch=1 (slide), 100 epoch, early stop patience≈20, seed 42, label_smoothing=0.0.
- Split: `splits/canonical/TCGA-Lung/` và `TCGA-ESCA/` — patient-stratified 5-fold CV, **1043 slide** TCGA-Lung. Không dùng 647-split cũ (loại patient filter tương quan label → AUROC không so sánh được).

---

## 3. Kết quả trung thực hiện tại (5-fold, canonical, patient-level)

Nguồn: `diagnostics/analysis_ladder_logit/SUMMARY.md` (TOST bootstrap n=2000, margin_auroc=0.02).

**TCGA-Lung (n=1043):**
| mode     | AUROC | AUROC 90%CI (thấp–cao) | ECE   | Brier |
|----------|-------|-------------------------|-------|-------|
| baseline | 0.9393 | 0.9203–0.9557           | 0.0963| 0.0937|
| **hier** | **0.9413** | 0.9241–0.9567           | 0.0891| 0.0886|
| ier      | 0.9317 | 0.9112–0.9504           | 0.0961| 0.0950|

**Equivalence (TOST, margin ±0.02):**
- baseline vs hier: Δ = −0.0023, **p_tost = 0.005** → **TƯƠNG ĐƯƠNG thống kê** (learned routing KHÔNG thêm gì về ranking).
- baseline vs ier: Δ = +0.0072, **thiếu power** (min_detectable_margin 0.021) → không kết luận.
- hier vs ier: Δ = +0.0096, thiếu power (0.020).
- Sau hiệu chỉnh Holm: **không cặp nào khác biệt có ý nghĩa** (đây cũng nên report thẳng, đừng giấu).

**Brier decomposition (Lung):**
- baseline: BS 0.0937 = Rel 0.0095 − Res 0.1674 + Unc 0.2499
- hier:     BS 0.0886 = Rel 0.0069 − Res 0.1740
- ier:      BS 0.0950 = Rel 0.0061 − Res 0.1713

→ Trên Lung, **HIER cải thiện nhẹ calibration (ECE/Brier/reliability/resolution)** nhưng **không cải thiện ranking (AUROC)**, và delta ranking không đủ power. Baseline (GMMamba thuần) đã quá mạnh.

**TCGA-ESCA:** supportive block, 5 fold sạch — mạnh hơn so với Lung. Xem `diagnostics/analysis_ladder_logit/`.

---

## 4. Những hằng loãng research của tôi (đừng làm lại)

Từ audit (`research_os/research_direction.md` + GRACE-MIL audit):
- **Uniform identity-control BEAT learned routing** trên Lung fold0 → routing học được không giúp.
- **Multi-seed variance trên Lung cao** (seed 42/123/456) → khó khẳng định bền.
- **GRACE-Reg (aux loss regularizer)** trước đây **FAIL** ranking gate trên Lung → aux-only cũng không tự động thắng.
- **HIER work ESCA nhưng không Lung** → dataset-dependent, chưa có cơ chế giải thích tốt.
- **Validation-only temperature scaling** beat mọi "calibration gain" train-time → mọi claim calibration phải loại trừ TS-only trước.

---

## 5. Delimiter của bạn (deep-research) — trả về

1. **Prior-art review** (cite paper thực): ai đã đề xuất (a) entropy-based group reweighting trong MIL, (b) patch-level attention reweight như IER, (c) hierarchical/clustered-super-token MIL, (d) kết hợp cùng Mamba/MIL? → HIER-MIL (GMMamba + IER + AHGR) **thực sự novel ở chỗ nào**?
2. **Bảng 3–5 hướng sửa cụ thể**, mỗi hướng: cơ chế / vì sao có thể tạo delta khả dĩ so với backbone-strong, chi phí compute, rủi ro prior-art, mức tin sẽ thắng (0–100) + căn cứ.
3. **Kết luận tiếp hay pivot**: tiếp (method Q1) hay xoay xuống phân tích (MID/Q2)? Nếu xoay, khung paper phân tích "protocol-aware reliability + negative evidence" khả thi thể nào.
4. Nêu rõ **với bằng chứng hiện tại**, câu "HIER cải thiện selective prediction/risk-coverage trên Lung" có được phép nói hay không (cần evidence + AURC/risk-coverage nào).

---

## 6. Ràng buộc trung thực (CẤM)

- KHÔNG claim "HIER consistently beats GMMamba" — Lung nói non-inferior.
- KHÔNG claim novelty trước prior-art check.
- KHÔNG claim calibration cải thiện khi chưa loại TNG (validation-only temperature scaling).
- KHÔNG dùng 647-split để so sánh (chỉ dùng canonical 1043).
- KHÔNG đề xuất metric tricks / multi-seed tới game delta. Chỉ có mechanism.
- Đừng thiếu chi tiết: nếu cần chạy thêm x lược để chắc delta, tôi có config full ở `Meta_Ours/` và feature đã lưu `data/TCGA-Lung/all_features/`, split canonical sẵn.