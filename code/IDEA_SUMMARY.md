# Idea Summary: AHGR-v2 for GMMamba
**Date:** 2026-05-10
**Status:** Design complete, implementation pending

---

## Problem Statement

GMMamba groups WSI patches into G spatial regions and encodes each as a single vector h_i via IMM.
The Cross-Slide Summarization (CSS) block then selects the single highest-magnitude group as a
query for cross-attention aggregation (max-pool, CSS.py line 31). Because IMM training reinforces
easy groups (homogeneous tissue) to produce higher-magnitude representations, the max-pool is
systematically biased toward easy groups. Hard groups (heterogeneous, diagnostically informative
tissue boundaries) contribute near-zero affinity to the final slide representation.
No per-group logits exist anywhere in GMMamba, so this bias is invisible to the training loop.

---

## Proposed Method: Adaptive Hard Group Reweighting (AHGR-v2)

Add a shared auxiliary linear head phi: R^512 -> R^C applied to each h_i before CSS.
Compute per-group entropy from the auxiliary logits and use it to reweight h_i:

    z_i = phi(h_i)                            [auxiliary head, phi: R^512 -> R^C]
    H_i^norm = (-sum_c softmax(z_i)[c] * log softmax(z_i)[c]) / log(C)
    w_i = clamp(1 + (alpha+beta)*H_i^norm - beta, w_min, w_max)
    h_i_prime = w_i * h_i

Hard groups (high entropy, H_i^norm -> 1) get w_i up to w_max=2.0.
Easy groups (low entropy, H_i^norm -> 0) get w_i as low as w_min=0.5.
Reweighted {h_i_prime} pass to CSS, shifting the max-pool query away from easy groups.

Training loss:
    L = CrossEntropy(f_slide(CSS({h_i_prime})), y)
      + gamma * (1/G) * sum_i CrossEntropy(z_i, y)

gamma=0.01 ensures phi receives direct supervision and produces meaningful entropy estimates.

---

## Intervention Point

File: /workspace/Ours-GMMamba/core_ours.py
Location: Inside train_function group loop, BETWEEN lines 144 and 145

    h = basedmodel(features_group[patch_step], first=True)  # existing
    h, z_i = ahgr_module(h, return_logits=True)              # INSERT
    group_logits_list.append(z_i)                             # INSERT
    memory.msg_states.append(h)                              # existing

New file to create: /workspace/Ours-GMMamba/models/AHGR_module.py
  - Class AHGRModule(nn.Module)
  - Parameters: embed_dim=512, n_classes, alpha, beta, w_min, w_max, enabled
  - forward(h, return_logits=False): h: [1,1,512] -> h_prime: [1,1,512]

---

## Expected Improvement and Validation

Expected effect on CSS bias: With alpha=0.5, beta=0.3, w_max=2.0:
  w_hard=1.5, w_easy=0.7. For CSS max-pool to still select easy group,
  IMM would need to amplify easy-group norms by >2.14x (measured raw gap is 1.18x).
  Under realistic training (gap grows to ~1.4x), reweighting reliably flips max-pool selection.

Primary validation metric: AUC on TCGA-Lung 5-fold cross-validation.
ESCA AUC is near-ceiling (99.2%); Lung is the discriminating test.

Smoke test: fold 0, 3 epochs, verify no exception + loss decreasing.
Baseline reproduction: fold 0, 100 epochs, use_hard_group_reweight=False, must match
  published GMMamba AUC within +/-0.01.
Main comparison: fold 0, 100 epochs, AHGR enabled. Acceptance: delta_AUC > -0.01.

---

## Files to Create

| File | Purpose |
|------|---------|
| /workspace/Ours-GMMamba/models/AHGR_module.py | AHGRModule class (~30 lines) |
| /workspace/Ours-GMMamba/core_ours.py | Modified training loop (4 insertions) |
| /workspace/Ours-GMMamba/run_ours.py | Argument parser + main runner |
| /workspace/Ours-GMMamba/RESEARCH_SYNTHESIS.md | This document (detailed version) |

---

## Key Risks and Mitigations

| Risk | Mitigation |
|------|------------|
| phi not trained (detach=True + gamma=0) | Use detach=False OR require gamma>0 |
| w_max=1.5 insufficient if IMM gap > 2.14x | Use w_max=2.0 (revised default) |
| ESCA too small for aux head | gamma=0.01 mild; clamp prevents explosion |
| Method is no-op if std(w_i)<0.05 | Monitor; reduce tau to 0.5 if flat |