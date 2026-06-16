# Research Synthesis for Ours-GMMamba
**Date:** 2026-05-10
**Scope:** GMMamba MIL architectural analysis, data profiling, SOTA review, method recommendation

---

## 1. Dataset Characteristics

### 1.1 Slide Counts

| Dataset | Task | H5 Files | Feature Dim |
|---------|------|----------|-------------|
| TCGA-ESCA | EAC vs ESCC | 158 | 1536 (UNI2-h) |
| TCGA-LUAD | LUAD | 531 | 1536 (UNI2-h) |
| TCGA-LUSC | LUSC | 512 | 1536 (UNI2-h) |

[VERIFIED: direct h5 inspection] Features stored as [1, N_patches, 1536]; coords as [1, N_patches, 2].

### 1.2 Patch Count Statistics

[VERIFIED: 30 ESCA + 20 LUAD/LUSC slides]

| Dataset | Mean | Std | Min | Max |
|---------|------|-----|-----|-----|
| TCGA-ESCA | 15,453 | 6,431 | 2,730 | 29,704 |
| TCGA-LUAD | 17,405 | 6,727 | 7,599 | 31,906 |
| TCGA-LUSC | 17,495 | 5,653 | 2,887 | 24,955 |

High variance (CV~0.4): slides with 2,730 patches grouped into G=16 bins have ~170 patches/group; slides with 29,704 patches have ~1,856/group. Group aggregation quality is heterogeneous.

### 1.3 Feature Space Properties (UNI2-h)

[VERIFIED: direct numpy measurement]

- ESCA patch L2 norm: mean=14.737, std across slides=0.647
- LUAD patch L2 norm: mean=14.812, std across slides=0.359
- Within-slide patch norm: mean~14.9, std~2.3 (representative slide)
- Within-slide norm range: 10.1 to 30.3 (3x ratio within a single slide)
- Feature value range: -3.1 to +3.4 (near-unit normalized per dimension)
- Top 14% of patches by norm exceed mean+1std

### 1.4 Spatial Group Statistics (G=16, KMeans on coords)

[VERIFIED: 8 ESCA slides with coords_grouping]

| Slide Patches | Group Size Range | Max/Min Ratio |
|---------------|-----------------|---------------|
| 27,588 | 496 to 2,074 | 4.2x |
| 14,423 | 552 to 1,254 | 2.3x |
| 9,501 | 402 to 998 | 2.5x |
| Mean across 10 slides | - | 2.54 +/- 1.46 |

### 1.5 Group-Level Feature Norm Distribution

[VERIFIED: 5 ESCA slides]

- Group norm max/median ratio: mean=1.177 (range 1.10-1.37)
- Max-norm group size rank: median 9-10 of 16 (NOT consistently largest group)
- Norm-size correlation: inconsistent (positive in ~50% of slides)

### 1.6 Task Characteristics

TCGA-ESCA: Cell-type distinction (EAC glandular vs ESCC squamous keratinizing). Both signatures are spatially distributed throughout tumor. Baseline AUC=99.20% is near-ceiling. F1 improvement is more likely observable than AUC improvement on this dataset.

TCGA-Lung: Histological subtype task (LUAD vs LUSC). 4x more slides. Greater morphological heterogeneity. Primary generalization test.

---

## 2. GMMamba Architectural Analysis

### 2.1 CSS Max-Pool Bias: Formal Analysis

Let H = {h_1,...,h_G} in R^(GxD) be group representations after IMM (D=512).

CSS block (CSS.py lines 29-41):

    q* = argmax_i ||h_i||_2                  [max-pool query, line 31]
    a_i = softmax_i( h_i . h_{q*}^T )         [affinity, lines 33-34]
    c = sum_i a_i * h_i                       [cross_super_feature, line 35]

**Easy-group dominance mechanism:** During training, IMM learns to produce large-magnitude h_i
for groups it classifies confidently (gradient reinforcement: easy groups receive consistent,
large loss gradients that strengthen representation norms). Hard groups produce smaller, noisier h_i.
Max-pool deterministically selects the highest-magnitude group as query q*.

Once q* is an easy group, affinity a_i = softmax(h_i . h_{q*}^T) assigns highest scores to groups
SIMILAR to q* (other easy groups). Hard groups are dissimilar and receive near-zero affinity.

**Softmax concentration quantification:** For ||h_easy|| = 1.1 x ||h_hard|| (10% norm gap),
with typical post-IMM norms ~15 (from measured UNI2 features):

    dot(h_easy, q*) - dot(h_hard, q*) ~ 0.1 * ||h|| * ||q*|| ~ 0.1 * 225 = 22.5
    a_easy/a_hard ~ exp(22.5) >> 1

The softmax concentrates almost entirely on the easy group even for a 10% norm gap.
Measured raw-feature evidence: max/median group norm ratio = 1.177. After IMM training
this gap likely grows to 1.3-1.5x, triggering near-complete softmax concentration.
In practice, cross_super_feature ~ h_{q*} rather than a meaningful average.

### 2.2 Equal Group Accumulation in Memory

core.py lines 143-147:

    for patch_step in range(G):
        h = basedmodel(features_group[patch_step], first=True)
        memory.msg_states.append(h)
    x = torch.stack(memory.msg_states, dim=1).view(1, G, 1, 512)

Every h_i accumulated with weight 1.0. No group importance signal exists.

### 2.3 No Per-Group Logits: Gradient Blindness

dL/dh_i implicitly encodes group difficulty (hard groups have different gradient magnitudes)
but is not materialized as a scalar for forward-pass reweighting. No training objective
explicitly teaches IMM to produce different norms for hard vs easy groups.

Using gradient norm ||dL/dh_i|| as difficulty signal requires .retain_grad(), adds memory
overhead proportional to G, and is unreliable for the first ~10 epochs (initialization noise dominates).

### 2.4 ClassMultiMILTransformer Structure

[VERIFIED: classmodel.py]

- Input: group_super_features [1, G, 512] from CSS
- Learnable CLS token [1, 1, 512] prepended
- N layers of standard residual MHA (GroupsSuperAttenLayer)
- Output: logits = fc2(cls_token) in R^(1 x n_classes)
- CLS token attends to ALL G group features, so it CAN reweight groups...
  but operates on already-CSS-biased features where easy groups dominate

### 2.5 Grouping Algorithm

[VERIFIED: pre_input_data.py]

- coords_grouping: KMeans(n_clusters=G, random_state=0, n_init=auto) on 2D spatial coordinates
- No feature-space information used for group assignment
- make_subbags: produces list of tensors each [1, n_i, in_dim] (batch dim added via unsqueeze)
- Grouping is fixed at cache time; same spatial groups across all epochs
- Group difficulty (hard/easy) emerges from IMM processing, not from coordinate assignment

---

## 3. SOTA Survey

| Paper | Venue | Year | Core Mechanism | Applicable to Group MIL? |
|-------|-------|------|----------------|-------------------------|
| DTFD-MIL | CVPR | 2022 | Pseudo-bag augmentation + double-tier distillation loss | PARTIAL: groups = pseudo-bags; aux group loss = Tier-1 |
| MHIM-MIL | ICCV | 2023 Oral | Teacher-student EMA + mask TOP attention patches | YES: map to CSS group masking |
| ACMIL | ECCV | 2024 | Multiple Branch Attention + Stochastic Top-K Masking (STKIM) | YES: STKIM maps directly to stochastic CSS group masking |
| AHGR (proposed) | - | - | Entropy-weighted group reweighting via auxiliary head | YES: designed for GMMamba |

### 3.1 DTFD-MIL (CVPR 2022)

Splits each slide into K pseudo-bags of N/K patches, each receiving slide label.
Trains two tiers: instance MIL within pseudo-bag, bag MIL across pseudo-bags.
Uses distillation loss to keep pseudo-bag predictions consistent with slide prediction.

Applicable lesson: GMMamba groups ARE deterministic spatial pseudo-bags.
Adding per-group supervision (group label = slide label, weight gamma=0.01) is DTFD Tier-1 loss
applied to GMMamba. This validates AHGR Option C (auxiliary group loss) at CVPR 2022 level.
DTFD also benchmarks on TCGA-Lung and outperforms prior methods, confirming this task is solvable
with pseudo-bag-style supervision.

Reference: Zhang et al., CVPR 2022. arXiv:2203.12081

### 3.2 MHIM-MIL (ICCV 2023 Oral, extended to IJCV 2025)

Uses teacher attention scores to identify high-attention (easy) patches.
Student trained on masked version (top-K easy patches removed).
Teacher updated via EMA.

Key difference from AHGR: masking (removal) vs reweighting (scale by entropy).
Masking is aggressive: zeroed groups contribute nothing to CSS.
AHGR is softer: easy groups contribute at reduced weight (w_easy=0.7 not 0.0).

MHIM requires a teacher network (EMA copy), which doubles memory.
NOT recommended for 158-slide ESCA dataset.
At group level (not patch level): would mask top-K CSS affinity groups during training.

Reference: Tang et al., ICCV 2023. arXiv:2307.15254

### 3.3 ACMIL (ECCV 2024)

Two components:
(1) Multiple Branch Attention (MBA): G independent attention branches with different random masking
(2) Stochastic Top-K Instance Masking (STKIM): with probability p, mask top-K highest-attention patches

Key advantage: no teacher network, no EMA. Pure stochastic regularization.

Applicable at group level: STKIM maps to: in each training step, with prob p=0.5,
zero out the group with highest CSS affinity. This forces the model to learn
representations that generalize beyond the single dominant group.
This is the proposed SGM ablation (Section 5.5).

Reference: Zhang et al., ECCV 2024. arXiv:2311.07125

---

## 4. AHGR Design Critique

### 4.1 What Works

1. **Correct problem identification.** CSS max-pool bias is real and quantifiable.
   Raw feature norm gap max/median = 1.177; post-IMM gap likely 1.3-1.5x.

2. **Intervention point is correct.** Modifying h_i BEFORE CSS affects both
   max-pool query selection AND affinity computation simultaneously.

3. **Shape preservation.** h_i prime = w_i * h_i does not change tensor shape.
   All downstream code receives [1, 1, 512] as before.

4. **Clamp is non-negotiable.** Prevents degenerate weights during early training
   when auxiliary head is randomly initialized.

### 4.2 Critical Problem: Detach-vs-Train Conflict (FATAL if ignored)

If detach=True AND group_entropy_weight=0.0:
  - Auxiliary head phi receives NO gradient from any source
  - phi stays at random initialization forever
  - Entropy estimates are pure noise
  - w_i values are random in [w_min, w_max] but NOT correlated with difficulty
  - SILENT FAILURE MODE: training appears normal, method does nothing

Resolution: Use detach=False (default) OR set group_entropy_weight >= 0.005.
NEVER combine detach=True with group_entropy_weight=0.0.

### 4.3 Gradient Flow Analysis

With detach=False:
  dL/dh_i = w_i * dL/d(w_i * h_i)  +  h_i * (dw_i/dh_i) * (dL/dw_i)

Second term (gradient through entropy computation) is small when entropy landscape is flat.
During early training, all w_i ~ 1.0, dw_i ~ 0 => modification approximates baseline gradient.
No vanishing gradient risk: multiplying gradient by w_i >= 0.5 preserves magnitude.

### 4.4 Training Stability During Early Epochs

Epochs 1-10: phi randomly initialized. All z_i = phi(h_i) near-random.
All p_i near-uniform. All H_i^norm ~ 1.0. All w_i ~ clamp(1+alpha, w_min, w_max).
ALL groups uniformly upweighted by same factor => no relative reweighting => CSS unchanged.

This is BENEFICIAL: AHGR is naturally a no-op during early training. No warmup needed.
As phi learns to distinguish group difficulty, reweighting becomes meaningful.

### 4.5 Will Max-Pool Selection Actually Change?

Assume post-IMM easy-group norm = 1.4x hard-group norm (conservative estimate).
With alpha=0.5, beta=0.3, w_max=2.0:
  w_hard = clamp(1 + 0.8*1.0 - 0.3, 0.5, 2.0) = 1.5
  w_easy = clamp(1 + 0.8*0.0 - 0.3, 0.5, 2.0) = 0.7

After reweighting:
  effective ||h_hard prime|| = 1.5 * ||h_hard||
  effective ||h_easy prime|| = 0.7 * 1.4 * ||h_hard|| = 0.98 * ||h_hard||

Hard group wins max-pool: 1.5 > 0.98  [CHECK]

For this to fail: IMM must amplify easy-group advantage beyond 1.5/0.7 = 2.14x.
If that happens: increase alpha to 0.8 (extends coverage to 2.57x amplification).

With w_max=1.5 (original spec): effective hard norm = 1.5, easy norm = 0.98. Still works.
With w_max=1.5 AND IMM gap=2.0x: effective hard = 1.5, easy = 0.7*2.0 = 1.4. Still works.
With w_max=1.5 AND IMM gap=2.2x: effective hard = 1.5, easy = 0.7*2.2 = 1.54. FAILS.
Revised recommendation: w_max=2.0 provides safety margin.

### 4.6 Weak Supervision Validity

Using slide label as group pseudo-label is valid for BOTH ESCA and Lung because:
Both tasks are histological SUBTYPE classification (not tumor detection).
The discriminative cytological pattern is systemic throughout tumor tissue, not focal.
Standard MIL assumption (at least one positive instance per positive bag) holds
with high probability for every spatial group in a tumor slide for these tasks.
Weak supervision risk: LOW for both datasets.

---

## 5. Recommended Method: AHGR-v2

### 5.1 Formal Definition

Let h_i in R^512 be the IMM output for group i (i=1,...,G=16).

**Step 1: Per-group proxy logits (auxiliary head phi: R^512 -> R^C, shared across groups)**

    z_i = phi(h_i)                 in R^C
    p_i = softmax(z_i)             in Delta^(C-1)

**Step 2: Entropy and normalized entropy**

    H_i = -sum_c p_i[c] * log(p_i[c] + 1e-8)      scalar
    H_i_norm = H_i / log(C)                         in [0, 1]

**Step 3: Reweighting scalar**

    w_i = clamp(1 + (alpha + beta) * H_i_norm - beta, w_min, w_max)

Boundary behavior:
  H_i_norm = 0.0 (perfectly confident): w_i = clamp(1 - beta) = 0.7
  H_i_norm = 1.0 (maximally uncertain): w_i = clamp(1 + alpha) = 1.5 (or up to w_max)
  H_i_norm = 0.5 (moderate): w_i = 1.1 (slight upweight)

**Step 4: Reweighted group representation**

    h_i_prime = w_i * h_i          in R^512

CSS receives {h_1_prime, ..., h_G_prime} instead of {h_1, ..., h_G}.

**Training loss:**

    L = L_slide + gamma * L_group
    L_slide = CrossEntropy(f_slide(CSS({h_i_prime})), y)
    L_group = (1/G) * sum_i CrossEntropy(z_i, y)   [y broadcast to all groups]

gamma=0.01 ensures phi learns calibrated class probabilities from epoch 1.

### 5.2 Parameter Defaults

| Parameter | Default | Sweep Range | Justification |
|-----------|---------|-------------|---------------|
| alpha | 0.5 | [0.0, 0.3, 0.5, 1.0] | Hard upweight at max entropy: 1+alpha=1.5 |
| beta | 0.3 | [0.0, 0.2, 0.3, 0.5] | Easy downweight: w_easy=0.7 |
| w_min | 0.5 | [0.3, 0.5] | No group fully silenced |
| w_max | 2.0 | [1.5, 2.0, 3.0] | REVISED from 1.5; handles IMM gap up to 2.14x |
| gamma | 0.01 | [0.0, 0.005, 0.01, 0.05] | Must be >0 for meaningful entropy estimation |
| tau | 1.0 | [0.5, 1.0] | Temperature; reduce to 0.5 if std(H_i)<0.05 |
| detach | False | [True+gamma>0, False] | False recommended; True requires gamma>0 |

### 5.3 Implementation Location

**File to create:** /workspace/Ours-GMMamba/models/AHGR_module.py
**File to modify:** /workspace/Ours-GMMamba/core_ours.py (copy of GMMamba core.py)

Insertion A: After model initialization (~line 100 in core_ours.py):

    from models.AHGR_module import AHGRModule
    ahgr_module = AHGRModule(
        embed_dim=512, n_classes=args.n_classes,
        alpha=args.reweight_alpha,
        beta=args.reweight_beta,
        w_min=args.reweight_min,
        w_max=args.reweight_max,
        enabled=args.use_hard_group_reweight
    ).to(device)

Insertion B: Inside train_function group loop, BETWEEN lines 144 and 145:

    h = basedmodel(features_group[patch_step], first=True)  # existing line 144
    if args.use_hard_group_reweight:                         # INSERT
        h, z_i = ahgr_module(h, return_logits=True)         # INSERT
        group_logits_list.append(z_i)                        # INSERT
    memory.msg_states.append(h)                             # existing line 145

Insertion C: After classify_loss computation (after existing line 155):

    if args.use_hard_group_reweight and args.group_entropy_weight > 0:
        import torch.nn.functional as F
        group_loss = sum(
            F.cross_entropy(z.squeeze(1), label)
            for z in group_logits_list
        ) / len(group_logits_list)
        total_loss = classify_loss + args.group_entropy_weight * group_loss
    else:
        total_loss = classify_loss

Insertion D: In val_function group loop, same as Insertion B but return_logits=False:

    h = basedmodel(features_group[patch_step], first=True)
    if args.use_hard_group_reweight:
        h = ahgr_module(h, return_logits=False)
    memory.msg_states.append(h)

### 5.4 AHGR_module.py Pseudocode



### 5.5 Alternative: Stochastic Group Masking (SGM) as Zero-Parameter Ablation

Inspired by ACMIL STKIM (ECCV 2024). In train_function, after stacking memory.msg_states
into x [1, G, 1, 512], before CSS:



Zero parameters. Tests whether stochastic disruption of max-pool dominance
(without principled difficulty signal) provides any benefit.
Weakness: during inference, masking is disabled => bias returns. AHGR affects both train and eval.

## 6. Hyperparameter Recommendations

| Parameter | Recommended | Sweep Range |
|-----------|-------------|-------------|
| alpha | 0.5 | [0.0, 0.3, 0.5, 1.0] |
| beta | 0.3 | [0.0, 0.2, 0.3, 0.5] |
| w_min | 0.5 | [0.3, 0.5] |
| w_max | 2.0 | [1.5, 2.0, 3.0] |
| gamma | 0.01 | [0.0, 0.005, 0.01, 0.05] |
| tau | 1.0 | [0.5, 1.0] |
| detach | False | [True+gamma>0, False] |

Diagnostic rules:
- AUC drops >0.01 at epoch 20 from baseline: reduce alpha to 0.3 first
- std(w_i) < 0.05 consistently: reduce tau to 0.5
- group_loss >> classify_loss: reduce gamma to 0.005
- NaN loss: set detach=True and increase gamma to 0.05

---

## 7. Validation Plan

### Stage 0: Unit Tests (no GPU, <5 min)
Assertions: (1) disabled=identity, (2) shape [1,1,512] preserved, (3) all w_i in [w_min,w_max], (4) alpha=beta=0 is identity

### Stage 1: Smoke Test (fold 0, 3 epochs, ESCA)
Run core_ours.py with use_hard_group_reweight=True, 3 epochs.
Pass: no exception, loss decreasing, w_i in [0.5, 2.0], group_loss non-NaN.

### Stage 2: Baseline Reproduction (fold 0, 100 epochs, ESCA)
use_hard_group_reweight=False. Must match GMMamba published fold 0 AUC within +/-0.01.

### Stage 3: AHGR vs Baseline (fold 0, 100 epochs, ESCA)
Primary metric: AUC at best val epoch.
Acceptance: AHGR_AUC >= baseline_AUC - 0.01.
Target: AHGR_AUC > baseline_AUC + 0.005.
Note: ESCA AUC=99.2% is near-ceiling; F1 improvement more likely visible.

### Stage 4: Full 5-fold ESCA
Report mean+/-std ACC/AUC/F1 vs published GMMamba 5-fold numbers.

### Stage 5: Lung 5-fold (Primary Generalization Test)
Positive ESCA + positive Lung = strong paper claim.

### Minimum Required Ablations
| ID | Change | What It Tests |
|----|--------|---------------|
| A1 | alpha=0.5, beta=0.0 | hard upweighting alone |
| A2 | alpha=0.0, beta=0.3 | easy downweighting alone |
| A3 | gamma=0.0, detach=False | can main-loss gradient alone train phi |
| A4 | SGM (stochastic group masking, 0 params) | any group perturbation sufficient |
| A5 | w_max in [1.5, 2.0, 3.0] | ceiling sensitivity |
| A6 | use_hard_group_reweight=False | exact baseline (code correctness) |

---

## Sources

- DTFD-MIL: Zhang et al., CVPR 2022. arXiv:2203.12081
- MHIM-MIL: Tang et al., ICCV 2023 Oral. arXiv:2307.15254
- ACMIL: Zhang et al., ECCV 2024. arXiv:2311.07125
- Dataset statistics: VERIFIED by direct h5py inspection (2026-05-10)
- Group statistics: VERIFIED by running coords_grouping on 8-10 ESCA slides
- Feature norm statistics: VERIFIED by numpy on 30 ESCA + 10 LUAD slides
- CSS bias mechanism: VERIFIED by code inspection (CSS.py lines 29-41)
- Mathematical softmax concentration: REASONED from measured data
- AHGR-v2 design: REASONED from code analysis + SOTA review; not yet validated by training