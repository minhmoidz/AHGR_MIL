# Ours-GMMamba: Attention-Guided Hard Group Reweighting
Design Document v1.0 — 2026-05-10
Status: DESIGN ONLY — No code implemented yet

---

## 1. Method Name
Ours-GMMamba: Attention-Guided Hard Group Reweighting (AHGR)

---

## 2. Motivation

Whole Slide Images (WSIs) in computational pathology present a fundamental class imbalance problem at the spatial level. A single slide may contain hundreds of thousands of tissue patches, yet only a small fraction of those patches contain the discriminative morphological patterns that define a diagnosis — invasive tumor nests, necrosis boundaries, atypical mitotic figures, or subtle stromal changes. The vast majority of tissue is benign stromal background, adipose tissue, or uninformative normal epithelium. When a multiple instance learning (MIL) model aggregates all patches equally, the signal from the diagnostically informative minority is overwhelmed by the numerically dominant easy-to-classify background regions.

This problem is amplified in grouped or hierarchical MIL methods. When patches are clustered into spatial groups and each group produces a single representative vector, easy groups (those containing homogeneous background or clearly normal tissue) tend to produce high-confidence, low-entropy representations that dominate the downstream classification head. Hard groups — those containing heterogeneous mixtures of tumor and normal tissue, rare morphological events, or histologically ambiguous regions — produce uncertain, high-entropy representations that are implicitly down-weighted by attention mechanisms trained to minimize loss, because confidently wrong predictions on easy groups incur larger gradient magnitudes than uncertain predictions on hard groups.

In oncology pathology specifically, the rare and hard regions are often the most diagnostically critical. Tumor buds at the invasion front, isolated tumor cells in stroma, and focal high-grade dysplasia in an otherwise low-grade specimen can determine staging, treatment selection, and prognosis. A model that under-attends to these regions in favour of bulk easy tissue is not only less accurate — it is clinically dangerous. The problem is compounded on small datasets such as TCGA-ESCA (152 slides), where the model has few examples to learn that uncertain groups should receive more scrutiny, not less.

GMMamba specifically routes all group-level Mamba-encoded representations through a Cross-Slide Summarization (CSS) block that uses a single max-pooling operation followed by cross-attention to produce a global super-feature. The max-pool selects the single most-activated group feature and uses it as a query for all other groups. If easy groups dominate the feature space (producing large-magnitude, high-confidence activations), the max-pool query will be drawn from an easy group, and the cross-attention affinity matrix will be shaped to aggregate other easy-group features, further marginalizing the hard groups. There is no mechanism in the current GMMamba architecture to compensate for this bias.

The proposed method, Attention-Guided Hard Group Reweighting (AHGR), introduces a lightweight per-group uncertainty estimator that scores each group representation by its predictive entropy under a small auxiliary classification head. Groups with high entropy (hard groups) receive upweighted feature representations before they enter the CSS aggregation stage. Groups with low entropy (easy groups) receive mild downweighting. This single intervention, toggleable by a flag, preserves GMMamba's architecture and training protocol while redirecting the model's effective attention budget toward diagnostically informative regions.

---

## 3. Problems Targeted in GMMamba

**Problem 1: Easy-group dominance in CSS max-pooling (CSS.py, line 31)**

In `CSS_block.stoken_forward`, line 31 computes:
```
max_super_feature, _ = x.max(dim=1, keepdim=True)  # shape: [B, 1, C]
```
This selects the single group with the largest activation magnitude as the global query. Because high-confidence easy-group features tend to have larger L2 norms (saturated activations after BiMamba processing), the max-pool is systematically biased toward easy groups. Hard-group features, which are uncertain and lower-magnitude, rarely win the max-pool competition.

**Problem 2: IMM masking discards low-attention patches but does not distinguish group difficulty (IMM.py, lines 132-140)**

The `mask_attention` network at lines 93-97 assigns a scalar score to each patch within a group. The bottom `mask_ratio` fraction (default 20%) of patches are masked out (line 139). This intra-group masking is based purely on local attention, with no reference to whether the group as a whole is diagnostically hard or easy. A group of all-easy patches may mask its least-easy 20% and still dominate downstream; a group of all-hard patches loses its 20% most uncertain patches.

**Problem 3: Group representations accumulated in memory with equal weight (core.py, lines 143-147)**

In `train_function`, lines 143-147:
```python
for patch_step in range(0, len(features_group)):
    h = basedmodel(features_group[patch_step], first=True)
    memory.msg_states.append(h)
x = torch.stack(memory.msg_states[:], dim=1).view(1, -1, 1, 512)
```
Every group's IMM output `h` (shape `[1, 1, 512]`) is appended to `memory.msg_states` with equal contribution. There is no weighting mechanism between groups at this accumulation stage. Hard groups and trivial groups have identical representation weight in the stacked tensor `x`.

**Problem 4: No group-level logits exist — group difficulty is invisible to the model (all files)**

Neither IMM.py, CSS.py, nor classmodel.py produces per-group class probabilities. The only logits in the system are the final slide-level logits from `classifymodel` (core.py line 150). This means the model has no mechanism to detect which groups are hard, and no supervision signal that could teach it to treat hard groups differently. The AHGR method must introduce the minimal machinery needed to compute per-group difficulty.

---

## 4. GMMamba Architecture Summary (as-implemented)

### Complete Data Flow with Shapes

```
INPUT (h5 file)
  coords: [N_patches, 2]       (spatial coordinates)
  features: [N_patches, in_dim] (e.g., in_dim=1024 from UNI/CONCH encoder)
        |
        v
GROUPING  [datasets/pre_input_data.py, grouping class]
  coords_grouping(coords, features)
  → features_group: list of G tensors, each shape [n_i, in_dim]
    where G = args.num_subbags (e.g., 16)
    n_i = number of patches in group i
        |
        v (loop over g in range(G))
IMM_block.forward(features_group[g], first=True)   [IMM.py, line 118]
  Step 1: h_orgin = _fc1(x)           → [1, n_i, 512]   (line 123)
  Step 2: h_0 = BiMamba1_norm(h_orgin) → [1, n_i, 512]   (line 126)
  Step 3: h_1 = BiMamba1(h_0)         → [1, n_i, 512]   (line 127)
  Step 4: BiMamba1_h_orgin = h_1 + h_orgin → [1, n_i, 512] (residual, line 128)
  Step 5: A = mask_attention(norm(BiMamba1_h_orgin)) → [1, 1, n_i] (lines 132-134)
  Step 6: mask = keep top (1-mask_ratio) patches by A score (lines 135-139)
  Step 7: filtered_h = BiMamba1_h_orgin[:, mask, :] → [1, n_keep, 512] (line 140)
  Step 8: BiMamba2_h = BiMamba2(filtered_h) + filtered_h → [1, n_keep, 512] (lines 143-145)
  Step 9: A2 = group_ins_attention(norm(BiMamba2_h)) → [1, 1, n_keep] (lines 148-150)
  Step 10: h_i = bmm(A2, BiMamba2_h) → [1, 1, 512]  (line 151, RETURN VALUE)
        |
        v
memory.msg_states.append(h_i)   [core.py, lines 144-145]
  After G groups: msg_states = list of G tensors each [1, 1, 512]
        |
        v
x = torch.stack(memory.msg_states, dim=1).view(1, -1, 1, 512)
  → x shape: [1, G, 1, 512]   [core.py, line 147]
        |
        v
CSS_block.stoken_forward(x)   [CSS.py, line 23]
  Step 1: x = x.squeeze(2) → [1, G, 512]         (line 29)
  Step 2: max_super_feature = x.max(dim=1) → [1, 1, 512]  (line 31)
  Step 3: affinity_matrix = bmm(x, max_super_feature.T) → [1, G, 1]  (line 33)
  Step 4: affinity_matrix = softmax(affinity_matrix, dim=1) → [1, G, 1]  (line 34)
  Step 5: cross_super_feature = bmm(affinity_matrix.T, x) → [1, 1, 512]  (line 35)
  Step 6: MHA: refined = MHA(cross_super_feature, x, x) → [1, 1, 512]  (line 37-38)
  Step 7: matrix_MHA = bmm(affinity_matrix, MHA_super_feature) → [1, G, 512]  (line 40)
  Step 8: super_features = (matrix_MHA + cross_super_feature).view(1, -1, 512)
          → shape: [1, G, 512]   (line 41)
        |
        v
ClassMultiMILTransformer.forward(group_super_features)  [classmodel.py, line 99]
  Input: x = [1, G, 512]
  Step 1: cls_token = learnable [1, 1, 512]             (line 101)
  Step 2: datas = cat(cls_token, x) → [1, G+1, 512]     (classmodel.py line 68)
  Step 3: N layers of GroupsSuperAttenLayer (standard MHA transformer)  (lines 103-104)
  Step 4: clstoken = datas[:, 0] → [1, 512]              (line 106-107)
  Step 5: logits = fc2(clstoken) → [1, n_classes]         (line 92)
  Step 6: Y_prob = softmax(logits) → [1, n_classes]
  → results_dict: {logits, Y_prob, Y_hat}
        |
        v
classify_loss = CrossEntropy(W_logits, label)   [core.py, line 155]
loss.backward() → optimizer.step()
```

### Key Architectural Facts
- G = `args.num_subbags` groups per slide (typically 8-32)
- Each group produces exactly one vector h_i of shape `[1, 1, 512]` (a single pooled token)
- The memory object (`Memory`) is a plain Python list, not a neural module — no learnable parameters
- CSS operates on all G group representations simultaneously
- The final classifier sees group-level features (not patch-level), but there are NO group-level logits anywhere in the pipeline

---

## 5. Key Tensors Available for Intervention

| Tensor Name | Shape | Location | What It Represents |
|---|---|---|---|
| `features_group[g]` | `[n_g, in_dim]` | core.py line 144, after grouping | Raw patch features for group g (pre-IMM) |
| `h` (= `basedmodel(...)`) | `[1, 1, 512]` | core.py line 144 | IMM-encoded group representation for group g |
| `memory.msg_states` | `list of G x [1,1,512]` | core.py line 145 | All group representations before CSS |
| `x` (stacked) | `[1, G, 1, 512]` | core.py line 147 | All groups stacked, input to CSS |
| `affinity_matrix` | `[1, G, 1]` | CSS.py line 34 | Softmax attention of each group to max-group — closest to per-group importance weight |
| `group_super_features` | `[1, G, 512]` | core.py line 148, CSS output | Group features after CSS cross-attention refinement |
| `W_logits` | `[1, n_classes]` | core.py line 150 | Slide-level logits (only logits in system) |
| `BiMamba2_h` | `[1, n_keep, 512]` | IMM.py line 147 | Patch features after 2nd BiMamba (internal to IMM) |
| `A` (group_ins_attention) | `[1, 1, n_keep]` | IMM.py line 150 | Intra-group attention weights (internal to IMM) |

**CRITICAL FINDING: No per-group logits exist anywhere in GMMamba.**

The `affinity_matrix` in CSS.py (line 34, shape `[1, G, 1]`) is the only tensor that can be interpreted as a per-group scalar importance score. It represents each group's cosine similarity to the single max-pool super-feature, normalized by softmax. This is the best available proxy for "group confidence" without adding new parameters — but it is a similarity score, not a class-conditional probability, so its entropy interpretation requires careful justification.

To compute true per-group entropy, a lightweight auxiliary linear head `W_group: 512 → n_classes` applied to each `h_i` before CSS is the minimal addition needed.

---

## 6. Proposed Method: AHGR

### 6.1 Intuition

Each group of patches in a WSI slide produces one summary vector `h_i` via IMM processing. Some of these groups are "easy" — they contain homogeneous tissue that the model can classify with high confidence (low entropy). Others are "hard" — they contain heterogeneous or ambiguous tissue that the model is uncertain about (high entropy).

The hypothesis is: hard groups are more likely to contain diagnostically informative features that the model has not yet learned to exploit. By multiplying hard-group representations by weights greater than 1 and easy-group representations by weights less than 1 before CSS aggregation, we force the downstream cross-attention and transformer classifier to allocate more representational capacity to the ambiguous, potentially informative regions.

Crucially, this reweighting is applied to the features `h_i` before CSS — not after. This means the max-pool in CSS, which determines the global query, will be influenced by the reweighted features, breaking the easy-group dominance of the max-pool operation.

### 6.2 Formal Definition

Let `H = {h_1, h_2, ..., h_G}` be the set of G group representations after IMM processing, where each `h_i ∈ R^512`.

**Step 1: Compute per-group proxy logits.**

Apply a shared auxiliary linear head `φ: R^512 → R^C` (C = n_classes) to each group:

```
z_i = φ(h_i)    ∈ R^C
p_i = softmax(z_i / τ)    ∈ R^C    (τ = temperature, default 1.0)
```

**Step 2: Compute per-group entropy.**

```
H_i = -∑_c p_i[c] * log(p_i[c] + ε)    ∈ R    (scalar entropy per group)
H_max = log(C)    (maximum possible entropy for C classes)
h_norm_i = H_i / H_max    ∈ [0, 1]    (normalized entropy)
```

**Step 3: Compute hard/easy indicators.**

```
hard_i = h_norm_i                      (high entropy → hard group)
easy_i = 1 - h_norm_i                  (low entropy → easy group)
```

**Step 4: Compute reweighting scalar.**

```
w_i = clamp(1 + α * hard_i - β * easy_i, w_min, w_max)
```

where:
- `α` controls upweighting of hard groups
- `β` controls downweighting of easy groups
- `w_min, w_max` prevents degenerate extreme weights

**Step 5: Apply reweighting.**

```
h_i' = w_i * h_i    ∈ R^512
```

Then stack: `H' = {h_1', h_2', ..., h_G'}` and pass to CSS as before.

### 6.3 Group-level Proxy for Entropy

**Option A (Recommended): Auxiliary linear head on h_i**

Add a small `nn.Linear(512, n_classes)` module (AHGR_module). This head is applied to each `h_i` before CSS. It produces per-group logits from which entropy is computed. The head is trained end-to-end via the main slide-level loss (gradient flows back through CSS → h_i' → w_i → h_i → φ), or optionally with a secondary group-level supervision signal.

- Pros: True class-conditional entropy; semantically meaningful
- Cons: Adds ~1K parameters; may overfit on 152 slides; requires gradient through entropy computation

**Option B: Use CSS affinity_matrix as proxy**

The `affinity_matrix` in CSS.py line 34, shape `[1, G, 1]`, represents each group's similarity to the max-group. High similarity = easy (model-like group). Low similarity = hard (dissimilar, outlier group).

```
proxy_conf_i = affinity_matrix[0, i, 0]    ∈ (0, 1)  (after softmax)
proxy_entropy_i = -proxy_conf_i * log(proxy_conf_i + ε)   (single-element entropy)
```

- Pros: Zero additional parameters; no refactoring of baseline needed
- Cons: Not class-conditional; similarity-to-max is not the same as classification confidence; semantically weaker

**Recommended for v1:** Option A (auxiliary linear head), with Option B as a no-parameter ablation baseline.

### 6.4 Weight Formula

```
w_i = clamp(1 + α * hard_i - β * easy_i, w_min, w_max)
```

**Parameter defaults and justification:**

| Parameter | Default | Justification |
|---|---|---|
| `α` | 0.5 | Hard groups upweighted by at most 50% at max entropy; conservative starting point |
| `β` | 0.3 | Easy groups downweighted by at most 30%; asymmetric because false-positive hard groups are safer than discarding true easy groups |
| `w_min` | 0.5 | Floor prevents any group from being completely suppressed (avoids information destruction) |
| `w_max` | 1.5 | Ceiling prevents hard groups from exploding the CSS max-pool |
| `τ` (temperature) | 1.0 | Standard temperature; reduce to 0.5 if entropy distribution is too flat |
| `ε` | 1e-8 | Numerical stability in log computation |

**Behavior analysis at boundaries:**
- If `hard_i = 0.0` (perfectly confident): `w_i = clamp(1 - β, 0.5, 1.5) = 1 - 0.3 = 0.7`
- If `hard_i = 1.0` (maximally uncertain): `w_i = clamp(1 + α, 0.5, 1.5) = 1.5`
- If `hard_i = 0.5` (moderate): `w_i = clamp(1 + 0.25 - 0.15, 0.5, 1.5) = 1.1`
- Note: `β` acts on `easy_i = 1 - hard_i`, so the formula simplifies to:
  `w_i = clamp(1 + (α + β) * hard_i - β, w_min, w_max)`
  `     = clamp(1 + 0.8 * hard_i - 0.3, 0.5, 1.5)`

---

## 7. Intervention Options

### Option A: Reweight group representations (h_i' = w_i * h_i)

- **Where in code:** `core.py`, inside the `for patch_step in range(0, len(features_group)):` loop, **after line 144** (`h = basedmodel(...)`), before line 145 (`memory.msg_states.append(h)`)
- **Exact insertion point:** Between core.py line 144 and 145 in `train_function`; same location lines 54-55 in `val_function`
- **Tensor modified:** `h`, shape `[1, 1, 512]` — the IMM output for group g
- **What changes:** `h = ahgr_module(h)` computes `w_i` from `h` via auxiliary head, returns `w_i * h`
- **Toggleable:** YES — if `args.use_hard_group_reweight == False`, `ahgr_module` returns `h` unchanged (identity). All weights `w_i = 1.0`.
- **Risk:** LOW-MEDIUM. The modification is a scalar multiplication per group. The shape of `h` does not change. CSS receives the same tensor shape. The only risk is that the auxiliary head's gradient signal interferes with IMM training; mitigated by a `detach()` option (compute `w_i` from `h.detach()` to prevent gradient flow through the entropy path).
- **Gradient flow:** With `detach=False`: gradient flows from loss → CSS → `h_i' = w_i * h_i` → both `w_i` (through entropy head φ) and `h_i` (through IMM). With `detach=True` (recommended for stability): gradient flows through `h_i` only; `w_i` is computed from a stopped copy of `h_i`.
- **Refactoring needed:** `AHGR_module` must be created as a new file. `core.py` must import it and call it in the group loop. Since we cannot touch baseline files, `core.py` must be copied into the Ours project and modified there.

### Option B: Reweight attention scores inside CSS

- **Where in code:** `CSS.py`, `stoken_forward`, after line 34 (`affinity_matrix = F.softmax(...)`)
- **Exact insertion point:** Modify `affinity_matrix` from `[1, G, 1]` by multiplying element-wise by per-group weights before line 35 (`cross_super_feature = bmm(affinity_matrix.T, x)`)
- **Tensor modified:** `affinity_matrix`, shape `[1, G, 1]`
- **What changes:** `affinity_matrix = affinity_matrix * w.unsqueeze(-1)` then re-normalize: `affinity_matrix = affinity_matrix / affinity_matrix.sum(dim=1, keepdim=True)`
- **Toggleable:** YES — if flag is False, skip the multiplication
- **Risk:** MEDIUM-HIGH. Renormalizing a softmax output breaks the probabilistic interpretation and can cause training instability. The weights `w_i` must be computed before CSS runs, meaning a separate forward pass through the auxiliary head on `h_i` must happen before CSS — but `h_i` tensors are already in `memory.msg_states`. This requires extracting weights in core.py before calling CSS, then passing them into CSS. This requires modifying CSS's `stoken_forward` signature, which touches a baseline file.
- **Gradient flow:** Gradient flows through the renormalized attention matrix, through the affinity computation (bmm), and back into `x` (the group representations). The weight computation adds a branch. Complex gradient graph, higher instability risk.
- **Refactoring needed:** CSS `stoken_forward` must accept an optional `weights` argument. Cannot be done without modifying CSS.py (a baseline file) or subclassing CSS_block and overriding `stoken_forward`.

### Option C: Auxiliary group uncertainty loss term

- **Where in code:** `core.py`, `train_function`, after line 155 (`classify_loss = classify_loss_fn(W_logits, label)`)
- **Exact insertion point:** After line 155, before line 161 (`optimizer_classify_loss.zero_grad()`)
- **What is added:**
  ```python
  # Compute per-group logits from memory.msg_states (already populated)
  group_logits = [aux_head(s.squeeze(1)) for s in memory.msg_states]  # list of [1, C]
  group_probs = [F.softmax(gl, dim=-1) for gl in group_logits]
  group_entropy = [-( p * torch.log(p + 1e-8)).sum(dim=-1).mean() for p in group_probs]
  # Regularization: maximize entropy (encourage uncertainty acknowledgment)
  L_entropy = -torch.stack(group_entropy).mean()
  # OR: consistency loss — group logits should agree with slide logits
  L_consistency = sum(F.kl_div(gl.log_softmax(-1), W_Y_prob.detach(), reduction='batchmean') for gl in group_logits)
  total_loss = classify_loss + gamma * L_entropy
  ```
- **Tensor modified:** Loss scalar only; no feature tensors modified
- **Toggleable:** YES — if `gamma == 0.0`, `total_loss == classify_loss` exactly
- **Risk:** LOW for stability (loss-only intervention). MEDIUM for effectiveness: without feature reweighting, the auxiliary head learns to predict uncertainty but this signal does not directly change what CSS receives. The benefit depends entirely on whether entropy regularization improves feature learning in IMM.
- **Gradient flow:** Additional gradient path from entropy loss → auxiliary head φ → `h_i` → IMM. This is the same as Option A's gradient path but without the feature multiplication. May improve IMM representations indirectly.
- **Refactoring needed:** Minimal. `core.py` copy must import `aux_head`, compute group-level logits from `memory.msg_states`, and add the loss term. No changes to IMM/CSS/classmodel.

### Option D: Entropy regularization only, no feature reweighting

- **Where in code:** Same as Option C, but the regularization term is added to the loss without any auxiliary head on group features
- **What is added:** Entropy of the slide-level prediction `W_Y_prob` is penalized or rewarded
  ```python
  slide_entropy = -(W_Y_prob * torch.log(W_Y_prob + 1e-8)).sum(dim=-1).mean()
  # Option D-1: Penalize over-confidence (max-entropy regularization)
  total_loss = classify_loss - gamma * slide_entropy
  # Option D-2: Calibration regularization (label smoothing analog)
  uniform = torch.ones_like(W_Y_prob) / W_Y_prob.shape[-1]
  total_loss = classify_loss + gamma * F.kl_div(W_Y_prob.log(), uniform, reduction='batchmean')
  ```
- **Tensor modified:** Loss scalar only; slide-level `W_Y_prob` used
- **Toggleable:** YES — if `gamma == 0.0`, identical to baseline
- **Risk:** VERY LOW for stability. LOW for effectiveness: this regularizes slide-level overconfidence but does not address the group-level easy-region bias at all. This is a baseline regularization, not a novel method.
- **Gradient flow:** Standard entropy gradient on the output softmax. Well-understood, stable.
- **Refactoring needed:** None. Can be added in one line to the copied `core.py`.

---

## 8. Recommended Option for v1 and Why

**Recommended: Option A (Feature reweighting h_i' = w_i * h_i) with Option C as auxiliary loss companion.**

**Technical justification:**

1. **Architectural targeting.** Option A directly addresses the root cause (easy groups dominate CSS max-pool). By scaling `h_i` before it enters `memory.msg_states` and CSS, the max-pool operation in CSS.py line 31 will be influenced by the reweighted features. A hard group with `w_i = 1.5` has 50% larger activation magnitude, making it competitive with easy groups for the max-pool position. This is the only option that structurally changes what CSS "sees."

2. **Minimal invasiveness.** The modification is confined to the group accumulation loop in `core.py` (two lines: compute weights, multiply). No changes to IMM, CSS, or classmodel. The AHGR module is entirely standalone. Baseline reproduction is exact when flag is False.

3. **Gradient stability with detach.** Using `w_i = ahgr_module(h.detach())` ensures the entropy-based weighting is a soft data augmentation, not a gradient path. This eliminates the risk of the auxiliary head's gradient interfering with IMM's learned representations during early training.

4. **Toggleability is exact.** When `use_hard_group_reweight=False`, the module returns `h` unchanged, `w_i=1.0` for all groups, and the pipeline is byte-for-byte identical to baseline. This enables a fair ablation.

5. **Paper novelty.** Feature reweighting before aggregation is a distinct contribution from standard attention-based MIL. The motivation (group-level entropy as difficulty proxy) is novel in the WSI-Mamba context. Options C and D are loss-only regularizations common in the literature and do not provide the same architectural story.

6. **Adding Option C as companion (gamma=0.01, disabled by default).** Once Option A is validated, Option C (auxiliary group loss) can be enabled as an additional training signal to improve the quality of the auxiliary head φ's entropy estimates, especially on the small ESCA dataset. This is a low-risk addition to an already-working system.

**Option B is not recommended for v1** because it requires modifying or subclassing CSS.py, introduces renormalization of a softmax (mathematically fragile), and has a more complex gradient graph with higher instability risk.

---

## 9. Implementation Plan

### Files to CREATE (in /workspace/Ours-GMMamba/):

- `models/AHGR_module.py`
  - Contains `AHGRModule(nn.Module)` class
  - `__init__(dim=512, n_classes=2, alpha=0.5, beta=0.3, w_min=0.5, w_max=1.5, temperature=1.0, detach_weights=True, enabled=True)`
  - `forward(h)`: input `[1, 1, 512]` → output `[1, 1, 512]`
  - When `enabled=False`: returns `h` unchanged
  - When `detach_weights=True`: computes `w_i` from `h.detach()`
  - Zero imports from GMMamba; pure PyTorch only

- `models/IMM_ours.py` (OPTIONAL for v1 — subclass hook if needed)
  - Subclass `IMM_block` from GMMamba (import only, no modification)
  - Only needed if we want to expose intra-group attention weights for Option B later
  - For v1 (Option A), this file is NOT needed

- `utils/core_ours.py`
  - Copy of GMMamba's `core.py` with AHGR insertion
  - Changes from baseline: import `AHGRModule`, instantiate it, call it in the group loop
  - Train function: after line 144, insert `h = ahgr_module(h) if args.use_hard_group_reweight else h`
  - Val function: same insertion after line 54
  - All other logic identical to baseline

- `utils/createmodel_ours.py`
  - Copy of GMMamba's `createmode.py`
  - Adds instantiation of `AHGRModule` and returns it alongside other models
  - Passes `ahgr_module` to train/val functions

- `run_ours.py`
  - Copy of baseline runner (e.g., `run_esca.py`) with:
    - Import from `utils.core_ours` instead of `utils.core`
    - Import from `utils.createmodel_ours` instead of `utils.createmode`
    - Additional argparse flags (Section 10)

- `configs/default_ours.yaml`
  - All AHGR hyperparameters with defaults
  - `use_hard_group_reweight: false` (safe default — identical to baseline)

### Files to READ (never modify):
- `/workspace/GMMamba/GMMamba/models/IMM.py` — import `IMM_block` from here
- `/workspace/GMMamba/GMMamba/models/CSS.py` — import `CSS_block`, `Memory` from here
- `/workspace/GMMamba/GMMamba/models/classmodel.py` — import `ClassMultiMILTransformer` from here
- `/workspace/GMMamba/GMMamba/utils/core.py` — reference for copy-and-modify
- `/workspace/GMMamba/GMMamba/utils/createmode.py` — reference for copy-and-modify
- `/workspace/GMMamba/GMMamba/datasets/toloda_datasets.py` — import directly, unchanged
- `/workspace/GMMamba/GMMamba/datasets/pre_input_data.py` — import directly, unchanged

### Files ABSOLUTELY DO NOT TOUCH (modifying any invalidates fair comparison):
- `/workspace/GMMamba/GMMamba/models/IMM.py`
- `/workspace/GMMamba/GMMamba/models/CSS.py`
- `/workspace/GMMamba/GMMamba/models/classmodel.py`
- `/workspace/GMMamba/GMMamba/utils/core.py`
- `/workspace/GMMamba/GMMamba/utils/createmode.py`
- `/workspace/GMMamba/GMMamba/utils/utils.py`
- `/workspace/GMMamba/GMMamba/datasets/toloda_datasets.py`
- `/workspace/GMMamba/GMMamba/datasets/pre_input_data.py`
- Any existing run scripts (e.g., `run_esca.py`, `run_lung.py`) in the GMMamba directory
- Any config files in the GMMamba directory
- Any pretrained weights or checkpoint files

---

## 10. Config Flags

| Flag | Type | Default | Effect when default |
|---|---|---|---|
| `--use_hard_group_reweight` | bool | False | AHGR module is bypassed; output = input; identical to baseline |
| `--reweight_mode` | str | "feature" | N/A (only "feature" implemented in v1) |
| `--reweight_alpha` | float | 0.5 | Hard group upweight strength; 0.0 = no upweight |
| `--reweight_beta` | float | 0.3 | Easy group downweight strength; 0.0 = no downweight |
| `--reweight_min` | float | 0.5 | Minimum weight clamp; 1.0 = no downweight possible |
| `--reweight_max` | float | 1.5 | Maximum weight clamp; 1.0 = no upweight possible |
| `--group_entropy_weight` | float | 0.0 | Option C auxiliary loss weight; 0.0 = Option A only |
| `--reweight_detach` | bool | True | Detach h before computing weights (stable) |
| `--reweight_temperature` | float | 1.0 | Temperature for auxiliary head softmax |

**Invariant guarantee:** When `use_hard_group_reweight=False`, every tensor in the pipeline is numerically identical to the baseline GMMamba run with the same seed. This must be verified in Stage 0 unit tests.

---

## 11. Technical Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Auxiliary head overfits on small ESCA dataset (152 slides, ~120 train) | HIGH | Medium — entropy estimates unreliable, weights random | Use detach=True so gradient does not flow through weights; add L2 regularization on aux head; consider not supervising aux head directly |
| Weight explosion if aux head output distribution is degenerate | LOW (clamping prevents it) | High if not clamped | Hard clamp to [w_min, w_max] is non-negotiable; add unit test asserting this |
| w_i = 1.0 always (dead module) if entropy is nearly constant across groups | MEDIUM | Medium — method becomes no-op | Monitor weight variance during training; if std(w_i) < 0.01 for >50 batches, flag for investigation |
| Gradient interference between main loss and auxiliary head entropy | MEDIUM (mitigated by detach) | Medium — IMM features destabilized | Default detach=True; only disable if stability confirmed in Stage 1 |
| Hard groups are actually noise/artifacts, not informative | MEDIUM | High — boosting noise degrades performance | w_max=1.5 limits damage; if AUC drops >0.01, reduce alpha toward 0 |
| CSS max-pool now selects a different group than baseline | INTENTIONAL | Low-medium — this is the desired effect, but can break convergence early | Use warmup: set use_hard_group_reweight=False for first 10 epochs, enable after |
| Memory object accumulates reweighted h_i but clear_memory() must still be called | LOW | High if forgotten — memory leaks across slides | Verify clear_memory() call is unchanged and present in both train and val loops in core_ours.py |

---

## 12. Scientific Risks

| Risk | Mitigation |
|---|---|
| Improvement on ESCA may not generalize to Lung (different feature distribution, different n_classes) | Run Stage 3 on Lung dataset after Stage 3 ESCA success; report both; do not claim generalization without Lung results |
| Hard group detection depends on aux head quality — if aux head is wrong, reweighting is wrong | Ablate with proxy Option B (zero parameters) to disentangle aux head quality from reweighting benefit |
| alpha/beta hyperparameter sensitivity may require dataset-specific tuning | Report sensitivity sweep (alpha in [0.1, 0.3, 0.5, 1.0], beta in [0.1, 0.3, 0.5]) as ablation Table 2; choose final values on val set, not test |
| Cannot claim method works without ablation — reviewer will demand alpha=0 and beta=0 baselines | Stage 3 ablation runs are non-negotiable before paper submission |
| ESCA dataset size (152 slides, 5-fold CV → ~24 test slides per fold) makes AUC confidence intervals wide | Report mean±std across folds; do NOT cherry-pick best fold; include McNemar test or DeLong test for AUC comparison |
| Method may improve AUC but hurt F1 (different operating points) | Report all three: ACC, AUC, F1; acceptance criteria require no significant degradation in any metric |

---

## 13. Ablation Plan

Minimum ablations required for paper credibility. Each ablation changes exactly one flag from the recommended configuration.

1. **Ablation 1 — Alpha only (alpha=0.5, beta=0.0):** Does hard upweighting alone help? Tests whether easy downweighting is needed. Expected: some improvement, possibly less than full AHGR.

2. **Ablation 2 — Beta only (alpha=0.0, beta=0.3):** Does easy downweighting alone help? Tests whether hard upweighting is needed. Expected: marginal effect.

3. **Ablation 3 — Entropy proxy vs. attention proxy:** Replace aux head entropy with CSS affinity_matrix-based proxy (Option B proxy, zero parameters). Tests whether the aux head is necessary or if a free proxy suffices.

4. **Ablation 4 — Weight range sensitivity:** Test (w_min=0.8, w_max=1.2) vs (w_min=0.5, w_max=1.5) vs (w_min=0.3, w_max=2.0). Tests stability of results to clamping range.

5. **Ablation 5 — With/without auxiliary group loss (Option C companion):** Run full AHGR with group_entropy_weight=0.0 vs 0.01 vs 0.05. Tests whether supervising the aux head helps.

6. **Ablation 6 — Detach vs no-detach:** reweight_detach=True vs False. Tests whether gradient through weight computation helps or hurts.

7. **Ablation 7 — No intervention (exact baseline):** use_hard_group_reweight=False. This is the GMMamba baseline reproduced via Ours codebase. Must match published GMMamba numbers ±0.005 to validate code correctness.

---

## 14. Experiment Stages

### Stage 0: Import and unit test (no GPU, < 5 minutes)

Verify correct module behavior with synthetic tensors before any training.

**Tests to run (manual Python script):**
1. `from models.AHGR_module import AHGRModule; m = AHGRModule(enabled=False); h = torch.randn(1,1,512); assert torch.allclose(m(h), h)` — identity when disabled
2. `m = AHGRModule(enabled=True); w = m.get_weights(h); assert w.shape == (1,1,1); assert 0.5 <= w.item() <= 1.5` — weights in valid range
3. `h_out = m(h); assert h_out.shape == h.shape` — shape preserved
4. `m = AHGRModule(alpha=0.0, beta=0.0); h_out = m(h); assert torch.allclose(h_out, h)` — zero alpha/beta is identity

**Pass criteria:** All 4 assertions pass, no import errors.

### Stage 1: Smoke test (fold 0, 3 epochs)

```bash
docker exec wsi_esca_cu128 bash -c "cd /workspace/Ours-GMMamba && python run_ours.py \
  --dataset TCGA-ESCA \
  --fold 0 \
  --epoch 3 \
  --use_hard_group_reweight True \
  --reweight_alpha 0.5 \
  --reweight_beta 0.3 \
  --reweight_min 0.5 \
  --reweight_max 1.5 \
  --save_dir /workspace/results/Ours-GMMamba/TCGA-ESCA/smoke/fold_0 \
  2>&1 | tee /workspace/results/Ours-GMMamba/TCGA-ESCA/smoke/fold_0/log.txt"
```

**Pass criteria:**
- No Python exception or CUDA error
- Loss value decreasing over 3 epochs (not NaN, not constant)
- Group weights w_i logged and confirmed in [0.5, 1.5] for all groups
- Memory cleared correctly (no cross-slide contamination)

**Expected duration:** ~10 minutes.

### Stage 2: Short validation (fold 0, 20 epochs)

```bash
docker exec wsi_esca_cu128 bash -c "cd /workspace/Ours-GMMamba && python run_ours.py \
  --dataset TCGA-ESCA \
  --fold 0 \
  --epoch 20 \
  --use_hard_group_reweight True \
  --reweight_alpha 0.5 \
  --reweight_beta 0.3 \
  --reweight_min 0.5 \
  --reweight_max 1.5 \
  --save_dir /workspace/results/Ours-GMMamba/TCGA-ESCA/short/fold_0"
```

**Compare vs:** GMMamba baseline fold 0 at epoch 20 (must already be available).

**Pass criteria:** AUC within ±0.02 of baseline at epoch 20. If AUC is more than 0.02 lower, diagnose before proceeding.

**Expected duration:** ~30 minutes.

### Stage 3: Fair single-fold test (fold 0, 100 epochs)

```bash
docker exec wsi_esca_cu128 bash -c "cd /workspace/Ours-GMMamba && python run_ours.py \
  --dataset TCGA-ESCA \
  --fold 0 \
  --epoch 100 \
  --use_hard_group_reweight True \
  --reweight_alpha 0.5 \
  --reweight_beta 0.3 \
  --reweight_min 0.5 \
  --reweight_max 1.5 \
  --save_dir /workspace/results/Ours-GMMamba/TCGA-ESCA/fold_0"
```

**Compare vs:** GMMamba baseline fold 0, 100 epochs, same hardware and seed.

**Pass criteria:** AUC >= baseline AUC - 0.01; no crash; F1 >= baseline F1 - 0.02.

**Also run** baseline reproduction (use_hard_group_reweight=False) from same codebase to confirm code correctness.

**Expected duration:** ~90 minutes.

### Stage 4: Full 5-fold cross-validation (if Stage 3 passes)

Run folds 0-4 sequentially for both Ours and Ours-baseline configurations:

```bash
for fold in 0 1 2 3 4; do
  docker exec wsi_esca_cu128 bash -c "cd /workspace/Ours-GMMamba && python run_ours.py \
    --dataset TCGA-ESCA --fold $fold --epoch 100 \
    --use_hard_group_reweight True \
    --save_dir /workspace/results/Ours-GMMamba/TCGA-ESCA/fold_${fold}"
done
```

**Final comparison:** mean±std ACC/AUC/F1 across 5 folds vs GMMamba-native 5-fold numbers.

**Also run Stage 4 on Lung dataset** if ESCA shows improvement.

---

## 15. Acceptance Criteria

| Criterion | Threshold | Action if fail |
|---|---|---|
| Stage 0 unit tests pass | Must pass all 4 | Fix AHGR_module.py before any GPU run |
| No crash in Stage 1-3 | Must pass | Debug code; do not tune hyperparameters to hide crashes |
| Loss decreasing (not NaN/constant) | Must pass in Stage 1 | Check gradient flow; verify memory.clear_memory() called |
| AUC not significantly worse than baseline | ΔAUC > -0.01 on fold 0 | Reduce alpha and beta; do not change architecture |
| F1 not significantly worse than baseline | ΔF1 > -0.02 on fold 0 | Same |
| AUC improvement (desirable) | ΔAUC > +0.005 on mean 5-fold | If not, report as neutral result with ablation analysis |
| Generalizes to Lung | Any improvement on Lung AUC | Required for strong paper claim; neutral ESCA result alone is insufficient |
| w_i variance is non-trivial | std(w_i) > 0.05 across groups | If weights are always ≈1.0, entropy estimator is degenerate; reduce temperature |

---

## 16. Paper Claim Strategy

**If improves ESCA + Lung (ΔAUC > +0.005 on both):**
Strong claim: "AHGR consistently improves GMMamba by redirecting attention to hard groups across cancer types." Report in main results table. Ablations support mechanistic understanding.

**If improves ESCA only (ΔAUC > +0.005 on ESCA, neutral on Lung):**
Moderate claim: "AHGR improves performance on ESCA (small dataset, high inter-group variance) where hard-group bias is most severe. Domain-specific tuning of alpha/beta may be needed for Lung." Frame as dataset-characteristic result. Discuss why ESCA benefits more.

**If neutral on both (|ΔAUC| < 0.005):**
Honest reporting: "AHGR does not significantly improve or harm performance. Ablation analysis (alpha=0, beta=0) confirms the reweighting module is active but its signal is insufficient to overcome the limited training data. We identify this as a direction for future work with larger datasets." Do NOT inflate claims. Report the ablation showing no harm as a safety result.

**If harms performance (ΔAUC < -0.01):**
Do not submit in current form. Diagnose: is auxiliary head overfitting? Are hard groups actually noisy in ESCA? Consider using Option B (zero-parameter proxy) instead of Option A auxiliary head.

**What NOT to claim regardless of results:**
- Do not claim the method is computationally free (the aux head adds parameters and a forward pass)
- Do not claim interpretability without a visualization of which groups are classified as hard
- Do not claim the method works for all WSI tasks without testing on at least 2 datasets
- Do not report only the best fold — always report 5-fold mean±std

---

## 17. Notes and Open Questions

1. **Auxiliary head supervision:** Should the auxiliary linear head `φ` receive its own per-group supervision signal (pseudo-labels derived from slide label), or should it only be trained via gradient from the main loss flowing through `h_i'`? If detach=True (recommended default), the head receives NO gradient from the main loss, meaning it trains only if we add an explicit group-level loss (Option C companion). This is an important design decision: with detach=True and group_entropy_weight=0.0, the auxiliary head's weights are initialized randomly and never updated. This would make the entropy estimates meaningless. **Resolution needed:** Either (a) set detach=False for at least the early epochs to allow the main loss to train the head through h_i', or (b) always pair Option A with a small group_entropy_weight (e.g., 0.01) using pseudo-labels (slide label broadcast to all groups in the slide).

2. **Grouping consistency:** The `features_group` is loaded from a cached `.pkl` file (`f'{data_dir[0]}_{args.num_subbags}.pkl'`, core.py line 135). The grouping is computed once and fixed. This means the same patch always belongs to the same group across epochs. For AHGR, this is beneficial — the model can learn consistent hard/easy labels for each group over training. Verify that the cached grouping file exists for the ESCA dataset before running.

3. **IMM forward called with `first=True`:** The IMM_block.forward signature accepts a `first` parameter (IMM.py line 118) but this parameter is not used anywhere in the function body. It appears to be a legacy flag. Confirm this does not affect behavior.

4. **Number of groups (num_subbags):** The design assumes G groups per slide. The actual value of `args.num_subbags` for the ESCA experiment must be confirmed (likely 16 or 32). This affects the shape of `memory.msg_states` and the statistical meaningfulness of per-group entropy (with G=8, the entropy signal has only 8 data points per slide).

5. **CSS output shape ambiguity:** CSS.py line 41 computes `super_features = (matrix_MHA_super_feature + cross_super_feature).view(1,-1,512)`. The shape is `[1, G, 512]`. But `cross_super_feature` has shape `[1, 1, 512]` (a single vector), while `matrix_MHA_super_feature` has shape `[1, G, 512]`. The addition broadcasts `cross_super_feature` to all G groups. This means ALL group features are shifted by the same global vector. This is a design choice worth noting: CSS produces G per-group refined features, not a single slide-level feature. The classifier `ClassMultiMILTransformer` receives all G features plus a CLS token.

6. **Seed control:** For a fair comparison, Ours-GMMamba must use identical random seeds and data splits as the baseline. Confirm the baseline training script's seed handling and replicate exactly in `run_ours.py`.

7. **When to enable AHGR during training:** Consider a warmup strategy: disable AHGR for the first N epochs to let the auxiliary head develop meaningful entropy estimates before using them for reweighting. After N epochs (e.g., 10), enable reweighting. This can be implemented with a simple epoch counter in the training loop.

8. **GPU memory impact:** With detach=True, the auxiliary head adds a very small memory overhead (one linear layer, one forward pass per group per slide). With detach=False and gradient retention, the computation graph grows proportionally to G. For G=16 groups, this should be negligible, but should be measured in Stage 1.
