# HIER-MIL Full Project Context — Repository-Grounded Audit

**Generated:** 2026-08-07
**Scope:** Single self-contained audit of the HIER-MIL project for an external researcher.
**Method:** Inspection of actual source code, configs, splits, results, diagnostics, and logs. Every major claim cites a source file. Where something cannot be determined, it is marked `NOT FOUND IN REPOSITORY` or `UNCERTAIN — requires author confirmation`.
**Honesty caveat:** Several claims in earlier project notes are *negated or down-graded* by the current canonical evidence. This report follows the evidence, not earlier marketing.

---

# 1. Repository Overview

The repo root is `/home/minhtt/Gmmamba_ours`. It is a git monorepo with **two git submodules** (`Meta_Ours/` and `dsmil-wsi/`; see `git status` → ` m Meta_Ours`, ` m dsmil-wsi`).

```
Gmmamba_ours/
├── Meta_Ours/                          # HIER-MIL runner + core (submodule)
│   ├── run_ours.py                     # HIER-MIL trainer/predictor (786 lines)
│   ├── core_ours.py                     # train/val loop + total loss + loss warmup (608 lines)
│   ├── predict_candidate_e_fold.py      # eval script (legacy candidate-e)
│   ├── train_candidate_e_fold.py        # calibration-only training (legacy)
│   ├── models/
│   │   ├── AHGR_module.py               # Group entropy routing (172 lines)
│   │   ├── IER_patch.py                 # Patch entropy routing (154 lines)
│   │   ├── entropy_routing.py           # EntropyHead + Routing (159 lines)
│   │   ├── IMM.py                       # Intra-group Masking Mamba (156 lines) [symlink→GMMamba]
│   │   ├── CSS.py                       # Clustered Super Token block [symlink→GMMamba]
│   │   ├── classmodel.py                # ClassMultiMILTransformer [symlink→GMMamba]
│   │   ├── gmmamba_v7.py / gmmamba_v5_eaar.py   # ALTERNATIVE backbones (NOT used by canonical HIER)
│   │   ├── grace.py                     # GRACE LOO-JS reliability head (199 lines)
│   │   ├── calibration_loss.py / focal_loss.py / entropy_routing.py
│   ├── datasets/
│   │   ├── toloda_datasets.py           # H5 dataset loader (EXACT dataset class)
│   │   ├── pre_input_data.py            # KMeans grouping class (224 lines)
│   │   ├── split_flods.py, manifest.py, esca_5fold_csv/, camelyon16_5fold_csv/
│   ├── utils/
│   │   ├── createmode.py                # model factory → (basedmodel, classifymodel, memory, super_token_model)
│   │   ├── utils.py, generate_heatmaps.py, logger.py, eval_*.py
│   ├── tests/, docs/, w8yi_suite/, run_*_*.sh (legacy run scripts)
│
├── GMMamba/GMMamba/                    # the GMMamba baseline repo (standalone baseline = SAME IMM+CSS+cls)
│   ├── main.py, run_esca.py, train.py
│   ├── models/{IMM.py, CSS.py, classmodel.py}   # ← SAME modules shared with HIER
│   ├── datasets/, utils/createmode.py
│
├── dsmil-wsi/                            # submodule: DSMIL baseline code
├── ACMIL/  IBMIL/  MambaMIL/  TransMIL/   # external baseline code (each has run_esca.py etc.)
├── splits/
│   ├── canonical/TCGA-Lung/fold_{0..4}.csv  # FROZEN canonical (1043 slides, patient-stratified)
│   ├── TCGA-Lung/                          # OBSOLETE 647-slide split (label-correlated filter)
│   ├── TCGA-ESCA/                          # ESCA splits (156 slides) — NOT under canonical/
│   ├── TCGA-ESCA-152/, TCGA-ESCA-ResNet18/, TCGA-RCC_Sample/, TCGA-BRCA/
├── data/
│   ├── TCGA-Lung/all_features/*.h5        # UNI2-h 1536-D features (1043 files)
│   ├── TCGA-ESCA/features/*.h5            # ESCA features (separate dir)
│   ├── TCGA-LUAD/, TCGA-LUSC/, TCGA-RCC_Sample/
├── results/
│   ├── canonical/TCGA-Lung/{hier,ier,hier_identity}_seed42_fold*/   # OURS canonical runs
│   ├── sota_canonical/{ACMIL,MambaMIL,IBMIL,TransMIL,GMMamba}/TCGA-Lung/fold_0  # baselines_screens (~30ep)
│   ├── _quarantine_20260807/              # moved OBSOLETE/wrong/old bg results
│   ├── legacy_647/                        # runs on obsolete 647-split
│   ├── _archive/, _archive_foreign_baselines/
│   └── README.md
├── diagnostics/
│   ├── analysis_ladder_logit/             # CANONICAL patient-level stats (SUMMARY.md, tables 02–08)
│   ├── analysis_ladder_logit_esca/          # combined ESCA+Lung stats
│   ├── data/pred_logits_repro/              # logits reproductions (the canonical predictions source)
│   ├── scripts/  (mil_stats.py bootstrap/TOST/Cox recalib, run_analysis.py, harvest_predictions.py)
├── audit/
│   ├── standardize_fair_20260808.md          # fair-compare + selection sync (this session)
│   ├── A1_backbone, C_routing_measurement, F_calibration, A_sota_canonical, ...
├── scripts/
│   ├── run/ (run_one_baseline_lung_canonical.sh, run_sota_canonical_*.sh, run_candidate_*)
│   ├── run_fair_all.sh                    # NEW master wrapper for uniform protocol (7 methods)
│   ├── audit/*, maintenance/*, agent_*
├── reports/analyses/{selective,temperature_scaling,risk_coverage}*.md/tsv
├── research_os/                           # decision log, evidence ledger, experiment matrix
├── shared_evaluator.py                    # NEW patient-level evaluator (repo root)
└── HIER_MIL_DEEP_RESEARCH_PROMPT_V2.md    # earlier summary prompt
```

---

# 2. Research Task Definitions

## TCGA-Lung (CANONICAL)
- **Task:** Binary subtype classification — **LUAD (class 0) vs LUSC (class 1)**.
- **Classes:** 2 (from `splits/canonical/TCGA-Lung/fold_0.csv`).
- **Slide count:** **1043** per fold (each fold file has 1043 rows; each fold label 0=531, label 1=512).
- **Patient count:** **946**. Có **31 multi-slide patients**: 12 bệnh nhân có
  2 slide, các bệnh nhân còn lại có 3–10 slide. `1043−946=97` là số slide dư
  so với ánh xạ 1:1, không phải số bệnh nhân có đúng 2 slide.
- **Class balance:** 531/512 → prevalence **49%** (canonical).
- **Patient↔slide:** one row per slide; a patient may have 1 or 2 slides; multiple slides of the same patient can reach the test set independently.
- **Metric level:** PRIMARY **patient-level** — predictions of slides sharing a patient are aggregated (default **mean** of slide prob; "max" is an open question). Slide-level is secondary (`canonical/README.md`).
- **Multi-slide handling / CI:** bootstrap resampling is done **by patient**.
- **Train/val/test:** 5-fold CV patient-stratified, splits NOT contiguous. fold0 sizes test 215 / train 571 / val 257.
- **Aggregation mapping:** patient_id map from split_csv (`common_evaluator.py`); default mean of slide probs.

## TCGA-ESCA
- **Task:** Binary adenocarcinoma; 156 slides used.
- **Slides:** **156** (per-row pooled; `02_metrics_pooled.csv` n_slides=156). Patients 156 → 1:1 patient:slide.
- **Class balance (fold0):** label 1 = 90 / label 0 = 66 → prevalence 58%.
- **Splits:** `splits/TCGA-ESCA/fold_{0..4}.csv` — NOT under `splits/canonical/`. ESCA is "supportive" evidence in the same combined patient-level protocol; schema is `slide_id,label,split,patient_id,path`.
- **Metric:** patient-level (patient == slide here).

## Additional datasets (future/legacy only)
`TCGA-ESCA-152`, `TCGA-ESCA-ResNet18`, `RCC_Sample` (kidney), `BRCA`, `Evacuous`. Most have only smoke/legacy runs; not canonical.

---

# 3. INPUT DATA AND FEATURE PIPELINE

**Pipeline:** WSI → patch extraction → feature embedding → H5 storage → H5 loading → spatial KMeans grouping → model.

- **Foundation model:** **UNI2-h** (`feature_dim=1536`), detected dynamically in `run_ours.py:125–126` by reading the last dim of the first `.h5`.
- **Patch size / magnification:** UNI2-h; README states `patch 256 @20x` (`canonical/TCGA-Lung/README.md`).
- **Coordinate format:** `coords` (x,y). In the H5 for a sample slide both `coords` and `coords_patching` are present; features have shape `(1,11131,1536)`.
- **H5 structure (`toloda_datasets.py:26–29`):** reads `data['features']` → `np.array` and `data['coords']` → `np.array`; label is read from the CSV column.
- **Real patch counts (from the 1043 H5):** min **128**, max **46149**, mean **13003**, median **12922**, p25=18452, p75=18968.
- **Feature normalization:** inside backbone — `GMMambaV7` uses `l2_norm_input=True`; but the **canonical HIER/baseline path uses the IMM backbone, which receives raw features (no explicit L2 in the HIER path)**. Grouping runs on-the-fly: `grouping().coords_grouping(coords, features)` (KMeans) OR loads a pre-cached `{data}/{num_subbags}.pkl` when present (`core_ours.py:341–347`, `run_ours.py:474`).
- **Padding/truncation/sampling:** none in the loader; groups are variable-size.
- **Filtering:** none (no tissue-quantity filter in the loaded code).

**Files:** `Meta_Ours/datasets/toloda_datasets.py` (load), `pre_input_data.py` (grouping), `run_ours.py:115–126` (feature-dim detection).

---

# 4. CANONICAL SPLIT PROTOCOL

**CANONICAL — TCGA-Lung** (`splits/canonical/TCGA-Lung/`, FROZEN 2026-07-30):
- 1043 diagnostic slides, 946 patients.
- 5-fold CV; fold stratified by **patient** — no patient appears in two splits of the same fold (verified for fold0: 946 unique patient-split pairs).
- Each fold: train 571 / val 257 / test 215; every fold has 1043 rows; the 5 test sets together cover all 1043 slides.
- Class balance per fold ~531 (LUAD) / 512 (LUSC).
- Columns: `slide_id, patient_id, split, label, cohort`.
- Generated from `Meta_Ours/w8yi_suite/common/splits/TCGA-Lung/` (documented in README; source copy there).
- Checksums in `CHECKSUMS.md5`.
- **Leakage protection:** patient-stratified — no patient in two splits per fold (passed the check).

**OLD / OBSOLETE split — 647-slide** (`splits/TCGA-Lung/`):
- Its README documents label-correlated filtering: removes 242 class-0 vs 84 class-1 slides, shifting prevalence 49%→61%.
- ALL results on that set (e.g. old `results/.../GMMamba/TCGA-Lung/`, the "Direct" protocol) are **NOT comparable** to canonical; they are stored only for provenance in `results/legacy_647/` and `results/_quarantine_20260708/`. Surface ~0.97–0.99 values from that set must NOT be quoted as performance.

**ESCA (non-canonical):** `splits/TCGA-ESCA/` is not under `canonical/`. It is treated as supportive in the same combined patient-level statistics table.

---

# 5. GMMAMBA BASELINE — EXACT ARCHITECTURE

The standalone baseline (code in `GMMamba/GMMamba/`, whose predictions are reported as "baseline" in the canonical statistics) is **identical in structure to HIER minus IER/AHGR**.

`create_model(args)` (in both `createmode.py` files) returns:
```
basedmodel        = IMM_block(in_dim=1536, n_classes, dropout, layer=mambas_layer=1, mask_ratio)  # IMM
super_token_model = CSS_module(dim=512, n_classes, n_iter=1)                                      # CSS
classifymodel     = ClassTransformMILTransformer(args)                                            # attention classifier
memory            = Memory()                                                                      # token buffer
```

**Forward (baseline — same shape as HIER without IER/AHGR):**
```
features+coords → KMeans grouping → [G subbags]
for each group:  IMM_block(feat) →  [1,1,512]
stack → x [1,G,512]
CSS -> stoken_forward(x) → super features [1,512]  (CSS folds the G super-tokens into 1)
ClassTransformerMIL(x) → logits [1,2]
```

- **IMM_block** (`GMMamba/GMMamba/models/IMM.py`): peneripation projection, 2×BiMamba (d_state=16, d_conv=4, expand=2), ~20% masking (mask_ratio-driven), attention pooling → `[1,512]` unit-embedding per group.
- **CSS** (Clustered Super Token): max-pool over super-token patches, soft affinity cross-attention, MHA → `[1,512]` super-token.
- **ClassTransformerMILTransformer:** multi-layer attention over [class_token, super_tokens] → CLS head.
- **Parameters (from train.log, hier fold0 — baseline shares these counts):** `basedmodel 4.55M`, `classifymodel 1.05M`.
- **Optimizer:** AdamW lr=1e-4, wd=1e-5 (`main.py:51`).
- **No AHGR/IER in baseline.**

**Therefore:** the project's own "GMMamba baseline" = the SAME IMM+CSS+MIL-attention backbone. HIER is that backbone plus two entropy heads. The `GMMambaV7` (with its own EAAR entropy-routing) is **not** in the HIER forward path.

> ⚠️ Two things named "GMMamba" in-repo:
> (a) the standalone baseline (IMM+CSS+cls) — this is the comparison point;
> (b) `GMMambaV7` with EAAR self-routing — HIER did NOT stack on it. Because the baseline already has IMM (attention-masked Mamba) + CSS (attention over groups), full hierarchical attention **already exists in the baseline**; AHGR/IER only add entropy-based weighting on top.

---

# 6. HIER-MIL — EXACT ARCHITECTURE

Forward (from `core_ours.py` train/val), verified against code:

```
features+coords
  └─> KMeans groups → 10×[N_g, D]
  └─> [IERPatch]     → reweight each patch group [N_g, D]
  └─> IMM_block(feats_f)      → group embedding h_g  [1,512]
  └─> concat (over groups) h_all [1,10,512]
  └─> [AHGR]         → weighted h_all [1,10,512]
  └─> memory → x [1,10,1,512]
  └─> CSS.stoken_forward → [1,512] super-token
  └─> ClassTransformerMIL → logits [1,2]
```

Stage-shape table (default batch=1, G=10, D=1536):

| Stage | Input | Op | Output |
|------|------|----|----|
| features | [N,1536] | read H5 | dense [N,1536] |
| grouping | coords [N,2] | `coords_grouping` KMeans | 10×[N_g,1536] |
| IERPatch | [1,N_g,1536] | entropy-attn reweight | [1,N_g,1536] |
| IMM | [1,N_g,1536] | mask→BiMamba→attn pool | [1,512] |
| concat | 10×[1,512] | | [1,10,512] |
| AHGR | [1,10,512] | entropy weight | [1,10,512] |
| CSS | [1,10,512] | stoken_forward | [1,512] |
| classifier | [1,512] | attention + head | logits [1,2] |

**Parameter counts (train.log of canonical HIER):**
- basedmodel **4.55M**, classifymodel **1.05M**
- AHGR module: **1,026** params
- IER module: **199,939** params

---

# 7. EXACT BASELINE vs HIER DIFFERENCE

| Component | GMMamba baseline | IER-only | AHGR-only | HIER |
|---|---|---|---|---|
| Feature encoder | none (raw UNI2-f) | same | same | same |
| Grouping (KMeans G=10) | yes | yes | yes | yes |
| IERPatch | no | yes (`--use_ier_patch`) | no | yes |
| IMM | yes | yes | yes | yes |
| AHGR | no | no | yes (`--use_ahgr`) | yes |
| CSS | yes | yes | yes | yes |
| ClassTransformer | yes | yes | yes | yes |
| Aux loss | none | patch-CE (γp) | group-CE (γg) | patch+group |
| Added params | — | +199,939 | +1,026 | +200,965 |

**What going GMMamba→HIER acquires:** only the entropy heads (`Linear(1536,2)` for IERPatch IER, `Linear(512,2)` for AHGR) + small bottleneck attention (IER: `Linear(1536→128) + Linear(128→1)`). So the architecture difference is purely the two reweighting heads and two small aux CE losses.

**Module-off semantics:**
- `--use_ier_patch` off → `ier_patch_module.enabled=False` → IER returns x unchanged (`IER_patch.py` `return (x, None)`); module still constructed (params counted) but gated.
- `--use_ahgr` off → `ahgr_module.enabled=False` → pass-through (still constructed).
- `--ahgr_identity` → `identity_mode=True` → `w_eff = 1.0` (reweight dropped) BUT the entropy head still runs and aux loss is still applied. Clean control (see §27).
- Disabling a module still counts its params; if both disabled the behavior is literally the baseline.

---

# 8. GROUPING MECHANISM

`pre_input_data.py`:
- **Method used — `coords_grouping`:** `KMeans(n_clusters=self.groups_num, random_state=0, n_init='auto').fit(coords.cpu().numpy())`, `groups_num = args.num_subbags` (default **10**).
- **KMeans on coordinates ONLY** (`c_norm=False`; the coordinate-normalization snippet is commented out).
- **Group count:** G default 10.
- **Fixed across epochs?** KMeans re-runs per slide per forward; if a cached `{slide}_{num_subbags}.pkl` exists it is reused. Given fixed `random_state=0` + deterministic sklearn, grouping is effectively fixed across epochs per run (cache option guarantees this).
- **Within-group size:** variable; no padding/truncation.
- **Empty groups:** cannot practically occur (G ≤ patch count in practice).
- **Other methods present but NOT wired:** `embedding_grouping` (KMeans on features), `random_grouping`, `sequential_grouping`, `idx_grouping`. `coords_grouping` is the one used.

**Pseudocode:**
```
def coords_grouping(coords, features):
    k = KMeans(n_clusters=num_subbags, random_state=0, n_init='auto')
    k.fit(coords.cpu().numpy()); labels = k.labels_
    indices = [argwhere(labels==c) for c in unique(labels)]
    return [features[idx] reshaped for each c]
```

---

# 9. IERPATCH — FULL CODE AUDIT

`IER_patch.py`.

**Input:** `x [1,N,D]` raw patch features for one group.
**Entropy head:** `patch_log, probs, entropy = self.entropy_head(x)`; entropy = normalized Shannon entropy across a multi-class head, `−Σ p·log p / log C`, `p = softmax(logits/tau)`, tau default 2.0.
**Attention logs:** bottleneck `Linear(1536→128) → Tanh → Linear(128→1)` → `attn_logits [1,N,1]`.
**Routing** (`EntropyRouting`):
```
g(H) = H (linear)  or  4·H·(1−H)
score   = attn_logits + alpha·H
W       = softmax(score, dim=1)            # sum = 1
scale   = clamp(W·N, w_min=0.5, w_max=2.0)
x_rw    = x · scale                        # per-patch reweight
```
- Uses scale `W·N`, NOT explicit mean-normalization.
- **Aux loss:** **bag-level pooled, NOT per-patch**: `pooled = mean over patches of patch_logits` per group; caller averages across groups → CE(pooled, label). `aux_pool='weighted'` → `(W·patch_logits).sum`. Default `mean`.
- **No residual link** — reweight multiplies x directly.
- `detach_entropy=False` (grad flows into entropy head). `use_random_routing` swaps H with a random value.
- **Params:** ~199,939 total.

**Config flag defaults:** `use_ier_patch pt/T`, `patch_alpha 0.5`, `patch_tau 2.0`, `patch_entropy_mode linear`, `patch_w_min 0.5`, `patch_w_max 2.0`, `gamma 0.01 (arg) / 0.1 (canonical scripts)`.

---

# 10. AHGR — FULL AUDIT

`AHGR_module.py`. **Input:** `[1,10,512]` group embeddings (concatenated IMM outputs).
**Entropy head:** `_MultiClassEntropyHead(512, C, temperature)` → `z_g = φ(h_g)=Linear(512,C)`; `softmax(z/tau)`; `H_norm = normalized Shannon / log C`.
**Routing formula (code-exact):**
```
linear:    H_eff = H
parabola:  H_eff = 4·H·(1−H)
w_raw = 1 + (alpha+beta)·H_eff − beta              # alpha=0.5, beta=0.3
w     = clamp(w_raw, w_min=0.5, w_max=2.0)
w     = w / w.mean(dim=1, keepdim=True)             # AFTER clamp, per-slide
h'    = w_hier  (or w=1 if identity) * h
```
**Normalization:** yes — `w = w / w.mean()` when group dim>1. Mean weight ≈ 1 exactly.

**Identity control** (`identity_mode`):
- `w_eff = ones_like(w)` → reweight dropped; `w` (logged) is still the learned reweighted value;
- entropy head runs; logits `z` produced and **aux loss still applied** on `z`; so identity keeps entropy head + aux gradients intact and only forces the applied weight to 1. **Clean control.**
- `use_random_routing` replaces H with random.

**Aux loss (AHGR):** pooled group CE: `CE( mean_g(z_g), slide_label )`. Not per-group.

**Config:** `group_alpha 0.5, group_beta 0.3, group_w_min 0.5, group_w_max 2.0, group_tau 1.0, group_entropy_mode linear, group_aux_gamma 0.1 (canonical), 0.01 (arg default)`.

---

# 11. IMM AUDIT

`GMMamba/GMMamba/models/IMM.py` — IMM_block (intra-group masking Mamba):
- input `[B,C,N]` → expand → fc→512 → `BiMamba1 (d_state=16, d_conv=4, expand=2)` → residual
- **group masking:** tanh-MLP attention → softmax → mask bottom ~20% (mask_ratio-driven; bottom fraction observed ~0.2)
- `BiMamba2` → attention-pool → `[B,1,512]` group embedding
- The forward passes `first=True`.
- Residual inside Bi-mamba; does not change token count (masking does). Not HIER-specific — it is backbone.

---

# 12. CSS AUDIT

`CSS.py` (`CSS_block`, Clustered Super Token):
- **Input** `[B,N,1,C]` (memory tokens), output `[1,512]`.
- max-pool over super-token patches → `max_super_feature`.
- `affinity = bmm(x, max_super^T) → softmax(dim=1)` (soft assignment), `cross = bmm(affinity^T, x)`.
- MHA(query=cross_super, key=x, value=x); `matrix = bmm(affinity, MHA)`, `super = (matrix+cross).view(1,-1,512)`.
- **Super assignment is SOFT (softmax affinity), single super-token per slide** → strong compression. Part of baseline.

---

# 13. MAMBA / MAMBA-BACKEND AUDIT

- For `IMM`, two `BiMamba(d_model=512, d_state=16, d_conv=4, expand=2)` layers on the pre-grouping sequence.
- Import: `from mamba.mamba_ssm import BiMamba, Mamba, SRMamba` with a `fallback_conv` path.
- **Sequence ordering:** per group the sequence order = that of the in-group index (from KMeans label order), not a spatial Hilbert fill; no explicit positional embedding in the raw path (CSS has no explicit pos either).
- **What the baseline can already model:** confidence/logit-based effective attention inside IMM attention + CSS max/attn. Because the baseline already has IMM (attention-masked Mamba) + CSS (attention over groups), it already focuses on important patches/groups — a key reason extra routing can be redundant on this strong backbone.

---

# 14. FULL TENSOR FLOW (canonical: 1 slide, G=10, D=1536→512)

```
Raw H5: N features             N ~ 13003 (min 128, max 46145)
coords                            [N,2]
KMeans(G=10) → groups           10 × [N_g, 1536]
[IERPatch]  per group → reweight [1,N_g,1536]
IMM per group                     [1,512]×10
concat                            [1,10,512]
[AHGR]                            [1,10,512]
memory → x                        [1,10,1,512]
CSS                               [1,512]
cls head → logits                 [1,2]  → softmax → Y_prob [1,2]
```

---

# 15. TRAINING OBJECTIVE & LOSS

Exact (from `core_ours.py:449–456`):
```
L_total = L_slide  (intersection entropy, label_smoothing ε)     # ε=0.0 canonical
        + γ_group(epoch) · L_group_aux        # AHGR pooled group CE
        + γ_patch(epoch)  · L_patch_aux       # IER pooled patch CE
        + λ_ent · L_entropy_reg               # default 0.0
        + w_base·L_grace_base + λ_unc·L_grace_unc   # GRACE only if --use_grace
```
- `L_slide`: CE on final logits vs slide label.
- `L_group`: `CE(mean_g(z_g), label)` (AHGR).
- `L_patch`: `CE(mean_g(pooled_patch_logits_g), label)` (IER).
- **Warmup / ramp:** `γ(epoch) = target_γ · min(1, epoch/aux_warmup)`, `aux_warmup_epochs = 5`.
- **Canonical γ:** `patch_aux_gamma=0.1`, `group_aux_gamma=0.1` (canonical hier config). **argparse default is 0.01/0.01** — canonical scripts override to 0.1. ⚠️ discrepancy to note.
- No class weights. AdamW wd=1e-5. CosineAnnealingLR `(T_max=100, eta_min=1e-6)`.
- Criterion: `nn.CrossEntropyLoss(label_smoothing=0.0)`.

---

# 16. GRADIENT FLOW AUDIT

| Component | losses |
|---|---|
| IMM (basedmodel) | L_slide (+ grad through aux via h), L_aux (flow) |
| IERPatch (head/attn) | L_patch_aux & L_slide (via reweighting) |
| AHGR entropy head | L_group_aux & L_slide (via w) |
| CSS | L_slide |
| classifier | L_slide |

- IER gets gradient from both patch-aux (pooled logits) and main CE (through the reweighted features).
- AHGR gets gradient from group-aux and indirectly from L_slide (since `h' = w·h`, `w=f(H)`).
- **No detach in HIER default** (IER `detach_entropy=False`). GRACE detaches `alpha`/`target` explicitly (`grace.py:153,164`).
- Backward: `total_loss.backward()` + `clip_grad_norm_(params, 1.0)`, single batch=1/step.

---

# 17. CANONICAL TRAINING CONFIGURATION

From `config.yaml` of the canonical hier run (and `run_ours.py` defaults):

| setting | value |
|---|---|
| optimizer | AdamW, lr=1e-4, wd=1e-5 |
| scheduler | CosineAnnealingLR(T_max=100, eta_min=1e-6) |
| batch | 1 (slide) |
| epochs | up to 100 (early stop ~ best) |
| early stopping | patience 20 |
| seed | 42 |
| grad clip | norm 1.0 |
| AMP | bfloat16 autocast |
| dropout | 0.25 |
| label smoothing | 0.0 |
| num_workers | 0 |
| model | IMM(512,0.25)+CSS+classifier |
| AHGR | alpha0.5,beta0.3,w[0.5,2.0],tau1.0,linear,gamma0.1,warmup5, identity False |
| IER | alpha0.5, tau2.0, linear, w[0.5,2.0], gamma0.1, warmup5 |
| SWA | enabled |
| GRACE | off |
| IERPatch gamma | 0.1 (canonical override; default 0.01) |

---

# 18–19. EXPERIMENT & ABLATION INVENTORY

**Canonical, complete (in `results/canonical`):**
- `hier` (IERPatch+AHGR) Lung × 5 folds — complete, metrics present.
- `ier` (IER only, no AHGR) × 5 — complete.
- `baseline` — patient-level via logits repro in `diagnostics/data/pred_logits_repro` (not a `results/canonical` dir, but present).
- `hier_identity`: Lung **fold0, fold1, fold2** complete; **fold3** run dir exists but **no metrics** (incomplete). (Identity control, 1-fold aggregated where metrics exist.)

**Ablations / extra (quarantined/archival, most single-fold):**
- `diagno*_`, `diag2_ahgr_only` fold0 0.9226, `diag3_ahgr_only_fold1` 0.9700 — non-canonical.
- GRACE runs (single-fold): primary `.96–.98`, random/uniform/reversed/control — non-canonical Fold0 only.
- P-multi-seed (seed 42/123/456) on the **obsolete 647 split** — NOT valid for canonical claims.
- Foreign baselines (fold0 screens, ~30ep): ACMIL, DSMIL, MambaMIL, IBE, TransMIL, GMMamba — see §34.

**Multi-seed: only on the obsolete 647 split → not usable for canonical claims.** The currently agreed evaluation is seed-42 canonical 5-fold (and patient-level pooled); multi-seed is **incomplete/unavailable** on canonical.

---

# 20. TCGA-LUNG — PER-FOLD RESULTS

**Slide-level per-fold (from each `results/canonical/TCGA-Lung/{mode}_seed42_fold*/metrics.json`, `"auc"`):**

| Mode | fold0 | fold1 | fold2 | fold3 | fold4 | mean |
|------|-------|-------|-------|-------|-------|------|
| hier | 0.9261 | 0.9578 | 0.9627 | 0.8829 | 0.9585 | 0.9376 |
| ier  | 0.9647 | 0.9416 | 0.9523 | 0.9090 | 0.9474 | 0.9430 |
| identity | 0.9428 | 0.9447 | 0.9545 | (—) | (—) | — |

**Patient-level pooled (the CANONICAL metric; all three in `analysis_ladder_logit`):**
From `02_metrics_pooled.csv`:

| metric | baseline | hier | ier |
|--------|----------|------|-----|
| AUROC (95% CI) | 0.9393 (0.9203–0.9557) | 0.9413 (0.9241–0.9569) | 0.9317 (0.9112–0.9504) |
| AUPRC | 0.9277 | 0.9230 | 0.9104 |
| ACC | 0.9022 | 0.9099 | 0.9003 |
| Brier | 0.0937 | 0.0886 | 0.0950 |
| ECE | 0.0963 | 0.0891 | 0.0961 |
| NLL | 1.464 | 1.856 | 1.579 |
| AURC (risk-cov.) | 0.0469 | 0.0501 | 0.0873 |
| cal_slope | 0.1925 | 0.1801 | 0.1821 |
| n_patients | 946 | 946 | 946 |

---

## 21–22. ESCA + DATASET-DEPENDENT BEHAVIOUR

**ESCA patient-level pooled (`analysis_ladder_logit_esca/02_metrics_pooled.csv`):**
| metric | baseline | ier |
|--------|----------|-----|
| AUROC (95% CI) | 0.9465 (0.9031–0.9819) | 0.9532 (0.9179–0.9820) |
| AUPRC | 0.9485 | 0.9657 |
| ACC | 0.9103 | 0.9038 |
| Brier | 0.0906 | 0.0969 |
| ECE | 0.0946 | 0.0997 |
| n | 156 | 156 |

- **ESCA HIER is NOT present** in these tables — no ESCA-hier in any canonical analysis. (Older direct-ESCA runs claimed hier>ier but were not reprocessed into canonical.)
- From canonical-only evidence: ier ≈ **+0.007 AUROC over baseline** on ESCA, but n=156, CI wide (SE ~0.02), and not TOST-available. It is a **weak / not-established positive**.

**Dataset comparison:**
| | Lung | ESCA |
|--|--|--|
| slides | 1043 | 156 |
| patients | 946 (31 multi-slide) | 156 (1:1) |
| class | LUAD vs LUSC (49%) | binary (58%) |
| baseline AUROC | 0.939 | 0.947 |
| CI SE | ~0.009 | ~0.020 |
| hier in canonical | yes | no |
| message | equivalence | weak positive ierzi, unconfirmed |

---

# 23. STATISTICAL ANALYSIS

`analysis_ladder_*` (bootstrap/milestone_stats):
- **Bootstrap by patient** (n_boot=2000), CIs on AUROC, AUPRC, ACC, etc.
- **Paired bootstrap** `04_paired_bootstrap.csv` — p two-sided + Holm.
- **TOST equivalence** `05_tost_equivalence.csv` — margin AUROC 0.02 (cal_slope 0.10), 90% CI.
- **DeLong per-fold** `03_delong_perfold.csv` + Holm.
- **Results (Lung):**
  - baseline vs hier AUROC: **equivalent** (−0.0023, 90% CI within ±0.02, p_tost=0.005).
  - baseline vs ier AUROC: **underpowered** (+0.0072, min detectable 0.021) — cannot conclude.
  - hier vs ier AUROC: **underpowered** (+0.0096).
  - Brier: all three pairwise **equivalent** (margin 0.02).
  - cal_slope: all three **equivalent** (margin 0.10).
- **After Holm correction: no pairwise comparison is significant** (`ear pedont_holm` all False). min_detectable_margin ~0.013–0.021.

---

## 24–25. CALIBRATION & ROUTING DIAGNOSTICS

**Calibration:**
- ECE baseline .0963 / hier .0891 / ier .0961 (hier slightly lower).
- Brier baseline .0937 / hier .0886 / ier .0950 (hier best).
- Cal_slope ~0.18–0.19 → all modes strongly overconfident.
- **Temperature scaling** (`reports/analyses/temperature_scaling_report.md`, GMMamba temp≈ x): methodology LIMITATION documented — analysis-diagnostic, not validation-only; not used as a claim.

**Routing diagnostics (`routing_stats_slide.csv`, hier):**
- `w_mean = 1.0` (mean-normalized per slide — exact); `w_std ~0.06–0.12`; `w_ratio_max_min ~1.2–1.4`; `clamped% = 0`.
- `H_mean ~0.03–0.08` → entropy head near collapse; routing is **low dispersion (`±10–20%` of mean)** and weakly informative.

---

## 26–33. ROUTING-IMPORTANCE / MODELS / CONTROLS / SEEDS

- **Mechanism validation (e.g. group/permutation LOO) for IER/AHGR: `NOT FOUND IN REPO`.**
- **Identity control (AHGR_identity ¶): fold0 hier slide-AUROC 0.9428 vs hier fold0 0.9261; identity fold1 0.9447, fold2 0.9545; fold3 incomplete (no metrics). Multi-fold identity not aggregated. Single-fold difference must not be over-read.**
- **Random routing (`--use_random_routing`): code exists (IER + AHGR flags); NO canonical result with random routing found in results. Not established.**
- **GRACE:** `research_direction.md` — **"Stop GRACE …"** method expansion; GRACE-Reg/uniform failed selection gates. Code exists; prior runs single-fold/non-canonical (~30–50ep).
- **Multi-seed:** only on obsolete 647 → not usable for canonical claims. `high` variance seed claim not established on canonical.
- **Compute:** RTX 4090 24GB (nvidia-smi), env `gmmamba`, torch ~2.2–2.4, AMP bf16. Train ~1.06s/it → ~10 min/epoch for Lung (571 train) → ~15–19h/fold at 100ep.

---

## 34. EXTERNAL BASELINES

- **Repos:** ACMIL, DSMIL, MambaMIL, IBMIL, TransMIL, GMMamba (submodules/dirs).
- **Screens:** fold0 ~30–50ep, code val-AUC selection (`sota_canonical/sc*metrics.json` slide-level): ACMIL ~0.979, MambaNAIL ~0.974, GMMamba ~0.954, IBE ~0.928, TransMIL ~0.97 (some not completed on this fold — see `audit/A_sota_canonical.md`). **These are slide-level fold0 screens, NOT full 5-fold; NOT patient-level; do NOT mix with the pooled canonical numbers**. Same UNI-2 1536 features.
- **Fairness:** old screens used code val-AUC-from-chip0 vs the new joint val_auc+val_f1 ≥ 15 gate adopted for OURS. This was raised in `audit/standardize_fair.md`; refresh not yet completed.

---

## 35–36. Overall results + negative evidence

**Patient-level pooled (comparable) — Lung:**
- AUROC: baseline 0.9393, hier 0.9413, ier 0.9317 → all statistically equivalent.
- Best Brier 0.0886 / best ECC 0.0891 (hier).
- ESCA: ier 0.9532 > base 0.9465 (+0.007, n=156, unpowered).

**Negative/null evidence (as a whole submission):**
1. "HIER improves AUROC" → NOT supported (equivalent).
2. "IER improves ranking" → underpowered (direction slightly worse).
3. "identity ≈ learned routing" → equivalence, routing no clear.
4. Brier/ECE direction hier lower, no significance.
5. GRACE route declared failed.
6. Temperature scaling confounds any raw calibration "claim".
7. multi-seed canonical unavailable; obsolete split shows variance but not usable.

---

## 37. CLAIMS: supported vs unsupported

**Supported:**
- Equivalence of baseline/hier / baseline/ier on AUROC (Lung, TOST).
- hier has Brier/ECE numerically lowest (no significant gain).
- identity control is clean (w=1, entropy+aux kept).
- routing weights effectively uniform (entropy collapse, low dispersion).

**Weakly/ not established:**
- ESCA hier (not canonical).
- Approved random/identity routing controls (multi-fold).

**Contradicted (by canonical evidence):**
- Prior claim "HIER improves AUROC/AUPRC" (canonical: delta equivalent/underpowered).
- "IER improves ranking" (direction slightly worse).
- "AHGR learns meaningful routing" — routing near-collapsed + equivalence.

---

## 38–39. selective prediction / visualization

- `reports/analyses/selective_*` and `risk_coverage` tables were computed on the **obsolete Direct (647)** protocol → **not canonical evidence.** Canonical AURC (Lung pooled, `08_risk_coverage`): baseline 0.0469, hier 0.0501, ier 0.0873 — exploratory only; no selective-prediction claim.
- `generate_heatmaps.py` exists (patch IER + group AHGR) but **no committed heatmap output in repo** → visualization evidence insufficient.

---

## 40. DATA-LEAKAGE / PROTOCOL RISKS

**Confirmed:**
- Old 647 split label-correlated filtering (obsoleted/quarantined).
- Prior (Direct path) protocol mismatches: selection / epochs / evaluation level.
- `predictions.csv` for canonical runs lacks a `patient_id` column; the patient mapping is applied later in the stats script (easy to get wrong).
- old-style AS fits on val vs cross-fold; TS done as cross-fold diagnostic (documented).

**Potential:**
- Mean-vs-max patient aggregation unspecified/open.
- Pooled CI treats each slide's patient-affiliation — duplicate slides of the same patient become repeated samples; `n_patients` is correct but slide duplications add slight CI dependence.
- Model selection on val split (standard; no test leaking).

No obvious test-set leakage found; labels drawn from split CSV only.

---

## 41–43. Research direction, replaceability, TODO

**Direction** (`research_os/`): stop method expansion; focus analysis or pivot. No explicit deadline; venue unstated.
**Replaceability:**
| Component | effort | file |
|---|---|---|
| IERPatch | easy (standalone nn) | IER_patch.py |
| AHGR | easy | AHGR_module.py |
| KMeans | easy | pre_input_data.py |
| IMM | moderate (internal) | IMM.py |
| CSS | easy | CSS.py |
| GRACE | easy | grace.py |

**TODO/open:** 
- run/confirm fair baselines with the joint gate refresh.
- ESCA - hier canonical; multi-seed canonical; patient aggregation (mean vs max);
- aux gamma canonical override (0.1 vs argparse 0.01) — document/decide.
- method-selection / model valuation.

---

## 44. REPRODUCTION COMMANDS

```bash
# HIER Lung fold (canonical)
cd Meta_Ours
python run_ours.py --fold 0 --split_csv .../splits/canonical/TCGA-Lung/fold_0.csv \
  --feature_dir .../data/TCGA-Lung/all_features \
  --output_dir results/canonical/TCGA-Lung/hier_seed42_fold0 \
  --n_classes 2 --epoch 100 --seed 42 --use_ier_patch --use_ahgr \
  --patch_aux_gamma 0.1 --group_aux_gamma 0.1

# IER-only: same minus --use_ahgr
# baseline: both flags off
# identity: --ahgr_identity
# ESCA: --split .../splits/TCGA-ESCA/fold_0.csv --feature_dir .../data/TCGA-ESCA/features

# patient-level stats
python diagnostics/run_analysis.py --pred_dir diagnostics/data/pred_logits_repro \
  --out_dir analysis ... --margin_auroc 0.02 --n_boot 2000
```
(`feature_dir`/`split_csv` are machine paths; env `source scripts env.sh` / `gmmamba`.)

---

## 47. FINAL FACT SHEET
```
PROJECT: HIER-MIL
PRIMARY BACKBONE: GMMamba-repo / IMM-block + CSS + ClassTransformerMIL (the baseline itself IS the
              hierarchical GMMamba model; HIER adds IERPatch + AHGR entropy routing)
PRIMARY TASK: binary LUAD vs LUSC subtype classification
CANONICAL DATASET: TCGA-Lung (1043 slides, 946 patients, prevalence .49); TCGA-ESCA (156) supportive
FEATURES: UNI-2-h 256@20 ~1536-D frozen
MAIN MODEL: Image → KMeans(10) → [IERPatch] → IMM → [AHGR] → CSS → transformer classifier
IER MECHANISM: softmax(attn + alpha*H)·N, x·scale; pooled patch CE
AHGR MECHANISM: w = clamp(1+(alpha+beta)*H − beta), mean-normalized; pooled group CE
GROUPING: KMeans coords-only, G=10, seed 0
LOSS: L_slide + gammaG L_group + gammaP L_patch (warmup)  [+ GRACE if used]
MAIN LUNG RESULT: baseline 0.9393 / hier 0.9413 / ier 0.9317 (all equivalent)
MAIN ESCA RESULT: baseline 0.9465, ier 0.9532 (no hier canonical)
IDENTITY CONTROL: aux+grad kept, weights=1 (clean)
CALIBRATION: ECE hier 0.0891, Brier 0.0886 (all equivalent)
MULTI-SEED: only on obsolete split → not canonical
KNOWN FAILED: GRACE route
STRONGEST POSITIVE: ESCA ier vs base +0.007 (n=156, unpowered); slight hier cal
STRONGEST NEGATIVE: Lung AUROC equivalence, routing collapse (H~0)
SELECTIVE PRED: none canonical
MAJOR UNKNOWNS: ESCA-hier, aggregation mode, fair bench refresh, multi-seed canonical, gamma override
```

---

## 48. MACHINE-READABLE EXPERIMENT SUMMARY

```yaml
datasets:
  TCGA-Lung:
    slides: 1043; patients: 946; task: binary LUAD-vs-LUSC; folds: 5; prev: .49
  TCGA-ESCA:
    slides: 156; patients: 156; folds: 5; prev: .58
models:
  baseline:
    name: GMMamba (IMM + CSS + classifier)
    params: ~5.60M
  hier:
    components: [IER(199,939), AHGR(1,026)]
    added_params: 200,965
  ier:
    components: [IERPATCH]; added_params: 199,939
results:
  lung:                       # patient-level pooled, canonical
    baseline: {auroc: .9393, brier: .0937, ece: .0963}
    hier:     {auroc: .9413, brier: .0886, ece: .0891}
    ier:      {auroc: .9317, brier: .0950, ece: .0961}
  delta_base_hier: {auroc: -.0023, brier: +.0050}      # TOST equivalent (p_tost .005)
  delta_base_ier:  {auroc: +.0072}                     # underpowered
  after_holm: no significant pairwise
  esca:
    baseline: {auroc: .9465, brier: .0906, ece: .0946}
    ier:      {auroc: .9532, brier: .0969, ece: .0997}
    hier: null
controls:
  identity:  {implemented: true, folds complete: folds0-2, w_eff=1, aux+entropy kept}
  uniform:   not canonical
  random_route: flag only, not canonical
  temperature_scaling: analysis script; not a claim
negative_evidence:
  - Lung auroc all equivalent (TOST) after Holm none significant
  - IER not improve ranking vs base (direction slightly worse)
  - routing weights low dispersion (w_std~.06, H~0)
  - GRACE route declared failed
  - 647-split obsolete (label-filtered)
failed_directions: [GRACE, uniform-identity proxy, 647-split]
missing_information:
  - ESCA-layer multi full canonical folds (no hier canonical on ESCA)
  - multi-seed on canonical split
  - patient mass aggregation (mean vs max)
  - aux gamma 0.1 (canonical) vs 0.01 (arg default) - must be documented
  - fair comparison refresh (sota vs ours) not re-running
  - temperature scaling not validation-gated
```

---

*This audit document describes the repository's factual state as of generation. Canonical results come from the files named above. Earlier marketing notes that conflict with these facts should be treated as superseded.*
