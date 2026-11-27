# Model cards: MIL-A (HIER) and MIL-B (IER)

Closes R12. Both models are **audited objects** in `manuscript/paper.tex` (their frozen
out-of-fold predictions are analyzed) — **not retrained or modified** to produce this card. This
is a read-only forensic audit: source code, config/provenance YAML, checkpoint metadata (loaded
with `torch.load`, no forward pass), and file hashes, all inspected in place. Any fact that could
not be located after a real search is marked **UNKNOWN**, not guessed. `Meta_Ours` and
`GMMamba/GMMamba` refer to submodule/mirror directories in this repository, not external projects.

## Naming (verified against source)

`soict_siteconfound/inference_supplement.py:132`: `names = {"hier": "MIL-A", "ier": "MIL-B"}`.
"HIER" and "IER" are internal ablation-run names of one shared architecture, not two independent
model families — see Sect. 2.

## 1. MIL-A / HIER

**Identity.** "HIER-MIL" = *Hierarchical Intra/Inter-group Entropy Reweighting MIL* per
`Meta_Ours/models/IER_patch.py:3`. Despite the name, the backbone is an attention-based MIL model
with a Mamba (state-space) instance encoder, not a classical hierarchical-attention (e.g. HIPT)
design — "hierarchical" here refers to the two-level (patch-group, group-bag) entropy-reweighting
scheme, not the encoder architecture.

**Architecture.** Shared backbone with MIL-B (Sect. 3), plus **both** optional reweighting
modules enabled: `IERPatch` (patch-level) and `AHGR` (group-level, "Adaptive Hard Group
Reweighting"). Config: `use_ahgr: true`, `use_ier_patch: true`
(`results/canonical/TCGA-Lung/hier_seed42_fold0/config.yaml:57,60`, re-verified directly this
session). AHGR hyperparameters: `alpha=0.5, beta=0.3, w_min=0.5, w_max=2.0, temperature=1.0,
group_aux_gamma=0.1`.

**Checkpoints** (`results/canonical/TCGA-Lung/hier_seed42_fold{0-4}/best_model.pth`, 5 folds):

| Fold | Size (bytes) | Saved (local time) | `best_epoch` | `best_val_auc` |
|---|---|---|---|---|
| 0 | 27,442,850 | 2026-08-04 07:45:08 | 43 | 0.8764 |
| 1 | 27,442,850 | 2026-08-04 16:17:35 | 25 | 0.8888 |
| 2 | 27,442,850 | 2026-08-04 17:58:19 | 20 | 0.8812 |
| 3 | 27,442,850 | 2026-08-05 03:22:14 | 17 | 0.9020 |
| 4 | 27,442,850 | 2026-08-05 09:43:06 | 31 | 0.8757 |

Loaded (fold 0, CPU, no forward pass) top-level keys: `basedmodel, super_token_model,
classifymodel, ahgr_module, ier_patch_module, epoch` — `epoch` matches `metrics.json`'s
`best_epoch`. **No git commit hash, seed, or config is embedded inside the `.pth` file itself**;
that provenance lives only in the sibling `provenance.yaml`/`config.yaml`.

**Provenance gap found during this audit (reported, not hidden):** `provenance.yaml` records the
training-time hash of `models/IMM.py` as `sha256_IMM_py:
63c96318f3593f30786138ce6ebbd0b858c95e96c27c760684f67a4c96539746`. The CURRENT on-disk
`GMMamba/GMMamba/models/IMM.py` (byte-identical to `Meta_Ours/models/IMM.py`) hashes to
`96573424020bae64efc3b53e7a07cada9b99dac129fd6509f03e6104395ad02e` — **different**. The recorded
`git_meta_sha` (`6779549d2c994fd88d973fbb097cd99d9e0817dd`) also has yet a third, different hash
for this file, and `provenance.yaml` itself records `git_root_dirty: true` /
`git_meta_dirty: true` at training time. **Conclusion: the exact `IMM.py` source that produced
these checkpoints is not reconstructable from current git history — only its recorded hash
survives, and it matches neither the referenced commit nor the current working file.** This is a
real, disclosed gap, not resolved by this audit (resolving it would require retraining or
recovering an untracked working-tree snapshot, both out of this round's scope).

**Encoder features:** UNI2-h (1536-d), `feature_dir` identical to MIL-B (Sect. 3).

## 2. MIL-B / IER

**Identity.** The ablation variant of the same architecture with only `IERPatch` (patch-level
entropy reweighting) enabled and `AHGR` disabled — `CANONICAL_PROTOCOL.md:55`: "baseline +
IERPatch (patch-level reweighting) added." No standalone one-line gloss of "IER" in isolation was
found anywhere in the repository outside this ablation-table context; the expansion above is
read directly from the ablation description, not inferred.

**Architecture.** Identical backbone to MIL-A. Config: `use_ahgr: false`, `use_ier_patch: true`
(`results/canonical/TCGA-Lung/ier_seed42_fold0/config.yaml:57,60`, re-verified). One further
config difference from MIL-A found and worth flagging even though AHGR is off and it therefore
has no forward effect: `group_aux_gamma: 0.01` (vs. MIL-A's `0.1`) — a real, recorded config
difference between the two runs, not a copy-paste artifact of the audit.

**Checkpoints** (`results/canonical/TCGA-Lung/ier_seed42_fold{0-4}/best_model.pth`, 5 folds):

| Fold | Size (bytes) | Saved (local time) | `best_epoch` | `best_val_auc` |
|---|---|---|---|---|
| 0 | 27,442,850 | 2026-08-03 03:00:20 | 46 | 0.8847 |
| 1 | 27,442,850 | 2026-08-02 19:46:57 | 17 | 0.8836 |
| 2 | 27,442,850 | 2026-08-03 08:16:16 | 15 | 0.9259 |
| 3 | 27,442,850 | 2026-08-03 12:27:35 | 17 | 0.9330 |
| 4 | 27,442,850 | 2026-08-04 04:49:43 | 47 | 0.8740 |

Same top-level checkpoint structure as MIL-A (`ier_patch_module` present, `ahgr_module` present
but inert since `use_ahgr=false`). Same `IMM.py` provenance-hash gap as MIL-A applies (shared
source file).

## 3. Shared details (identical for both models)

- **Backbone**: `IMM_block` (intra-group masking Mamba) — 512-d projection, two `BiMamba` blocks
  (`d_model=512, d_state=16, d_conv=4, expand=2`), instance-level softmax mask-attention
  (`mask_ratio=0.3`), group-attention pooling. Then `CSS_block` (`dim=512, n_iter=1`) →
  `ClassMultiMILTransformer` (`embed_dim=512, num_layers=1`, cls-token multi-head self-attention,
  `heads=8, dim_head=64, dropout=0.1`, class defaults not overridden) → `Linear(512,2)` head.
  Instance-encoder dropout `0.25`. Pooling is learned softmax attention at both levels, not
  mean/max pooling. `feature_dim=1536`, `num_subbags=10`, `label_smoothing=0.0`.
- **Encoder / features**: UNI2-h (Mahmood Lab, ViT-Giant, DINOv2 self-supervised, 1536-d),
  pre-extracted to `data/TCGA-Lung/all_features` (identical path for both models, all folds).
  1043 per-slide `.h5` files, each SHA-256-hashed in `data/TCGA-Lung/TCGA-Lung_feature_manifest.json`
  (manifest itself hashed in `data/TCGA-Lung/provenance.json`). **No hash or version identifier
  for the UNI2-h encoder checkpoint weights themselves was found anywhere in this repository** —
  UNKNOWN, searched `data/TCGA-Lung/`, `reports/audits/`, and a repo-wide grep for
  `MahmoodLab|UNI2-h|checkpoint|pytorch_model.bin|safetensors`.
- **Splits**: `splits/canonical/TCGA-Lung/fold_{0-4}.csv`, **identical for both models** (verified
  byte-for-byte matching `split_csv` field across all 10 `config.yaml` files this session).
- **Training seed**: `42`, identical for every fold of both models (`config.yaml:51`, all 10
  files re-verified this session).
- **Checkpoint-selection criterion**: joint gate `val_joint = val_auc + val_f1`, checkpoint saved
  only when `epoch >= select_start_epoch` (default 15) and `val_joint` improves on the
  best-so-far (`Meta_Ours/run_ours.py:572-593`, re-read this session). Not last-epoch, not AUROC
  alone. SWA is present in the code path but disabled (`use_swa: false`) for these runs. The
  irregular `best_epoch` values across folds (HIER: 43,25,20,17,31; IER: 46,17,15,17,47) are
  consistent with this data-driven gate rather than a fixed rule.

## 4. Prediction file provenance chain (read-only, code inspected not executed)

1. `analyze_oof_predictions.py` reads each fold's raw slide-level
   `results/canonical/TCGA-Lung/{hier,ier}_seed42_fold*/predictions.csv`
   (`slide_id,label,prob,pred,fold,split,prob_0,prob_1`), joins with
   `splits/canonical/TCGA-Lung/fold_N.csv` to attach `patient_id`/`tss`/`seen_tss`, and writes
   `results/{hier,ier}_oof_site_join.csv` (slide level).
2. `analyze_oof_clustered.py` aggregates slide→patient (mean probability per patient) from that
   file and writes `results/{hier,ier}_patient_oof.csv` — **this is the file the paper's Sect. 7
   analysis actually consumes.**

**Current file hashes (re-computed this session, `sha256sum`):**

| File | SHA-256 |
|---|---|
| `results/hier_patient_oof.csv` | `2d9d3f38bac1312ba2686698a324e5852674a2942cdace034ea5242ac7412c02` |
| `results/ier_patient_oof.csv` | `3a120c37dd199537226be83849aba2bed3a9b57ddeaf2904d50886db0b2c733b` |
| `results/hier_oof_site_join.csv` | `07e51461c10d3ad2e20e649264eb6933f52be2197dfed12be1767f0414f1dccc` |
| `results/ier_oof_site_join.csv` | `eb415da4fbe3a0a262d69e14d7eac53059d542e2dcb6064e30b11c557042db9e` |

## 5. What this audit does NOT establish

No training or inference was run to produce this card; all facts above are read from existing,
already-committed artifacts. This audit does not re-verify that the checkpoints were actually
trained by the code currently in `Meta_Ours`/`GMMamba` (the `IMM.py` hash mismatch in Sect. 1
means it specifically cannot verify this for that one file), does not establish that
`data/TCGA-Lung/all_features` was itself produced by an unmodified UNI2-h checkpoint (no encoder
hash exists to check against), and does not audit `train_named_mil.py` or any other training
script not actually used to produce the checkpoints above (that is R13's scope, deferred — see
`issue_tracker.csv`).
