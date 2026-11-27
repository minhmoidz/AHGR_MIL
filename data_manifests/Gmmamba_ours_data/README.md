# data/ — FEATURE STORE PROVENANCE

> Git-ignored physical mirror of `docs/DATA.md`. This file records WHERE every
> feature came from and HOW it reaches the training pipeline.
> Verified: 2026-08-23 (full supply-chain check, see §Verification).

## 1. Origin of canonical features

| attribute | value |
|---|---|
| Source dataset | Hugging Face **`W8Yi/tcga-wsi-uni2h-features`** |
| Content | Pre-extracted UNI2-h patch embeddings, 1536-D, per-slide `.h5` (`features`, `coords`, `coords_patching`, `annots`) + QC overlays (`vis/`) |
| Patching | 256 px @ 20× (per dataset card; coords confirm grid steps) |
| Extraction date / encoder revision | **NOT RECORDED upstream** — inherited from the HF repo. Treat as a known limitation; do not claim in-house extraction. |
| Download layout | `{cohort}/features/{slide_id}.h5` (LUAD, LUSC, …) |

## 2. Physical layout on this machine

```
/mnt/data/minhtt/Gmmamba_ours_data/TCGA-{LUAD,LUSC}/features/*.h5   ← physical store
data/TCGA-{LUAD,LUSC}/features/                                     ← symlink farms
data/TCGA-Lung/all_features/<slide>.h5                              ← canonical view (symlinks)
```

## 3. Verification (2026-08-23)

- `data/TCGA-Lung/all_features/`: **1043 files, 1043 resolve, 0 broken links**.
- Composition: LUAD 531 + LUSC 512 = 1043 — matches canonical split classes exactly (531/512).
- Feature dim pinned at 1536 by contract (`utils/canonical_grouping.CANONICAL_FEATURE_DIM`);
  verified against first h5 at every run start (`run_ours.run_fold`).
- h5 schema observed: `features [1,N,1536] float32`, `coords [1,N,2] int64`
  (singleton batch dim stripped by the loader — see B11 fix,
  `experiments/runbooks/P1_MULTISEED_RUNBOOK.md`).

## 4. Rules (unchanged from docs/DATA.md)

1. NEVER overwrite or regenerate anything under `data/`.
2. New feature store (e.g., UNI3) → new sibling folder `all_features_uni3/` + new versioned split note.
3. The loader is coupled to this layout (`Meta_Ours/datasets/toloda_datasets.py`); any layout change requires a protocol version bump.

## 5. Known gaps (tracked)

- [ ] Upstream extraction metadata (encoder commit, patch overlap, stain normalization) — not recoverable locally; cite the HF dataset DOI/card in the paper instead of claiming control.
- [ ] ESCA corpus (`data/TCGA-ESCA/`, ~12 GB) provenance not yet audited to this standard.
- [ ] Disk headroom: `/mnt/data` at 91% used (83 GB free) — plan before adding corpora.

## 6. Related contracts

- Split integrity: `splits/canonical/TCGA-Lung/README.md` + `CHECKSUMS.md5`
- Loader contract: `Meta_Ours/utils/canonical_grouping.py` (R2A)
- Run-level provenance: `scripts/run_with_provenance.sh` → `provenance.yaml`
