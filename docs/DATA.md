# docs/DATA.md — Feature data (git-ignored, IMMUTABLE)

> Tracked mirror of `data/README.md` (which is git-ignored by the `data/` rule). Keep both in sync.
> **Never delete, move, or regenerate content under `data/`.**

## Layout

| path | contents |
|---|---|
| `TCGA-Lung/all_features/` | **canonical UNI2-h features** — one `.h5` per slide, **1043 files** (matches the 1043-slide canonical split), feature_dim 1536. Source of truth for patient-level evaluations. |
| `TCGA-ESCA/` | ESCA h5 features (+ `vis/`) used by the ESCA runs. |
| `TCGA-LUAD/`, `TCGA-LUSC/` | sub-corpora (folder of features + `vis/`). |
| `TCGA-RCC_Sample/` | RCC sample-set (used by candidate-e legacy). |

## Feature details (canonical)

- encoder: UNI2-h; dim 1536; patch 256 @20x
- `data/TCGA-Lung/all_features/<slide>.h5` key layout depends on the loader in
  `Meta_Ours/`/`GMMamba/` pre-processing (see `docs/CODE_OWNERSHIP_MAP.md`); keep loader + features
  in sync.

## Rules

1. **do not** run any feature-extraction script that overwrites `all_features/*.h5`.
2. If a new feature store is needed (e.g. UNI3), create a NEW sibling folder (e.g.
   `all_features_uni3/`), never overwrite.
3. Data provenance is now RECORDED in `data/README.md` (2026-08-23): source =
   Hugging Face dataset `W8Yi/tcga-wsi-uni2h-features` (pre-extracted UNI2-h,
   1536-D); supply chain verified 1043/1043 links resolve (LUAD 531 + LUSC 512).
   Upstream extraction metadata (encoder revision) is not recoverable — cite the
   HF dataset card in the paper; do not claim in-house extraction.