# Phikon external-model card — revision v5

## Identity and provenance

This is one representation-sensitivity experiment, not a leaderboard or a claim that a pathology foundation model must outperform ImageNet ResNet-50. Backbone: `owkin/phikon`, pinned revision `057cc0295895c2df3dd7681a89680da6015cbefe`; weights: `model.safetensors`, SHA-256 `d01642bfeb683c6b039622eca273e0a8e4208065a4595b63edba178c1c4cfa68`; licence: Owkin non-commercial. The initial Hibou-B candidate was not used because anonymous access returned `GatedRepoError`; no credential or licence acceptance occurred.

## Data and partition

The frozen source is PathoROB-Camelyon, SHA-256 `ba6a65b97c0c4d98d4da4f303d0060c7e877ee103508b1b0d8b1950e4d79d098`, with explicit sample ID `(slide_id, patch_id)`. The unchanged v4 split manifest is the only split source. It has 22,402 patches across 97 slides and 91 derived grouping keys. Those keys do not prove independent biological patients: CAMELYON16 identity is `NOT_ASSESSED`.

## Processing and head

The local pinned checkpoint is loaded with its official `AutoImageProcessor`, no augmentation and no finetuning. Extraction is CPU-only, batch size 8, producing 768-dimensional CLS features. Each feature NPZ stores IDs, centers, labels, and features; it is reloaded and validated against parquet. The head is `LogisticRegression(C=1.0, max_iter=500, random_state=42)`, fit on train patches only. Validation is descriptive only. The fixed 0.5 classifier threshold applies only to the declared label decision, never to target weighting.

## Evaluation contract

Reference predictions are frozen after the train-only fit. Report pooled and target-standardized accuracy; target-standardized metrics include uniform center × label with slide-equal primary weighting and patch-weighted sensitivity, plus the declared reference-slide-center-marginal sensitivity target. Cell performance, train-frozen site-only values under actual Q, and mask diagnostics are emitted. Under masks, available-case and restricted-target estimates are labelled as changed estimands/errors versus frozen reference; finite-reference widths are a property of Q and revealed support, not independent encoder evidence.

## Status and limitations

The complete 88-chunk extraction covers all 22,402 rows in order and is revalidated against parquet. The train-only head freezes 5,459 reference predictions at uniform-Q standardized accuracy 0.96443 (pooled 0.96538); validation standardized accuracy is 0.82464 (pooled 0.90698). These values are descriptive for one fixed split and are not a SOTA, superiority, or clinical-generalization claim. The downstream runner rejects partial, out-of-order, duplicate-ID, or split-incomplete feature inputs.
