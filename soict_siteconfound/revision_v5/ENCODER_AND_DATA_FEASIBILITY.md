# Encoder and data feasibility — revision v5

Assessed on 2026-09-08 before external accuracy. PathoROB-Camelyon is frozen at `cache/pathorob_camelyon/train-00000-of-00001.parquet`, SHA-256 `ba6a65b97c0c4d98d4da4f303d0060c7e877ee103508b1b0d8b1950e4d79d098`: 22,402 patches, 97 slides, and five centers crossed with two biological labels. The unchanged v4 split contains 11,224 train, 5,719 validation, and 5,459 reference patches. Its 91 grouping keys are derived from slide IDs, not 91 verified independent biological patients; CAMELYON16 identity remains `NOT_ASSESSED`.

`histai/hibou-b` was initially assessed, but an anonymous official-weight download returned `GatedRepoError` (HTTP 401). No token was read and no terms were accepted. The one replacement, selected before performance inspection, is `owkin/phikon` revision `057cc0295895c2df3dd7681a89680da6015cbefe`: its metadata query was non-gated, official feature extraction is documented, and its non-commercial licence is visible. Downloaded `model.safetensors` has SHA-256 `d01642bfeb683c6b039622eca273e0a8e4208065a4595b63edba178c1c4cfa68`, matching its official LFS manifest. Selection used provenance, access, licence visibility, size, and CPU feasibility only.

The frozen configuration is `phikon_config.json`: pinned official preprocessing, CPU batch size 8, no finetuning, and `LogisticRegression(C=1, max_iter=500, random_state=42)` fit on train only. Validation cannot select encoder, threshold, C, preprocessing, or reference split. The site-only comparator is frozen from train and evaluated under actual Q, never assigned 0.5 by convention.

A 32-patch smoke completed in 11.85 s wall time with 2.044 s model inference (15.66 patches/s), 768 features, CPU only, and validated `(slide_id, patch_id)` order, labels, and centers. A 128-patch run reached 17.91 patches/s. Each full chunk is hashed and revalidated against parquet; the downstream run fails closed unless chunks exactly cover all 22,402 source rows in order.

## W3 decision

PathoROB-Tolkach ESCA is **DEFERRED**. It has not passed licence, biological-class source, grouping-identity, split-support, and measured-runtime gates in this revision. No Tolkach result is claimed or treated as equivalent external validation.
