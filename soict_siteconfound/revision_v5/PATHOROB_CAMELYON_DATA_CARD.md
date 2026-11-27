# PathoROB-Camelyon data card — revision v5

Source artifact: `cache/pathorob_camelyon/train-00000-of-00001.parquet`, SHA-256 `ba6a65b97c0c4d98d4da4f303d0060c7e877ee103508b1b0d8b1950e4d79d098`. It contains 22,402 patches from 97 slides, with `biological_class` converted to binary tumor label and `medical_center` used as the declared center. The analysis cell universe is the observed five centers crossed with labels 0 and 1.

The v5 experiment retains the v4 derived-key split manifest exactly: train 11,224 patches, validation 5,719, reference 5,459. There are 91 derived grouping keys across 97 slides. CAMELYON17 multi-node identifiers support patient grouping; CAMELYON16 biological patient identity is `NOT_ASSESSED`. No inference treats the 91 keys, masks, or seeds as independent biological patients.

Every Phikon feature row carries explicit `(slide_id, patch_id)`, center, and label. `validate_phikon_chunks.py` checks these fields and the feature shape against the immutable parquet source. The final external run checks all 22,402 rows are contiguous, split-mapped, and unique before fitting the train-only head. The reference target has all 10 cells supported; it is a fixed evaluation collection and does not define a deployment population.
