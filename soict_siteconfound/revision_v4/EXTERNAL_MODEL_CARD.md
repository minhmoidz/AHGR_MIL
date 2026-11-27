# External Model Card: PathoROB-Camelyon ResNet-50 Linear Probe (E6 / Revision v4 Round 3)

This document provides transparent, forensic documentation of the external evaluation model and data pipeline executed under E6 in Revision v4 Round 3.

---

## 1. Model Identity & Architecture

- **Role in Study:** External patch-classification benchmark model evaluated under systematic cell masking, within-cell subsampling, and budgeted acquisition.
- **Backbone:** Standard ResNet-50 architecture (`torchvision.models.resnet50`).
- **Weights:** Official PyTorch pre-trained weights (`ResNet50_Weights.DEFAULT` / `resnet50-11ad3fa6.pth`).
- **Feature Extraction:** 2048-dimensional global average pooled features, frozen without fine-tuning.
- **Classification Head:** Linear probe (scikit-learn `LogisticRegression(C=1.0, max_iter=500, random_state=42)`).
- **Task:** Binary histopathology patch classification (tumor vs. normal tissue).

---

## 2. Dataset & Provenance

- **Source Dataset:** `bifold-pathomics/PathoROB-camelyon` via Hugging Face.
- **File:** `data/train-00000-of-00001.parquet` (466,600,116 bytes).
- **File SHA256:** `ba6a65b97c0c4d98d4da4f303d0060c7e877ee103508b1b0d8b1950e4d79d098`.
- **Total Patches:** 22,402 patches (11,205 normal, 11,197 tumor).
- **Total Slides:** 97 unique whole-slide images.
- **Medical Centers (5):**
  - RUMC: 10,200 patches (26 slides)
  - UMCU: 10,200 patches (26 slides)
  - CWZ: 662 patches (15 slides)
  - LPON: 670 patches (15 slides)
  - RST: 670 patches (15 slides)
- **Detailed Provenance Manifest:** `soict_siteconfound/results/revision_v4_round3/slide_provenance_manifest.csv`.
  - **CAMELYON17 subset:** 29 slides grouped into 23 verified biological patients based on multi-node identifiers (`patient_XXX_node_Y`). Identity status: `VERIFIED_PATIENT_IDENTITY`. Primary reference: Litjens et al., GigaScience 2018 (`litjens2018camelyon`).
  - **CAMELYON16 subset:** 68 slides (`test_XXX`, `tumor_XXX`, `normal_XXX`) where primary release published no patient-level groupings. Identity status: `UNVERIFIED_SLIDE_UNIT_PATIENT_IDENTITY_NOT_ASSESSED`. Primary reference: Ehteshami Bejnordi et al., JAMA 2017 (`bejnordi2017camelyon`).

---

## 3. Disjoint Splitting & Leakage Protocol

- **Split Unit:** Strict disjoint partitioning on **derived grouping keys** ($91$ keys across $97$ slides).
  - Train: 42 slides, 41 derived grouping keys, 11,224 patches.
  - Validation: 27 slides, 25 derived grouping keys, 5,719 patches.
  - Reference / Evaluation: 28 slides, 25 derived grouping keys, 5,459 patches.
- **Support Guarantee:** All 10 cells ($5 \text{ centers} \times 2 \text{ classes}$) have non-empty slide and patch support in the Reference set.
- **Partition Leakage:** Exactly 0 overlap across train, validation, and reference sets under derived grouping keys.
- **Biological Patient Leakage Assessment:**
  - On the CAMELYON17 subset (23 patients), biological patient leakage is strictly 0.
  - On the CAMELYON16 subset (68 slides), biological patient leakage is `NOT_ASSESSED` because public patient IDs do not exist in the primary source release.
  - The study does NOT claim complete zero biological patient leakage across the entire dataset.

---

## 4. Performance & Frozen Evaluation

- **Validation Accuracy:** 0.961007 (96.10%).
- **Full Reference Accuracy under Target $Q_{\text{uniform}}$:**
  - Slide-equal primary target: 0.9110600332 (91.11%).
  - Patch-weighted sensitivity target: 0.9110600332 (91.11%).
- **Reference Predictions:** Stored read-only at `soict_siteconfound/results/revision_v4_round3/external_predictions.parquet`.
- **Auditor Access:** Evaluators and budgeted audit policies operate strictly on metadata and observed masks, without reading hidden prediction outcomes.
- **Frozen Protocol:** `soict_siteconfound/results/revision_v4_round3/round3_protocol_frozen.json` and `round3_acquisition_protocol_frozen.json`.
