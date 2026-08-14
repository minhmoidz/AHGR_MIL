# Candidate A Manuscript Staging & Section Outline

Status: STAGE 18 — PAPER DRAFT STAGING  
Date: 2026-07-22  
Target Venue: MIDL / IEEE TMI / MICCAI  
Locked Evidence Source: `reports/analyses/candidate_a/`  

---

## Title Candidate

> **Protocol-Aware Selective Reliability Benchmarking for Whole Slide Image Multiple Instance Learning**

---

## 1. Abstract Structure (Staging)

- **Background**: Weakly-supervised Whole Slide Image (WSI) classification using Multiple Instance Learning (MIL) has made rapid strides, yet model reliability, calibration, and abstention capabilities remain under-evaluated under rigorous protocol separation.
- **Problem**: Existing benchmark evaluations frequently mix protocol families (Direct split, P1, P5, P6), leading to confounds where data split variations mask model-level reliability advantages or failure modes.
- **Method / Framework**: We propose a protocol-separated selective reliability framework that:
  1. Enforces strict protocol provenance separation across 7 WSI MIL architecture families;
  2. Evaluates calibration using fold-isolated validation-only temperature scaling;
  3. Benchmarks selective prediction risk at predeclared coverage thresholds (70%, 80%, 90%, 95%) and AURC.
- **Key Findings**:
  - On Direct TCGA-ESCA (5-fold CV), **Ours-GMMamba** achieves state-of-the-art performance across discrimination (**94.23% Accuracy**, **0.9749 AUROC**, **0.9807 AUPRC**) and calibration (**0.0259 ECE10**, **0.1946 NLL**), outperforming GMMamba, MambaMIL, TransMIL, DSMIL, ACMIL, and IBMIL.
  - Validation-only temperature scaling reduces miscalibration across baseline models (e.g. GMMamba NLL drops from 0.9969 to 0.3833 on ESCA, 0.5927 to 0.2382 on Lung) while preserving discrimination metrics invariant.
  - Transparent stress-testing on TCGA-Lung reveals dataset-dependent trade-offs, underscoring the necessity of multi-dataset protocol audits.

---

## 2. Experimental Results Summary Table (Direct TCGA-ESCA)

| Method | Accuracy (%) ↑ | AUROC ↑ | AUPRC ↑ | ECE10 ↓ | NLL ↓ | Brier ↓ |
|---|---|---|---|---|---|---|
| **Ours-GMMamba** | **94.23** | **0.9749** | **0.9807** | **0.0259** | **0.1946** | **0.0509** |
| **MambaMIL** | 92.31 | 0.9394 | 0.9474 | 0.0585 | 0.5304 | 0.0714 |
| **TransMIL** | 91.67 | 0.9530 | 0.9376 | 0.0655 | 0.4000 | 0.0687 |
| **DSMIL** | 89.10 | 0.9594 | 0.9650 | 0.0785 | 0.2979 | 0.0856 |
| **ACMIL** | 89.10 | 0.9552 | 0.9622 | 0.0307 | 0.2777 | 0.0829 |
| **GMMamba** | 86.54 | 0.9342 | 0.9292 | 0.1197 | 0.9969 | 0.1166 |
| **IBMIL** | 86.54 | 0.9375 | 0.9569 | 0.1859 | 0.4808 | 0.1449 |

---

## 3. Key LaTeX Tables

- Table 1 (Discrimination & Calibration): `reports/analyses/paper_tables/table1_direct_esca.tex`
- Table 2 (Temperature Scaling): `reports/analyses/paper_tables/table2_temperature_scaling.tex`

---

## 4. Reproducibility & Provenance Signatures

- Manifest Hash: `9f4f0fc1ba8e4caee5dc78f545bf03760bbde5d122c4d96c6e37a7a21498d522`
- OOF Metrics Hash: `dccc98cc5be8ac9ff25180deecb0d198c000ca380c2535c77ab8369e51d2efae`
- Risk-Coverage Hash: `50e4e65a40d7cd58f4ed015482549f6ffb30392b6142f8cda31280fa2959152a`
- Verification Sidecars: 48 validation prediction sidecars (100% replay matched).
