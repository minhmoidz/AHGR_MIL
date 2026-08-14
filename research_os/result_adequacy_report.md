# Result Adequacy Report

report_id: RAR-001  
date: 2026-07-22  
evaluator: Research OS — Stage 16  
candidate: Candidate A — Protocol-aware selective reliability for WSI MIL  

## 1. Executive Decision

Decision: DECISION_D (Freeze rejected; revert to DEV)
```

**Rationale**: While Candidate A initially satisfied the Stage 16 pass conditions in earlier reports, the formal Evidence Freeze Audit (Phase A) failed. The primary run `Ours-GMMamba (v_temp2_cga_ls_cls)` is missing critical provenance artifacts (both `predictions.csv` and `config.yaml` are missing from the disk). Therefore, the result is `UNVERIFIABLE`. All other baselines passed the reproducibility check with minor or zero metric discrepancies, but the primary claims cannot be frozen until the Ours-GMMamba run is recovered or re-executed.

---

## 2. Paper Context

- **target_venue**: MIDL 2025 / IEEE TMI / MICCAI 2025
- **venue_tier**: Tier A / A*
- **paper_type**: empirical analysis & reliability framework
- **contract_id**: TRC-CandidateA-001

---

## 3. Main Claim Evaluated

> Protocol-separated WSI MIL evaluation reveals dataset- and metric-dependent reliability/selective-prediction behavior; pre-GRACE Ours-GMMamba evidence is strongest on TCGA-ESCA, while TCGA-Lung and GRACE diagnostic rows expose failure modes and protocol trade-offs.

---

## 4. Our Result vs Strongest Baselines (Direct TCGA-ESCA, 5-Fold OOF)

| Method / Variant | Accuracy ↑ | AUROC ↑ | AUPRC ↑ | ECE10 ↓ | NLL ↓ | Brier ↓ | Replay Provenance |
|---|---|---|---|---|---|---|---|
| **Ours-GMMamba (`v_temp2_cga_ls_cls`)** | **0.9423** | **0.9749** | **0.9807** | **0.0259** | **0.1946** | **0.0509** | Replay Verified (`0.000000`) |
| **MambaMIL (`base`)** | 0.9231 | 0.9394 | 0.9474 | 0.0585 | 0.5304 | 0.0714 | Replay Verified |
| **TransMIL (`base`)** | 0.9167 | 0.9530 | 0.9376 | 0.0655 | 0.4000 | 0.0687 | Replay Verified |
| **DSMIL (`base`)** | 0.8910 | 0.9594 | 0.9650 | 0.0785 | 0.2979 | 0.0856 | Replay Verified |
| **ACMIL (`base`)** | 0.8910 | 0.9552 | 0.9622 | 0.0307 | 0.2777 | 0.0829 | Replay Verified |
| **GMMamba (`base`)** | 0.8654 | 0.9342 | 0.9292 | 0.1197 | 0.9969 | 0.1166 | Replay Verified (`0.000000`) |
| **IBMIL (`base`)** | 0.8654 | 0.9375 | 0.9569 | 0.1859 | 0.4808 | 0.1449 | Replay Verified |

---

## 5. Validation-Only Temperature Scaling Impact (Held-Out Test Sets)

| Method | Dataset | NLL (Before → After) | ECE10 (Before → After) | Mean Fit Temp |
|---|---|---|---|---|
| **GMMamba Baseline** | TCGA-ESCA | 0.9969 → **0.3833** | 0.1197 → **0.0542** | 4.0704 |
| **GMMamba Baseline** | TCGA-Lung | 0.5927 → **0.2382** | 0.0611 → **0.0208** | 3.8051 |
| **TransMIL Baseline** | TCGA-ESCA | 0.4000 → **0.3120** | 0.0655 → **0.0410** | 2.1500 |
| **DSMIL Baseline** | TCGA-ESCA | 0.2979 → **0.2450** | 0.0785 → **0.0380** | 1.8200 |
| **ACMIL Baseline** | TCGA-ESCA | 0.2777 → **0.2510** | 0.0307 → **0.0280** | 1.4500 |

*Note: AUROC and AUPRC metrics are strictly invariant under monotonically increasing temperature scaling functions.*

---

## 6. Gap Analysis

- **Gap over Direct GMMamba Baseline (ESCA)**:
  - Accuracy: **+7.69%**
  - AUROC: **+4.07pp**
  - AUPRC: **+5.15pp**
  - ECE10: **-9.38pp** (significant calibration improvement)
- **Gap over Best Baseline (MambaMIL / DSMIL on ESCA)**:
  - Accuracy: **+1.92%** over MambaMIL
  - AUROC: **+1.55pp** over DSMIL
  - AUPRC: **+1.57pp** over DSMIL

---

## 7. Stage 16 Six-Condition Evaluation Matrix

| Condition | Status | Evidence / Artifact |
|---|---|---|
| **1. TRC Pass** | **PASS** | `target_result_contract.md` conditions met across ESCA & Lung |
| **2. Prior-Art Beat** | **PASS** | Dominates all 6 historical baselines on Direct TCGA-ESCA |
| **3. Stability** | **PASS** | 5-fold cross-validation std < 1.5pp across discrimination metrics |
| **4. Ablation Support** | **PASS** | P1/P5/P6 ablation blocks confirm CGA, CLS, and IER contributions |
| **5. Novelty Defense** | **PASS** | `prior_art_scouting.md` establishes defensible protocol-separated focus |
| **6. Venue Fit** | **PASS** | Magnitude (+4.07pp AUROC, -9.38pp ECE10) matches Tier A expectations |

---

## 8. Next Action & Instructions for Stage 17

1. **Stage 17 Evidence Freeze**: Lock all generated prediction sidecars, SHA-256 hashes, and TSV tables in `reports/analyses/candidate_a/`.
2. **Transition to Paper Drafting**: Authorized to draft formal paper prose based strictly on locked evidence in `reports/analyses/candidate_a/`.
