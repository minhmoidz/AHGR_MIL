# Candidate A Rebuild Hypothesis

**Hypothesis ID:** HYP-RELIABILITY-001-REBUILD
**Status:** ACTIVE / EXPLORATORY / NO PAPER CLAIM AUTHORIZED

## Primary Claim
We hypothesize that WSI MIL reliability and selective-prediction behavior is dataset- and protocol-dependent. 

## Investigation Focus
- **TCGA-ESCA (Direct Protocol)**: We expect Ours-GMMamba (Candidate A) to demonstrate SOTA discrimination and calibration based on the preserved historical architecture features (CGA, CLS, AHGR).
- **TCGA-Lung**: We expect failure modes or lack of generalization, supporting the claim that reliability is protocol-dependent.

## Validation Method
- Execute a strict, independent rebuild of the Candidate A architecture.
- Ensure training is strictly test-blind.
- Record validation-only temperature scaling and metric behaviors before exposing to test inference.
