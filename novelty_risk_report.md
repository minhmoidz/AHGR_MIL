# Novelty Risk Report — Candidate E

generated: 2026-07-26  
source: `prior_art_competition_table.md`; `research_os/candidate_e_prior_art_risk.md`

## Claim assessed

A calibration-only WSI MIL objective combining label smoothing, normalized entropy anti-saturation and a max-softmax confidence-margin penalty.

## Overall threat

**HIGH**, with **CRITICAL** threat to standalone novelty claims for entropy confidence penalties and label smoothing.

## Closest prior work

### Pereyra et al. 2017

- Directly studies confidence penalties that penalize low-entropy output distributions and relates them to label smoothing.
- Consequence: Candidate E cannot claim novelty for entropy anti-saturation or the entropy/label-smoothing connection.

### Liu et al. 2022

- Uses margin-based label smoothing for network calibration through inequality constraints on logit distances.
- Difference: Candidate E proposes a threshold on maximum softmax probability rather than a logit-distance margin.
- Differentiation strength: **weak to moderate**. Both are margin-style confidence controls, and the fixed probability threshold needs independent justification.

### MMCE, AvUC, focal loss and soft calibration objectives

- These establish multiple train-time calibration objectives that are more direct, correctness-aware or theoretically motivated than unconditional entropy/confidence suppression.
- Consequence: Candidate E must be compared against simpler and more principled controls before method value can be claimed.

## WSI-specific status

No verified direct paper using the exact Candidate E three-factor objective in WSI MIL was found in the completed search. This is not enough to establish novelty because recent coverage is incomplete and no local paper-qa corpus exists.

## Defensible current position

Candidate E may be tested as a factorial empirical hypothesis:

- whether known regularization factors produce a useful WSI MIL calibration–discrimination operating point;
- whether the effect replicates across validation folds;
- whether it survives comparison with validation-only temperature scaling and simpler components.

It must not yet be described as a novel loss.

## Recommendation

recommendation: `NARROW_CLAIM_AND_RUN_BOUNDED_PROXY`  
novelty_claim_status: `NOT_DEFENSIBLE`  
proxy_hypothesis_status: `POTENTIALLY_TESTABLE`  
full_experiment_status: `BLOCKED`

Required before full experiments:

1. finish dialectical validation;
2. approve Candidate E-specific TRC;
3. complete code-readiness and smoke gates;
4. complete a targeted recent WSI/pathology calibration literature pass;
5. include CE, LS, entropy, margin, TS and at least one calibration-aware training control in the experiment contract.
