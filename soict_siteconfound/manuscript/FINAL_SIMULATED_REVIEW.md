# Final simulated review

## Reviewer A — ML/statistics

### Summary

The paper operationalizes overlap and worst-case partial identification for pairwise pathology benchmark comparisons. It declares a target, audits empirical support, forms bounded-additive envelopes and abstains when the margin cannot be certified.

### Strengths

1. The paper states that the bound is classical and locates novelty in the benchmark protocol.
2. Outer-envelope, endpoint and shared-completion qualifications are technically careful.
3. Target sensitivity and the Brier-utility check address two predictable scope objections using frozen artifacts.

### Weaknesses

1. The generic envelope is elementary and often too wide to decide.
2. The confidence construction is not applicable to the shared-training CV audit; most conclusions are support-only plug-in statements.
3. AUROC and other non-additive metrics remain outside the theory.

### Questions for authors

- How should a deployment owner choose (Q) from external evidence?
- Can predictor-aware restrictions tighten comparisons without unverifiable extrapolation?
- How should correlated evaluation units enter a population-confidence layer?

**Overall score:** 7/10  
**Confidence:** 5/5

The remaining weaknesses require new methods or deployment evidence and are now explicitly scoped.

## Reviewer B — computational pathology

### Summary

The paper argues that patient-disjoint evaluation can still lack site-label cells required by a target. It demonstrates this in TCGA metadata and a controlled PathoROB masking experiment.

### Strengths

1. TSS is correctly described as an administrative proxy rather than a verified scanner or laboratory site.
2. The PathoROB estimand explicitly averages patch correctness within slides and slides equally within cells.
3. Raw-TSS and institution-grouping results show sensitivity to metadata resolution.

### Weaknesses

1. TCGA comparison breadth is limited: the two deep models are related ablations and the other predictors are simple baselines.
2. PathoROB supplies one encoder pair and is a fixed-reference stress test, not cohort replication.
3. UNI2-h checkpoint identity lacks an independently verifiable hash.

### Questions for authors

- Would the conclusions persist across matched five-fold independent MIL families?
- Can future work use scanner/laboratory identifiers and a deployment-motivated target?
- Can the exact feature checkpoint and training executable be archived?

**Overall score:** 6/10  
**Confidence:** 4/5

These are the strongest remaining reject risks. Fold-0-only architectures were correctly excluded; fixing them requires new matched experiments or missing provenance.

## Reviewer C — benchmarking/trustworthy AI

### Summary

CABV is a certification layer that can refuse unsupported leaderboard claims and connect unresolved target mass to evidence acquisition.

### Strengths

1. The geometry figure makes the certify/unresolved regions immediately understandable.
2. High abstention and regret comparisons are reported rather than hidden.
3. Slide reveal provides an actionable connection between an unresolved comparison and added evidence.

### Weaknesses

1. CABV can behave like always-abstain in sparse benchmarks; downstream decision utility is not established.
2. Reveal assumes equal slide cost, and width optimality does not imply earliest certification.
3. Target choice remains a governance decision external to the method.

### Questions for authors

- How should target and margin be selected before rankings are inspected?
- When should a benchmark change its target rather than acquire evidence?
- How would unequal acquisition costs change the policy?

**Overall score:** 7/10  
**Confidence:** 4/5

The revision resolves the fixable framing issue: CABV is a validity layer, not a generic selector. Utility under real acquisition costs remains future work.

## Final adversarial verdict

No fixable P0/P1 issue supported by current artifacts remains hidden. The principal reject risks are limited independent model-family evidence, absent deployment-grounded (Q), incomplete UNI2-h checkpoint provenance, lack of AUROC support and high abstention. The manuscript states all five directly. Adding fold-0-only models or selecting a deployment target without external evidence would weaken the submission.

