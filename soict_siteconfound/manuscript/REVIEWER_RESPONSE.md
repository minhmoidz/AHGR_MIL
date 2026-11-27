# Adversarial review and revision response

## Final targeted-revision addendum

| Likely criticism | Exact manuscript change |
|---|---|
| “This is a trivial Manski bound.” | Introduction and Related Work define CABV as an operational support-certification layer and disclaim new partial-identification theory. |
| “The method only covers accuracy.” | Section 3 proves the envelope for bounded additive utilities in [0,1]; a frozen Brier-utility check is reported; AUROC is excluded. |
| “Uniform weighting is arbitrary.” | Section 6.2 reports registry, convex-mixture, site-marginal/label-balanced and institution-grouped target sensitivity and says none is deployment truth. |
| “CABV always abstains.” | Figure 1 gives the exact certification region; Sections 5.2 and 8 state the validity objective; Section 7.3 shows partial resolution after reveal. |
| “The deep models are only ablations.” | Sections 1, 7.1 and 8 say so directly; unmatched fold-0-only models were excluded. |
| “TSS is not an acquisition site.” | Section 6.2 calls TSS administrative, reports institution grouping and says grouping changes the estimand. |
| “PathoROB changes target between experiments.” | Sections 7.2–7.3 use the same slide-equal target and trace the same 0.053 finite-reference contrast. |
| “Certified sounds like population confidence.” | Section 3 separates support, finite-reference and assumption-dependent statistical certification; CV results are plug-in envelopes. |

## Review pass 1

### Summary

The paper presents CABV, a target-aware workflow for auditing site–label support and converting missing target mass into model-comparison envelopes. It combines simulations, registry audits, frozen TCGA predictors, a masked PathoROB-Camelyon finite reference, and a slide-reveal replay.

### Strengths

- The central counterexample is important and easy to understand.
- The paper does not conceal CABV’s high abstention rate.
- The masked complete-reference study makes target mismatch directly checkable.
- The acquisition replay connects diagnosis of missing evidence to a possible remedy.

### Major weaknesses

1. The generic interval is immediate from a bounded missing-cell contrast and should not be sold as new partial-identification theory.
2. The prior draft did not define whether PathoROB accuracy was patch-, slide-, or cell-weighted, making Sections 7.2 and 7.3 potentially incomparable.
3. “Certified” risked being read as a population confidence guarantee even when cell means were plugged in.
4. Empirical breadth was easy to overread: the TCGA methods are related ablations, DANTA-MIL reuses TCGA, and PathoROB has one principal pair.
5. A method that abstains in every masked case can look like an expensive coverage diagnostic or an always-abstain rule.
6. TSS codes were at risk of being interpreted as physical laboratories.

### Minor weaknesses

- The completion class and endpoint attainability needed tighter wording.
- The relationship between outer envelope and identified set needed to be explicit.
- Figure and table captions needed local definitions of target, unit, margin, and denominator.
- The limitations should state equal reveal cost, cross-validation dependence, and fixed-reference scope.

### Questions for authors

1. Are the 0.964 and 0.911 values computed under exactly the target used by slide reveal?
2. What does an unresolved result establish, if anything?
3. Why is CABV more informative than reporting cell coverage?
4. Under what assumptions does the Clopper–Pearson layer have coverage?
5. Does site coarsening repair support or change the question?

### Technical correctness

Mostly correct, but the estimand ambiguity and certification terminology were major presentation risks.

### Novelty

Moderate as an operational benchmark protocol; low as mathematical theory.

### Experimental quality

Useful fixed-reference analysis, but limited model-family and independent-cohort breadth.

### Clarity

Promising, with substantial ambiguity in the prior estimand and guarantee language.

### Reproducibility

Good frozen artifacts and replay inputs, with known training-provenance limits.

**Overall score: 5/10**  
**Confidence: 5/5**

## Changes made after pass 1

| Criticism | Exact manuscript change |
|---|---|
| Theory is elementary | Abstract, Introduction, Related Work, and Conclusion now describe CABV as an operational protocol grounded in established theory and explicitly disclaim a new bounding theory. |
| PathoROB estimand ambiguous | Section 7.2 now defines slide correctness and `Acc_Q^slide`; Section 7.3 states it uses exactly the same estimand and 0.053 contrast. |
| “Certified” ambiguous | Section 3 defines support-only plug-in envelopes and sampling-aware confidence sets separately; empirical sections use “support-certified” and “finite-reference.” |
| Empirical breadth overstated | Contributions and limitations label TCGA predictors as related shared-backbone ablations, DANTA-MIL as same-registry, and PathoROB as one fixed external pair. |
| CABV resembles always-abstain | Discussion states CABV is a validation layer, not a decision-rate optimizer; unresolved is distinguished from equivalence, and slide reveal shows limited resolution without overstating utility. |
| Coverage diagnostic comparison missing | Related Work now explains that coverage flags sparsity, whereas CABV links missing mass to a pairwise contrast and margin. |
| TSS terminology | Registry and limitations text call TSS an administrative proxy and state that coarsening changes the estimand. |
| Theorem precision | Proposition 1 and Theorem 1 state sharpness/attainability conditions and common completion; Proposition 2 states finite-reference unit and equal-cost assumptions. |
| Captions incomplete | Tables 5–6 and Figures 1–2 now define target/unit/margin/denominators locally. |

## Review pass 2

### Summary

The revised paper makes a clear operational contribution: it requires a target, audits site–label support, translates missing mass into pairwise support envelopes, and either reports a supported ordering or abstains. The PathoROB masked and reveal analyses now share an explicit slide-equal finite-reference estimand.

### Strengths

- The novelty claim is appropriately narrow and credible.
- The estimand is explicit enough to reproduce from patch predictions.
- Statistical language now separates support certification, finite-reference containment, and population confidence.
- Negative findings and limited empirical breadth are candidly reported.
- The paper answers why CABV is more decision-relevant than coverage alone.

### Major weaknesses

1. Evidence still centers on one external model pair and related TCGA ablations; broad practical superiority over simpler reporting is not established.
2. The slide-reveal analysis is retrospective, shares a 28-slide reference across masks, and assumes equal cost.
3. CABV can remain uninformative under realistic support gaps; users must decide whether the conservatism matches their benchmark purpose.

These limitations require new data or experiments and are now stated rather than papered over.

### Minor weaknesses

- “Confounding-Aware” in the acronym could still be mistaken for causal diagnosis, although the paper repeatedly disclaims that interpretation.
- The Bonferroni/Clopper–Pearson layer is conservative and applies only to the stated independent-unit setup.
- The main paper necessarily relies on the supplement for full training provenance and right-censoring details.

### Questions for authors

1. How should future work prioritize cells when costs and label availability differ?
2. Can predictor-specific structural bounds be developed for more model classes?
3. How stable are decisions under alternative clinically motivated targets?

### Technical correctness

The stated envelopes, attainability caveat, decision rule, finite-reference weighting, and width-order proposition are correct under their explicit assumptions.

### Novelty

Moderate and defensible as an operational synthesis and benchmark protocol.

### Experimental quality

Solid for a fixed-reference methods paper, with openly acknowledged limits on independent breadth.

### Clarity

Clear. The central target mismatch, evaluation unit, and meaning of abstention can be understood quickly.

### Reproducibility

Strong for audit and replay arithmetic; limited for historical model training, as disclosed.

**Overall score: 7/10**  
**Confidence: 5/5**

## Remaining reviewer-facing position

After pass 2, the first definition of CABV was tightened to state that the protocol does not identify causal confounding. The remaining weaknesses cannot be repaired without new independent models, cohorts, or acquisition studies. The manuscript avoids claiming that those validations have been performed.
