# Final hostile review

## Adversarial objection matrix

### 1. “The main \(\pm\omega\) bound is mathematically trivial.”

**Strongest version.** The central inequality follows immediately from a
bounded contrast, so it cannot support a theory contribution.

**Current answer.** The Introduction explicitly says CABV is “neither a new
partial-identification theory nor a causal adjustment procedure.” The
contribution is the pre-ranking protocol joining declared \(Q\), empirical
support, pairwise certification/abstention, target sensitivity, constrained
envelopes, and finite-reference acquisition. Section 3 also states exact
endpoint and joint-sharpness conditions rather than labeling every outer bound
sharp.

**Decision: ANSWERED.** The paper's novelty claim is operational, not the
algebraic inequality itself.

### 2. “Partial identification already exists.”

**Strongest version.** CABV may simply rename established missing-data bounds.

**Current answer.** Section 2 cites partial-identification work; Section 1
disclaims new theory. Sections 3--4 specify what is operationalized for
site-label benchmark ranking: a declared discrete target, support audit,
pairwise envelope, non-dominated set, certification slack, and abstention.

**Decision: ANSWERED.** The positioning is appropriately modest.

### 3. “Overlap diagnostics already solve this.”

**Strongest version.** Reporting coverage or positivity violations is enough;
the remainder is redundant.

**Current answer.** Section 2 states that low coverage flags a dataset property,
whereas the pairwise envelope determines whether the missing support can change
the requested decision. Figure 1 makes this distinction geometrically: equal
\(\omega\) can be certified or unresolved depending on the observed
contribution.

**Decision: ANSWERED.** CABV's output is decision-specific rather than only a
dataset diagnostic.

### 4. “Partial transportability already solves this.”

**Strongest version.** Existing structural methods bound performance in unseen
domains, making CABV unnecessary.

**Current answer.** Section 2 directly discusses partial transportability and
states its structural/causal requirements. CABV instead propagates unsupported
mass without a causal transport model and permits tighter bounds only when
external restrictions are stated and defended (Proposition 2).

**Decision: ANSWERED.** The methods answer different questions under different
assumption sets; no superiority is claimed.

### 5. “ODD already evaluates performance under limited overlap.”

**Strongest version.** An overlap-aware disagreement method already provides
target performance estimates or bounds under shift.

**Current answer.** Section 2 cites ODD and distinguishes its domain-classifier
and target-sample machinery from CABV's declared discrete site-label target and
support certificate. The manuscript does not claim ODD is inferior.

**Decision: ANSWERED.** The boundary is clear enough for review.

### 6. “CABV is too conservative because it abstains frequently.”

**Strongest version.** A method that abstains on all 427 masks and 84.3% of
important simulation comparisons is not practically useful.

**Current answer.** Section 5.2 quantifies rather than hides the cost: 84.3%
macro-average abstention and no advantage over a hindsight-selected threshold
family. Section 7.2 explains that Unresolved is insufficient support, not model
equivalence. Section 7.3 shows that additional evidence can resolve some cases,
while 81.2% of five-cell comparisons remain unresolved at budget ten.

**Decision: PARTIALLY ANSWERED.** The trade-off is honestly characterized, but
support-only conservativeness is unavoidable without assumptions or new data.

### 7. “\(Q\) is arbitrary.”

**Strongest version.** A result can be manipulated by choosing a convenient
target after inspecting model outcomes.

**Current answer.** Section 4 requires target declaration before ranking and
distinguishes deployment-informed, registry-preserving, and balanced diagnostic
targets. It states: CABV audits the declared target but does not choose it.
Section 6.2 reports a target-sensitivity family and says it tests fragility
rather than selecting a preferred target.

**Decision: ANSWERED.** Scientific target choice remains an external design
responsibility, which the manuscript acknowledges.

### 8. “The TCGA models are not independent architectures.”

**Strongest version.** The primary comparison is between closely related
ablations sharing data, backbone, and training code, so apparent replication is
weak.

**Current answer.** Section 7.1 explicitly calls MIL-A and MIL-B related
ablations, not independent model families, and calls the TCGA experiment a
support-audit case study. Mean-Logistic, a site-only rule, and ABMIL broaden the
audit, while independent cohort replication is listed as future validation.

**Decision: ANSWERED.** The limitation remains but is not obscured.

### 9. “The PathoROB masking experiment is artificial.”

**Strongest version.** Deliberately hiding cells does not demonstrate natural
incomplete-support behavior in an external cohort.

**Current answer.** Section 7.2 calls it a masked fixed-reference stress test
and explicitly says it is not an independent replication or utility comparison.
Its role is controlled verification against a known finite-reference ordering.
The artifact screen found no eligible pre-existing natural external two-model
case.

**Decision: PARTIALLY ANSWERED.** The design establishes controlled behavior,
not natural external validity.

### 10. “The acquisition experiment is retrospective.”

**Strongest version.** Replaying reveals on a completed reference cannot show
prospective clinical acquisition value or realistic costs.

**Current answer.** The abstract calls the analysis retrospective. Section 7.3
uses a fixed finite reference, frozen policies, and equal slide cost, and states
that masks/seeds are not independent replications and clinical costs may be
unequal. Proposition 3 limits optimality to width under its assumptions and
disclaims earliest certification.

**Decision: PARTIALLY ANSWERED.** The mathematics and replay are valid, but a
prospective cost-aware study is absent.

### 11. “The theory excludes AUROC.”

**Strongest version.** AUROC is central in pathology benchmarking, so bounded
additive utility theory has limited metric coverage.

**Current answer.** Sections 3.2, 7.1, and 8 explicitly exclude non-additive
AUROC. Accuracy and bounded Brier utility are covered, and the Brier check is
reported without claiming metric invariance.

**Decision: UNANSWERED AS AN EXTENSION; ANSWERED AS A SCOPE LIMIT.** No current
artifact can legitimately extend the theorem to AUROC.

### 12. “The practical value is unclear.”

**Strongest version.** The protocol may produce warnings without changing how
benchmarks are designed or evaluated.

**Current answer.** Section 4 supplies the audit inputs and outputs; TCGA shows
registry and fold-mixture consequences; Figure 1 supplies a direct decision
criterion; Section 7.3 connects unresolved comparisons to which finite-reference
slides reduce width under equal cost. The conclusion gives a concrete reporting
rule: report a winner only when the declared target margin is support-certified.

**Decision: ANSWERED.** Deployment impact is untested, but the benchmark-use
case is concrete.

## Reviewer summary

### SUMMARY

CABV is a carefully scoped benchmark-validation protocol for deciding whether
a declared site-label target supports a pairwise model ordering. Its elementary
outer bound is embedded in a stronger operational package: target declaration,
support auditing, explicit abstention, sharpness qualifications, optional valid
cell-wise restrictions, and finite-reference evidence acquisition.

### STRENGTHS

- Excellent estimand and target discipline.
- Common-completion and sharpness qualifications prevent theoretical
  overclaiming.
- Empirical provenance is unusually strong for a methods paper.
- The paper quantifies the decision cost of conservative bounds.
- Controlled finite-reference masking gives a verifiable ordering rather than
  an unknowable population claim.
- Limitations are direct and technically accurate.

### MAJOR WEAKNESSES

- No genuinely independent natural incomplete-support cohort with two frozen
  model predictions.
- The method can abstain very often; usefulness depends on assumptions or
  attainable additional evidence.
- PathoROB masking and slide reveal are controlled retrospective analyses, not
  prospective acquisition validation.
- The current theory excludes AUROC.

### MINOR WEAKNESSES

- The central generic inequality is simple and novelty depends on accepting the
  protocol contribution.
- TCGA's strongest neural comparison uses related ablations.
- Administrative TSS/institution groupings are imperfect site proxies.
- Page pressure makes several empirical descriptions necessarily compact.

## Scores

- **NOVELTY: 3/5**
- **TECHNICAL QUALITY: 4/5**
- **EXPERIMENTAL VALIDATION: 3/5**
- **CLARITY: 4/5**
- **REPRODUCIBILITY: 4/5**
- **OVERALL: 7/10**
- **CONFIDENCE: 4/5**

## Vote

**WEAK ACCEPT**

I would vote weak accept because the paper identifies a real benchmark-design
failure mode and turns familiar overlap/partial-identification ideas into a
precise, auditable ranking protocol. The mathematical core is elementary, but
the manuscript does not oversell it; the common-completion formulation,
sharpness condition, cell-wise restrictions, and acquisition proposition are
correctly scoped. The TCGA and PathoROB studies are internally well audited and
the paper is unusually candid about abstention cost, related architectures,
artificial masking, and retrospective reveal analysis. The main reason this is
not a stronger accept is external validity: there is no natural independent
incomplete-support cohort with two frozen models, and AUROC remains outside the
theory. Those gaps limit breadth but do not invalidate the core methodological
contribution or the evidence actually claimed.

## Stop-condition decision

The remaining substantive weaknesses are exactly those that cannot be repaired
from current frozen evidence: no suitable natural external cohort, unavoidable
support-only conservativeness, retrospective rather than prospective
acquisition evidence, and AUROC outside the additive theory. No further
substantive manuscript edit is justified.
