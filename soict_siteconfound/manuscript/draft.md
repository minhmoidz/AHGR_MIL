# When Patient-Disjoint Is Not Site-Independent: Certifying Empirical Support in Foundation-Feature Pathology Benchmarks

## Abstract

Patient-disjoint evaluation is widely used to prevent leakage in computational
pathology, but it does not establish that a benchmark can estimate performance
standardized across acquisition domains. We introduce the Confound-Aware
Benchmark Validator (CABV), an estimand-aware pre-training audit of the empirical
site--label support graph. CABV distinguishes patient overlap, train--test site
familiarity, unsupported within-site contrasts, and target-positivity
violations; it explicitly does not infer causal identifiability from support
alone. In known-truth simulations spanning 4,500 configurations, the bias of a
patient-disjoint observed accuracy relative to a site--label standardized target
increases from 0.000 at zero site--label correlation to 0.478 under perfect
nesting, while nominal 95% interval coverage falls from 0.958 to zero. Auditing
TCGA lung and kidney subtype registries reveals no cross-label TSS support:
positivity coverage is 0.500 and 0.333, respectively, and the label is
deterministic given TSS. A metadata-only TSS lookup reaches 0.862 lung and 0.925
kidney accuracy. Mean-pooled UNI2-h features predict TSS with patient-grouped
balanced accuracy of 0.915 in LUAD and 0.901 in LUSC. In existing lung MIL
predictions, patient-equal class/fold-standardized accuracy is 0.133 lower on
unseen TSS for HIER and 0.134 lower for IER, with patient-bootstrap intervals
[0.078, 0.189] and [0.081, 0.190]. CABV correctly certifies balanced PathoROB
designs, identifies partial support in its aggregate TCGA 4x4 design, and
exposes missing source-domain disclosure across 95 Patho-Bench tasks. CABV
provides a reproducible check on what benchmark metrics can represent before
model comparisons are interpreted as evidence of domain-general performance.

## 1. Introduction

### Motivation

- Patient-disjointness prevents identity leakage but preserves source-domain
  shortcuts whenever train and test contain different patients from the same
  site.
- More fundamentally, if some site--label cells are absent, the desired
  standardized performance may not be empirically supported by the registry.
- High pooled accuracy cannot repair missing counterfactual cells.

### Contributions

1. Formalize observed pooled, local within-site and target-standardized model
   risks and give a support proposition with a constructive non-identifiability
   counterexample.
2. Introduce CABV 2.0, a machine-readable empirical-support certificate that
   does not conflate positivity with causal identification.
3. Demonstrate protocol bias under a known-truth simulation grid and evaluate
   robustness to missing, noisy, merged and fragmented site metadata.
4. Audit real TCGA subtype registries, independent released folds, curated
   PathoROB designs and Patho-Bench metadata readiness.
5. Quantify the real-model consequence using patient-equal, class/fold-
   standardized bootstrap and site-level permutation inference.

## 2. Related work

### Site signatures and foundation-model robustness

- Howard et al. 2021: site-specific histology signatures.
- PathoROB 2026: 20 foundation models, robustness index, controlled
  correlations, APD and robustification.
- FLEX: adaptation and external-domain evaluation.

### Leakage and benchmark auditing

- Patient-level leakage differs from institutional overlap.
- CABV focuses on estimand support and structural zeros rather than presenting
  site decodability as a new discovery.

### Difference from prior work

Insert the capability matrix from `literature_positioning.md`. Use “not a
primary focus” unless absence of a capability has been verified directly.

## 3. Problem formulation

Let each observation carry a label $Y$, a source-domain identifier $S$, and a
patient identifier $P$. Multiple slides may belong to one patient. We treat the
patient as the independent sampling unit throughout. TSS is observable registry
metadata and is used as a source-domain proxy; it is not assumed to uniquely
name a laboratory, scanner, or hospital.

### 3.1 Model-evaluation estimands

For a fixed predictor $f$, define the site--label cell risk
$r_f(s,y)=E[\ell(f(X),y)\mid S=s,Y=y]$. A pooled benchmark reports a mixture of
these risks under its empirical distribution, whereas a declared target $Q$
asks for $R_Q(f)=\sum_{s,y}Q(s,y)r_f(s,y)$. The latter covers, for example, a
class-balanced comparison within every site. A local class contrast at site
$s$ requires observations for both labels at that site. These quantities are
evaluation properties of a fixed predictor, not causal effects of changing a
site.

### 3.2 Empirical support proposition

**Proposition 1 (target positivity).** The cell-risk functional $R_Q(f)$ is
nonparametrically identified from the observed distribution only if every cell
given positive mass by $Q$ also has positive observed mass. Sufficiency follows
because every term in the finite sum is then an observed conditional
expectation. For necessity, choose an unsupported cell with positive target
mass. Two data-generating distributions can agree on all observed cells while
assigning different loss distributions to that cell; they induce the same
observations but different $R_Q(f)$. Thus the requested functional cannot be
recovered without an additional modeling or transport assumption.

### 3.3 What CABV does not identify

The converse must be interpreted carefully. Complete empirical support removes
this particular positivity obstruction, but does not establish exchangeability,
consistency, measurement validity, transportability, or a causal effect of
site. CABV therefore emits `CAUSAL-IDENTIFIABILITY-NOT-ASSESSED` even when all
requested cells are present.

## 4. CABV

### 4.1 Inputs

CABV consumes sample, patient, label and source-domain identifiers, optionally
with a train/validation/test assignment. The user declares target site--label
support; the default diagnostic target is the cross-product of observed sites
and task labels. This default is intentionally demanding and may be replaced by
a scientifically justified target before analysis.

### 4.2 Certificate states

The certificate independently reports patient overlap, train--test site
familiarity, availability of local within-site contrasts, and target-support
coverage. Its primary state is either `TARGET-POSITIVITY-VIOLATION` or
`EMPIRICAL-SUPPORT-COMPLETE`; causal identifiability is always explicitly left
unassessed. Separating these states prevents a patient-disjoint split from being
mistaken for a site-independent evaluation.

### 4.3 Structural and effective support

Binary presence can be fragile when a cell contains one patient. CABV therefore
reports structural coverage and effective coverage at minimum cell counts of
1, 2, 5, and 10 distinct patients. Counts are patient-based so that repeated
slides do not artificially improve support.

### 4.4 Outputs and complexity

The artifact emits a versioned JSON certificate, support matrix, failure codes,
and remediation suggestions. Registry validation and counting are linear in
the number of records, followed by an operation on the site-by-label table. The
certificate is deterministic for fixed metadata and target declaration.

## 5. Known-truth simulation

### 5.1 Data-generating process

Describe (X=B_Y+A_S+\epsilon), five correlation levels, three biological
strengths, three site strengths and 100 seeds. Training and observed testing use
the correlated distribution; the oracle target is label-balanced within every
site and contains 16,000 Monte Carlo observations per configuration.

### 5.2 Results

Use `fig_simulation_protocol_bias.pdf`. Main finding: the target is supported
through correlation 0.75, but ordinary pooled patient-disjoint evaluation is an
increasingly biased estimator; at correlation 1.0, support also fails.

### 5.3 Metadata corruption

Use `fig_metadata_stress.pdf`. Distinguish missingness, false overlap from noisy
site identifiers and loss of effective support under fragmentation.

## 6. Registry audits

### 6.1 Local TCGA subtype tasks

Report Lung and Kidney support graphs, metadata-only baselines and fold-level
site familiarity.

### 6.2 Positive and partial-support controls

PathoROB: balanced Camelyon, 94 TCGA 2x2 quartets, aggregate TCGA 4x4 and
balanced Tolkach ESCA. Record source commit and checksums.

### 6.3 Independent protocol replication

DANTA-MIL NSCLC folds: 946 matched patients, no patient overlap, 97.4--99.5%
seen-TSS test coverage, zero training sites with both labels. Explicitly state
that this is another split of the same TCGA population.

### 6.4 Metadata readiness

Patho-Bench: 95 tasks/33 datasets, zero released task TSVs with a documented
source-domain field. Do not infer that these tasks are confounded.

## 7. Foundation-feature and MIL case study

### 7.1 UNI2-h site probe

Patient-grouped five-fold logistic probe, minimum 10 patients/site and 100
patient-level permutations. Report thresholds 5/10/20 as sensitivity analysis.

### 7.2 Existing model predictions

Patient-equal aggregation, fold/class standardization, 10,000 patient bootstrap
draws and 10,000 site-level permutations. Report accuracy, confidence, Brier,
NLL and adaptive ECE.

### 7.3 Exploratory mitigation

WISP belongs in an appendix or negative-results paragraph: unseen accuracy
improves 0.026 but the paired interval includes zero and it does not
significantly beat random projection.

## 8. Discussion and limitations

- TSS is a source-domain proxy, not necessarily the scanning hospital.
- Only UNI2-h features are available locally; do not generalize the probe to all
  foundation models.
- PathoROB is external certificate validation, not external MIL validation.
- No CPTAC/NLST features are locally available; clinical generalization is not
  claimed.
- CABV diagnoses empirical support and metadata readiness, not all sources of
  dataset shift or causal bias.

## 9. Conclusion

CABV makes the target of benchmark evaluation explicit and checks whether the
released registry can support it. Patient-disjointness remains necessary, but
is not sufficient for a site-standardized claim.

## Artifact checklist

- CABV CLI and JSON schema.
- Synthetic and DGP simulations.
- Source commits and SHA-256 hashes.
- Patient-level prediction artifacts.
- Figure PDFs and CSV source data.
- One-command local reproduction pipeline.
