# SOICT 2026 — Site/Label Confounding Audit

This is a new paper direction. It is independent of the accepted ATC paper and
the discontinued CGGR method branch.

## Working title

**When Patient-Disjoint Is Not Site-Independent: Certifying Empirical Support
in Foundation-Feature Pathology Benchmarks**

## Core observation

In the repository's TCGA subtype benchmarks, Tissue Source Site (TSS) and class
label are perfectly confounded:

- Lung (LUAD/LUSC): 68/68 TSS values contain one class only.
- Kidney (KICH/KIRC/KIRP): 55/55 TSS values contain one class only.

A patient-disjoint split prevents patient leakage but does not prevent a model
from exploiting a site shortcut when the same TSS appears in train and test.
Conversely, conventional leave-one-TSS-out evaluation is not a valid class
discrimination test here because each held-out site contains one class.

## Proposed contribution

1. A metadata-only adversary showing how much benchmark performance is
   achievable without pixels or foundation features.
2. A formal empirical-support audit distinguishing patient leakage, site
   overlap, and site–label target positivity.
3. A protocol validator that rejects impossible site-preserved evaluation
   designs instead of reporting undefined or misleading AUROC.
4. Empirical analysis of how strongly UNI2-h bag representations retain TSS
   information, and whether MIL confidence tracks site familiarity.
5. Actionable reporting rules for TCGA subtype benchmarks: metadata-only
   baseline, support matrix, unseen-site coverage, and external-cohort evidence.

The main methodological artifact is now the estimand-aware CABV certificate in
`identifiability_certificate.py`. Site probing is supporting evidence because
recent work already establishes that foundation models encode center identity.

This is an empirical/protocol paper. It must not claim that site signatures are
new; Howard et al. (Nature Communications 2021) and later work already establish
their existence. The new claim is benchmark-level target-support failure and a
reproducible validator for modern foundation-feature MIL evaluation.

## Nearest prior art

- Howard et al., *The impact of site-specific digital histology signatures on
  deep learning model accuracy and bias*, Nature Communications 2021:
  https://www.nature.com/articles/s41467-021-24698-1
- Dehkharghanian et al., *Biased data, biased AI: deep networks predict the
  acquisition site of TCGA images*, Diagnostic Pathology 18:67, 2023
  (DOI 10.1186/s13000-023-01355-3):
  https://pmc.ncbi.nlm.nih.gov/articles/PMC10189924/
  (Earlier notes in this repo attributed PMC10189924 to "Schmitt et al."; the
  verified first author is Dehkharghanian. Corrected 2026-09-04.)
- Kömen et al., *Do Histopathological Foundation Models Eliminate Batch
  Effects? A Comparative Study*, arXiv:2411.05489, 2024:
  https://arxiv.org/abs/2411.05489
  (The OpenReview id `Ty0ZlJOZQ0` previously listed here as a 2026 "shortcut
  learning" paper could not be verified — OpenReview served a bot challenge —
  so it is not cited. See `manuscript/citation_audit.md`.)

## Scope boundary

- ATC manuscript and its 647-slide results: read-only, out of scope.
- CGGR/entropy routing: out of scope.
- Primary inputs: frozen split CSVs, TCGA barcode metadata, existing UNI2-h
  features and existing prediction files.
- No claim of clinical validity without an external cohort.

## Go/no-go gate

Proceed to paper if all hold:

1. TSS-only performance is materially above class-prior and random baselines on
   at least two subtype tasks.
2. Foundation bag embeddings predict TSS substantially above chance within
   individual cancer cohorts.
3. Existing MIL confidence/error differs between seen and unseen TSS or tracks
   site support.
4. The validator catches at least one commonly used but statistically invalid
   LOSO design.

If gates 2–3 fail, submit only as a concise benchmark/protocol paper or pivot to
the already-computed token-economy study.

## Current evidence (2026-09-02)

- The TSS-only lookup reaches mean five-fold accuracy 0.862 on Lung and 0.925
  on Kidney without reading an image or a feature vector.
- Across the frozen Lung folds, 62.8--83.9% of test slides come from a TSS also
  present in training despite zero patient overlap.
- Under patient-equal, class/fold-standardized inference, existing Lung OOF
  accuracy is lower on unseen TSS by 0.133 for HIER (95% CI 0.078--0.189;
  site-permutation p=0.00050) and 0.134 for IER (CI 0.081--0.190; p=0.00070).
- Adaptive ECE rises from 0.061 to 0.186 for HIER and from 0.067 to 0.191 for
  IER on unseen TSS. This is evidence of a site-familiarity generalization and
  calibration gap, not proof that either classifier causally uses TSS.
- Patient-grouped linear probes recover TSS directly from mean-pooled UNI2-h
  features with balanced accuracy 0.915 on LUAD (15 sites; chance 0.067) and
  0.901 on LUSC (16 sites; chance 0.063). Across 100 patient-level
  permutations, both empirical upper-tail p-values are at most 0.0099.
- The feature result is robust to site-support thresholds: balanced accuracy is
  0.857/0.871 for LUAD/LUSC at >=5 patients per site and 0.983/0.947 at >=20.

Generated artifacts live under `results/`. Reproduce them with:

```bash
python soict_siteconfound/audit_metadata.py
python soict_siteconfound/validate_protocol.py
python soict_siteconfound/analyze_oof_predictions.py
```

For the complete cached pipeline (100 permutations, figures and tests), run:

```bash
soict_siteconfound/run_pipeline.sh
```

**Revision v3 (post-review) entrypoint.** `run_pipeline.sh` above is the
pre-revision pipeline and still runs several R02/R05/R06-defective legacy
scripts unmodified (kept only for before/after diffing against
`revision_v3/`, never for a current-results claim). For a reproduction of the
corrected results, use the staged runner instead:

```bash
soict_siteconfound/run_pipeline_v3.sh --mode smoke --stage all   # <1 min, synthetic/test-only, no canonical data touched
soict_siteconfound/run_pipeline_v3.sh --mode full  --stage all   # real recompute against frozen canonical splits/predictions; `inference` stage takes several minutes
```

Stages: `metadata | bounds | inference | tables | cli_e2e | all`. See
`revision_v3/IMPLEMENTATION_REPORT.md` for exactly which numbers in
`manuscript/paper.tex` come from which stage, and `revision_v3/STATUS.md` for
current issue-closure status.

See `paper_blueprint.md` for the paper structure, exact claims, mandatory
sensitivity analyses and claims that the evidence does not support.
See `literature_positioning.md` for the 2026 novelty boundary.

## CABV validation outside the local tasks

`audit_pathorob_metadata.py` validates CABV against PathoROB metadata without
redistributing its images or features. At commit
`6583cf0b0d902c8cc032308262fa3a3befdc0687`, all 94 balanced TCGA 2x2 quartets,
balanced Camelyon and balanced Tolkach ESCA receive full-support certificates.
The unbalanced aggregate TCGA 4x4 design receives only partial support
(positivity coverage 0.75), as intended. Source-file SHA-256 hashes are stored
with the aggregate results.

```bash
soict_siteconfound/fetch_pathorob_metadata.sh
```

For an arbitrary registry CSV, use `cabv_cli.py` and explicitly map its label,
site, patient and sample columns.
