# Natural External Case QA

**NO SUITABLE NATURAL EXTERNAL CASE AVAILABLE.**

## Eligibility rule

A case was eligible only if existing project artifacts jointly supplied:

1. real acquisition-site or center metadata;
2. naturally incomplete site--label support;
3. frozen predictions from at least two models on the same evaluation units;
4. enough metadata to define a meaningful target \(Q\).

No new data, model training, downloads, or outcome-dependent dataset search
were performed.

## Existing-artifact screen

| Existing case | Site metadata | Natural incomplete support | At least two frozen prediction artifacts | Target \(Q\) definable | Verdict |
|---|---|---|---|---|---|
| PathoROB--Camelyon | Yes: five centers in the frozen evaluation reference | **No**: its natural center--label support is complete; incomplete states in the project are deliberately masked | Yes: paired ResNet-50 and Phikon artifacts | Yes | Ineligible because incompleteness is induced, not natural |
| PathoROB TCGA \(4\times4\) | Yes: eight declared sites | Yes: coverage 0.75, missing mass 0.25 under the uniform site--label target | **No**: the project contains a metadata certificate, not two frozen prediction sets for this case | Yes | Ineligible |
| PathoROB TCGA \(2\times2\) quartets | Yes | **No**: all 94 released subsets have complete support | No paired frozen prediction audit | Yes | Ineligible |
| PathoROB Tolkach ESCA | Yes: three centers | **No**: support is complete | No paired frozen prediction audit | Yes | Ineligible |
| DANTA-MIL NSCLC split | Raw TSS metadata are recoverable | Yes: 68 of 136 site--label cells observed | **No**: `danta_nsclc_cabv.json` audits released splits/support only | Yes | Ineligible; also reuses the TCGA-NSCLC cohort rather than an independent biological cohort |
| Local TCGA-Kidney registry | Raw TSS and normalized source metadata exist | Yes | **No**: support/metadata artifacts exist, but no two-model frozen pairwise prediction artifact for this task | Yes | Ineligible and not an independent data source |
| Patho-Bench cached tasks | Split metadata exist | Unknown | Task/split files exist, but this cannot repair the absent domain field | **No CABV target**: all 95 tasks lack disclosed source-domain metadata | No task is CABV-ready |

## Evidence inspected

- `results/pathorob_cabv_validation.json`
- `results/revision_v4_round4/external_predictions.parquet`
- `results/revision_v5/w2_phikon/final_verified/external_predictions.parquet`
- `results/danta_nsclc_cabv.json`
- `results/pathobench_readiness/summary.json`
- `results/pathobench_readiness/task_readiness.csv`
- `results/kidney_tss_support.csv`
- `results/revision_v3/domain_resolution_audit.csv`
- `manuscript/tables/tab_certificate.tex`

## Decision

No minimal CABV outcome audit was computed, no result artifact was generated,
and the manuscript was not modified for Optional Step 5. Reporting any of the
cases above as a qualifying natural external two-model comparison would either
substitute induced masking for natural support, reuse TCGA, or fabricate a
missing prediction/domain-metadata link.
