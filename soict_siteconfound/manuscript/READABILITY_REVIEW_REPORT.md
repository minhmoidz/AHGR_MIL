# Readability and Paper Review Report

Paper: *Support-Aware Model Comparison in Multi-Site Pathology Benchmarks*  
Review date: 2026-09-23  
Method: Academic Research OS `paper-draft` guidance followed by the ten ordered `paper-review` passes.

## Revision scope

- Rewrote the abstract as a problem--limitation--mechanism--decision--evidence chain.
- Explained the practical consequence of missing site--diagnosis combinations before introducing $Q$, $\omega$, and pairwise envelopes.
- Expanded CABV, TCGA, and TSS at first use in the abstract; the body retains first-use expansions for other abbreviations.
- Replaced all active first-person plural wording in the abstract, main text, and theory with explicit subjects such as “the audit,” “the simulation,” and “the acquisition replay.”
- Reworked the Introduction contribution paragraph to avoid a mechanical three-item list.
- Preserved every equation, citation key, experimental definition, reported number, theorem meaning, and limitation.

## Ordered review passes

| Pass | Scope | Critical | Major | Minor / information | Result |
|---|---|---:|---:|---:|---|
| 1 | Logic and narrative | 0 | 0 | 0 | The problem, declared target, support gap, decision rule, and acquisition analysis form one continuous argument. |
| 2 | Technical | 0 | 0 | 0 | The outer envelope, sharpness condition, constrained envelope, slack, and acquisition proposition retain their verified meanings. |
| 3 | Claim--evidence | 0 | 0 | 0 | No numerical or scientific claim was added or changed. Existing provenance remains applicable. |
| 4 | Citations | 0 | 0 | 0 | Citation keys were preserved; compilation reports no undefined citation or reference. |
| 5 | Writing and style | 0 | 0 | 0 | Dense transitions and first-person process narration were replaced with direct, explicit prose. |
| 6 | De-AI prose | 0 | 0 | 0 | The abstract and contribution paragraph no longer use repetitive template structure. |
| 7 | Figures and tables | 0 | 0 | 0 | Both figures and Tables 1--5 remain readable and appear after their setup. |
| 8 | LaTeX and layout | 0 | 0 | 2 | Only non-fatal underfull-box warnings remain; no overfull box or visible collision was found. |
| 9 | Paper--result alignment | 0 | 0 | 0 | Frozen values and result definitions were preserved; all manuscript QA tests pass. |
| 10 | Final skeptical read | 0 | 0 | 1 | The lack of a new independent cohort remains an explicit limitation rather than an unsupported claim. |

## Abbreviation check

- Coverage-Aware Benchmark Validation (CABV): expanded in the abstract and body.
- The Cancer Genome Atlas (TCGA): expanded before abbreviated use.
- Tissue Source Site (TSS): expanded before abbreviated use.
- Genomic Data Commons (GDC), out-of-fold (OOF), multiple-instance learning (MIL), and area under the width--budget curve (AUWBC): expanded at first substantive use.
- LUAD, LUSC, KICH, KIRC, and KIRP are introduced together with the corresponding disease names.

## Build and layout verification

- Main content ends on page 12: **YES**
- References begin on page 13: **YES**
- Figure 1 splits no sentence or paragraph: **YES**
- Table 5 follows the masking setup: **YES**
- Proposition 3 and its proof are contiguous: **YES**
- Pages 1--12 visually inspected: **YES**
- Automated manuscript tests: **8 passed**
- Global font or margins changed: **NO**

## Status

No critical or major findings remain. The readability pass is ready for submission while preserving the scientific freeze.
