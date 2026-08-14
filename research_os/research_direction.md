# Research Direction

Date: 2026-07-20  
Status: active recovery direction after cleanup  
Type: research planning artifact, not paper prose

## Decision

Stop GRACE method expansion for now.

The current evidence does not support a Q1 method paper centered on learned reliability routing, clean GRACE-Reg/no-routing, or uniform identity-control. These runs remain valuable as negative diagnostic evidence, but not as positive method evidence.

## Active direction

The active direction is:

```text
Protocol-aware reliability and selective-prediction analysis for WSI MIL
```

Working scope:

- Use pre-GRACE Ours-GMMamba/HIER evidence as the main evidence source.
- Treat TCGA-ESCA as the strongest positive block.
- Treat TCGA-ESCA-152 as supportive but near-ceiling evidence.
- Treat TCGA-Lung as mixed/stress-test evidence.
- Treat GRACE results as negative diagnostic/failure-mode evidence.
- Do not mix Direct/P1/P5/P6/GRACE result families without protocol labels.

## Current claim boundary

Allowed as research interpretation:

- Existing evidence suggests reliability/selective-prediction behavior is protocol- and dataset-dependent.
- Ours-GMMamba has a strong direct TCGA-ESCA reliability/selective profile in current artifacts.
- Lung blocks broad superiority and broad selective-prediction claims.
- GRACE diagnostics show threshold/calibration-looking gains can coexist with ranking/AUPRC/NLL failures.

Forbidden before further gates:

- Do not claim GRACE improves WSI MIL.
- Do not claim HIER-MIL consistently outperforms GMMamba across datasets.
- Do not claim Ours is SOTA across datasets.
- Do not claim Ours improves selective prediction on Lung.
- Do not claim universal calibration improvement before validation-only temperature scaling.
- Do not claim novelty before prior-art/SOTA check.

## Next evidence tasks

1. Validation-only temperature scaling.
2. Predeclared risk-coverage analysis at 70%, 80%, 90%, 95%, plus AURC.
3. Protocol-family matrix separating Direct, P1, P5, P6, and GRACE evidence.
4. Prior-art check focused on WSI MIL calibration, selective prediction, abstention, risk-coverage, entropy routing, and group reliability.
5. Result adequacy review after the new target result contract is filled.

## Decision rule

If validation-only temperature scaling and risk-coverage analysis preserve the TCGA-ESCA advantage while Lung remains honestly framed as mixed/stress-test evidence, continue the reliability/selective-prediction analysis direction.

If the ESCA advantage collapses after proper calibration or curve-level selective-risk analysis, stop the Q1 direction and either lower the venue target or restart with a new hypothesis.

## Conditional Candidate E branch — 2026-07-26

Candidate E calibration-only training is not the active confirmed direction. It is a separate conditional branch with status:

```text
BLOCKED_GOVERNANCE / PROXY_REQUIRED / NO_CONFIRMATORY_EVIDENCE
```

The legacy Candidate E campaign is preserved at `archive/candidate_e_legacy_20260726/` and may be used only for diagnostic analysis. It cannot support method, novelty, calibration-superiority, or clinical-reliability claims.

Candidate E may advance only after:

1. Candidate A evidence-state reconciliation is recorded;
2. a new Candidate E hypothesis is dialectically approved;
3. prior-art collision risk is assessed;
4. a Candidate E-specific TRC and proxy protocol are approved;
5. code readiness and smoke gates pass;
6. validation-only matched proxies replicate before any full test run.

If the proxy shows that calibration gains require discrimination loss beyond the registered margin, fail to replicate, or are dominated by validation-only temperature scaling, stop Candidate E method expansion and retain the result as a calibration–discrimination trade-off diagnostic.
