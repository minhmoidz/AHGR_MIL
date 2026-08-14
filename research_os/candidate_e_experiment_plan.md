# Candidate E v2 Experiment Plan

status: APPROVED_FOR_IMPLEMENTATION_AND_SMOKE_PROXY_ONLY  
date: 2026-07-26  
hypothesis: HYP-CAL-E-001  
contract: TRC-CAL-E-001

## Objective

Falsify cheaply before committing full compute. No test data are accessible during smoke or proxy stages.

## Stage sequence

1. Governance approval.
2. Candidate E v2 implementation.
3. Unit/integration/evaluator readiness.
4. Validation-only smoke.
5. ESCA fold-0 factorial proxy.
6. ESCA fold-1 fixed-variant replication.
7. Stop unless both proxy gates pass.
8. Seek separate approval for fresh ESCA 5-fold.
9. Seek additional approval for full factorial/Lung only after ESCA main PASS.

## Proxy variants

| Variant | Label smoothing | Entropy | Margin | Initial stage |
|---|---:|---:|---:|---|
| CE | 0.00 | 0.00 | 0.00 | Required |
| LS | 0.05 | 0.00 | 0.00 | Required |
| ENT | 0.00 | 0.10 | 0.00 | Required |
| MARGIN | 0.00 | 0.00 | 1.00 | Required |
| FULL | 0.05 | 0.10 | 1.00 | Required |
| LS+ENT | 0.05 | 0.10 | 0.00 | Conditional proxy completion |
| LS+MARGIN | 0.05 | 0.00 | 1.00 | Conditional proxy completion |
| ENT+MARGIN | 0.00 | 0.10 | 1.00 | Conditional proxy completion |

Margin threshold is fixed at 0.95 under the pending TRC.

## Outputs by stage

### Smoke/proxy

- config.yaml
- train.log
- history.tsv
- val_predictions.csv
- proxy_metrics.json
- best.ckpt
- last.ckpt
- command.txt
- environment.json
- git_state.txt
- manifest.tsv
- checksums.sha256
- status.json

No test loader, `test_predictions.csv`, or test metric is permitted.

### Full confirmatory

The above plus a separate test-once authorization/inference stage and immutable `test_predictions.csv`.

## Checkpoint selection

Use the exact rule in `candidate_e_target_result_contract.md`. Produce matched CE first on each proxy fold. No rule change after Candidate arms start.

## Failure handling

- Code/runtime failure: `PROXY_FAIL` or `PROXY_NAN`; preserve failed output and debug before a new run ID.
- Hypothesis kill: `PROXY_KILL`; do not extend epochs or alter config under the same hypothesis.
- Gray zone: `INCONCLUSIVE/HOLD`; no full run.
- Replication failure: stop Candidate E expansion; no rescue fold.

## Evidence boundary

Proxy values do not enter `evidence_ledger.md` as positive paper evidence. Only fresh confirmatory outputs that pass strict evaluation and the TRC may enter the final evidence chain.
