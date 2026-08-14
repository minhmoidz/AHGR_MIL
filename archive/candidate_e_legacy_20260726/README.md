# Candidate E Legacy Archive — 2026-07-26

## Status

`PRESERVED / NONCONFIRMATORY / DO_NOT_USE_FOR_PAPER_CLAIMS`

This archive freezes the Candidate E artifacts that existed before the Candidate E v2 recovery program. Files are preserved byte-for-byte and indexed in `MANIFEST.tsv` and `CHECKSUMS.sha256`.

## Why the legacy campaign is invalid for confirmatory use

1. Candidate E was marked `DEFERRED / NOT AUTHORIZED` in the canonical Research OS before these runs.
2. No Candidate E hypothesis, approved TRC, experiment registry, proxy pass, result ledger entry, or evidence chain existed for the campaign.
3. The exact source code that generated each fold is not recoverable. Current source snapshots postdate the runs and represent a partial migration.
4. No Candidate E checkpoints, resolved configs, per-fold training logs, commands, environment manifests, or code hashes remain in the result directories.
5. Test metrics were observed repeatedly during training, creating test-set exposure and human-in-the-loop tuning risk.
6. `L_dis` received no `group_logits`, so it had no gradient contribution. Existing claims about group disagreement are unsupported.
7. Ablation labels were reversed downstream, and the full run used 50 epochs while ablations used 30 epochs.
8. The final evaluator mixed legacy `prob` and newer `probs` schemas, selected `prob` globally, and silently removed fold 4 for ESCA and Lung.
9. RCC Sample is not a valid full 5-fold OOF evaluation: pooled test covers only 30 of 60 slides and some folds lack a class.

## Preserved raw bundle

The four result trees contain exactly:

- 25 `metrics.json`
- 25 `predictions.csv`
- 26 `gmmamba_split.csv`
- 5 pipeline logs
- 81 files total

`tmux_resume.log` is preserved separately as artifact 82.

Raw predictions, metrics, split copies, and logs must not be deleted or rewritten. ESCA and Lung OOF predictions remain useful for diagnostic analyses, paired comparisons, risk–coverage, and raw calibration audits, but not for confirmatory Candidate E claims.

## Diagnostic all-five-fold recomputation

These values repair only the evaluator membership bug. They do not repair provenance or test exposure.

| Dataset | N | Accuracy | AUROC | AUPRC | ECE10 | NLL | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| TCGA-ESCA | 156 | 0.865385 | 0.941919 | 0.963162 | 0.035419 | 0.323128 | 0.095017 |
| TCGA-Lung | 647 | 0.913447 | 0.957735 | 0.967785 | 0.035033 | 0.252586 | 0.071387 |

Use label: `LEGACY_DIAGNOSTIC_RECOMPUTE_ONLY`.

## Recovery

Pre-change root and `Meta_Ours` commit, branch, status, tracked diff, untracked inventory, and Candidate E file hashes are stored under `prechange_state/`.

Do not restore legacy launch scripts into the active root. A future Candidate E v2 campaign must use fresh run IDs, a train/validation-only trainer, immutable checkpoints, canonical `logit_k`/`prob_k` predictions, a fail-closed evaluator, and test-once inference.
