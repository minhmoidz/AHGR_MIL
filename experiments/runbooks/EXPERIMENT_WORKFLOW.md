# Experiment Workflow

Status: active runbook for future experiments.

## Principle

No experiment is complete until it has:

1. a pre-run registry YAML in `experiments/registry/`,
2. a unique output directory,
3. standard output files,
4. post-run validation,
5. Research OS ledger updates.

## Experiment ID

Use:

```text
EXP-YYYYMMDD-DATASET-FOLD-SEED-METHOD-VARIANT
```

Example:

```text
EXP-20260720-LUNG-F0-S42-GRACE-UNIFORM
```

## Pre-run checklist

Before launching training, create a registry YAML using `experiments/runbooks/experiment_template.yaml`.

Required checks:

- Hypothesis ID is written before running.
- Dataset, fold, split CSV, feature directory, and baseline reference are explicit.
- Output directory is new and unique.
- Command is recorded before launch.
- Gate pass/fail criteria are written before launch.
- Root and method git state are recorded.

## Required output files

Each run output directory should contain:

```text
metrics.json
predictions.csv
config.yaml
train.log
command.txt
environment.json
git_state.txt
manifest.tsv
checksums.sha256
status.json
```

## Post-run checklist

After the run:

1. Validate required files exist.
2. Recompute metrics from `predictions.csv` when possible.
3. Append/update `research_os/results.tsv`.
4. Update `research_os/experiment_matrix.md`.
5. Update `research_os/experiment_notes.md`.
6. Update `research_os/evidence_ledger.md`.
7. If FAIL/CRASH, update `research_os/failed_runs.md`.
8. If PASS and eligible, update `research_os/best_result.md`.
9. Update `research_os/project_state.md`.

## Overwrite policy

Official scripts must never delete old outputs automatically. If an output directory exists, the script must fail unless a deliberate resume/rerun mode is used.

Forbidden in active run scripts:

```bash
rm -rf "$OUT_DIR"
```

Use a new experiment ID or rerun suffix instead.
