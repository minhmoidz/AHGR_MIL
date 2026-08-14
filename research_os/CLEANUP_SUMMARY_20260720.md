# Cleanup Summary — 2026-07-20

Status: safe restructuring applied after user approval.

## Freeze archive

Current pre-cleanup state was archived before moving files:

```text
archive/cleanup_20260720_142918/
```

Key files created:

- `MANIFEST.tsv`
- `CHECKSUMS.sha256`
- `git_status_root.txt`
- `git_status_Meta_Ours.txt`
- `git_status_dsmil-wsi.txt`
- `ignored_artifact_inventory.tsv`
- `result_evidence_inventory.tsv`
- `cleanup_candidates.tsv`

## New structure created

```text
research_os/
reports/audits/
reports/audits/tables/
reports/analyses/
reports/manuscript/
scripts/run/
scripts/run/deprecated/
scripts/collect/
scripts/audit/
scripts/maintenance/
experiments/registry/
experiments/manifests/
experiments/runbooks/
archive/deprecated/
```

## Canonical Research OS files

Moved into `research_os/` with root symlinks preserved:

- `project_state.md`
- `results.tsv`
- `evidence_ledger.md`
- `experiment_matrix.md`
- `experiment_notes.md`
- `failed_runs.md`
- `best_result.md`
- `experiment-plan.md`

Root compatibility symlinks now point to these canonical files.

## Reports and analyses

Audit/report artifacts moved to:

```text
reports/audits/
reports/audits/tables/
```

Reliability/selective-prediction analysis artifacts moved to:

```text
reports/analyses/
```

Manuscript/draft artifacts moved to:

```text
reports/manuscript/
```

## Scripts

Run scripts moved to:

```text
scripts/run/
```

Collection scripts moved to:

```text
scripts/collect/
```

Audit helpers moved to:

```text
scripts/audit/
```

Maintenance helpers moved to:

```text
scripts/maintenance/
```

`run_m4_tournament.sh` was moved to:

```text
scripts/run/deprecated/run_m4_tournament.sh
```

because it contains destructive output cleanup behavior and must not be used as an active official run entrypoint without refactoring.

## Experiment workflow added

New runbook/template files:

- `experiments/runbooks/EXPERIMENT_WORKFLOW.md`
- `experiments/runbooks/experiment_template.yaml`
- `experiments/runbooks/results_schema.tsv`

Future experiments should create a registry YAML before running and update Research OS ledgers after completion.

## Approved clutter removed

Removed only user-approved generated clutter:

- all previously inventoried `__pycache__` directories,
- `Meta_Ours/.pytest_cache`,
- accidental literal `~/` directory under the repo.

Not removed:

- `data/`
- `data_cache/`
- `results/`
- `logs/`
- checkpoints
- `Meta_Ours/`
- `dsmil-wsi/`
- `splits/`
- `snapshots/`

## Remaining known issues

- Root git status shows many moves as deletes plus untracked files until staged/renamed by git.
- `Meta_Ours` remains dirty/untracked internally and should be preserved before any method work.
- `.gitmodules` is still missing despite root gitlinks for `Meta_Ours` and `dsmil-wsi`; this should be repaired or `Meta_Ours` should be vendored later.
- Existing documents may still contain old root-relative paths; run a path-reference audit before paper writing or formal evidence freeze.
- Formal Research OS artifacts remain missing: `hypothesis_registry.md`, `research_direction.md`, `target_result_contract.md`, `decision_log.md`, `claim-evidence-table.md`, `result_adequacy_report.md`.
