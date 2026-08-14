# Interrupted Runs Audit

This file records interrupted/terminated HIER-MIL processes with HONEST evidence
quality. No PID or command is stated unless captured evidence exists.

## 1. Missing `--dataset TCGA-Lung` runs (fallback to TCGA-ESCA)

- PID: UNKNOWN (post-hoc)
- exact_command: UNKNOWN
- evidence_available: no pre-termination ps snapshot
- Reason (reconstructed): output recorded a config resolved to `TCGA-ESCA`
  instead of `TCGA-Lung` and no provenance wrapper was used.
- Output (verified present):
  `results/_archive/interrupted_metadata_or_provenance/results/canonical/TCGA-Lung/hier_seed42_fold0`
  `results/_archive/interrupted_metadata_or_provenance/results/canonical/TCGA-Lung/hier_seed42_fold1`
- Both destinations exist (checked 2026-08-02) and are logged in
  `audit/MOVE_LOG.csv` rows 1–2.

## 2. Double-launcher race-condition runs

- PID: UNKNOWN (post-hoc). PIDs `61221, 61280, 62064, 62066` were previously
  written in this file but there is NO captured ps evidence for them; they are
  NOT treated as verified.
- exact_command: UNKNOWN
- evidence_available: no pre-termination ps snapshot
- Reason (reconstructed): two launcher invocations raced; outputs were moved to
  a `_race_condition` suffix. The exact kill action (if any) is NOT evidenced
  and is not asserted.
- Output (verified present):
  `results/_archive/interrupted_metadata_or_provenance/results/canonical/TCGA-Lung/hier_seed42_fold0_race_condition`
  `results/_archive/interrupted_metadata_or_provenance/results/canonical/TCGA-Lung/hier_seed42_fold1_race_condition`
- Logged in `audit/MOVE_LOG.csv` rows 3–4.

## 3. Unauthorized batch-launch termination (post-hoc record)

- PID: UNKNOWN (post-hoc)
  Previous text claimed `75536, 75692` (and parent launcher `74947`), but no
  pre-termination `ps` snapshot or process log exists anywhere in `audit/`
  that proves those exact PIDs or the exact termination command. Per the
  fail-closed audit rule these are recorded as UNKNOWN, not as verified facts.
- exact_command: UNKNOWN
- evidence_available: no pre-termination ps snapshot
- Reason (reconstructed): a launcher was run before the prelaunch gate was
  approved. Outputs were moved to a `_unauthorized_batch_launch` suffix.
  No `pkill`/`kill` action is asserted because no source evidence proves that
  exact action.
- Output (verified present):
  `results/_archive/interrupted_metadata_or_provenance/results/canonical/TCGA-Lung/hier_seed42_fold0_unauthorized_batch_launch`
  `results/_archive/interrupted_metadata_or_provenance/results/canonical/TCGA-Lung/hier_seed42_fold1_unauthorized_batch_launch`
- Logged in `audit/MOVE_LOG.csv` rows 5–6.

## 4. Prelaunch-cleanup quarantine (2026-08-02)

- The empty partial output dirs `results/canonical/TCGA-Lung/hier_seed42_fold2`
  and `hier_seed42_fold3` (created 14:10 by the unauthorized batch launch) were
  moved to:
  `results/_archive/prelaunch_partial/results/canonical/TCGA-Lung/hier_seed42_fold2_partial_1785656704`
  `results/_archive/prelaunch_partial/results/canonical/TCGA-Lung/hier_seed42_fold3_partial_1785656704`
- Logged in `audit/MOVE_LOG.csv` rows 7–8.

## Principle

Only repo-owned processes verified by exact PID + command + parent launcher +
output path may ever be terminated. With no pre-termination snapshot, nothing
here asserts a PID, an exact command, or a kill action.
