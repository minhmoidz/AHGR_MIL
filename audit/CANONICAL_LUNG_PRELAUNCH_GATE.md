# Prelaunch Gate — Canonical Lung/ESCA Routing Matrix

Final report generated 2026-08-02. Every claim below is backed by a live
command, a real exit status, or a verified file path. Where evidence is
unavailable the field is explicitly `UNKNOWN` (nothing is fabricated).

Matrix: `audit/CANONICAL_LUNG_RUN_MATRIX.md`
Title: **BiMamba-topology-verified canonical matrix with legacy P6 baseline provenance**

---

## Gate 1 — Environment / BiMamba binding (`scripts/env.sh`)

`scripts/env.sh` matches the required content (CONDA_ENV=gmmamba, vendor
PYTHONPATH, SPLIT_DIR, FEAT_DIR, MAMBA_BACKEND=native).

Exact check (run live):
```bash
source scripts/env.sh
conda run -n "$CONDA_ENV" env PYTHONPATH="$PYTHONPATH" MAMBA_BACKEND="$MAMBA_BACKEND" \
  python -c 'import models.IMM as m; print(m.BiMamba.__module__+"."+m.BiMamba.__name__)'
```
Last output line:
```
mamba.mamba_ssm.modules.bimamba.BiMamba
```
exit=0

Result: **PASS**

## Gate 2 — Provenance wrapper (`scripts/run_with_provenance.sh`)

Interface: `scripts/run_with_provenance.sh [--model-family FAMILY] <out_dir> <command...>`.
All binding/torch/mamba_ssm checks run inside gmmamba via
`conda run -n "$CONDA_ENV" env PYTHONPATH="$PYTHONPATH" MAMBA_BACKEND="$MAMBA_BACKEND" python ...`.
Full evidence: `audit/PROVENANCE_WRAPPER_TEST.md`.

### Test 1 — Positive HIER environment
`bash scripts/run_with_provenance.sh audit/_test_positive_wrapper_v2 /bin/bash -lc 'echo hello'`
- stdout: `hello`
- exit: **0**
- provenance.yaml records `resolved_backbone: mamba.mamba_ssm.modules.bimamba.BiMamba`,
  `resolved_bimamba_module_file: .../MambaMIL/MambaMIL/mamba/mamba_ssm/modules/bimamba.py`,
  `mamba_ssm_version: 2.2.2`, end fields appended. (full YAML in test doc)

### Test 2 — Direct-baseline marker
`bash scripts/run_with_provenance.sh --model-family ACMIL audit/_test_baseline_marker_v2 /bin/bash -lc 'echo baseline_marker_ok'`
- stdout: `baseline_marker_ok`
- exit: **0**
- provenance.yaml records `model_backbone: not_applicable_to_bimamba`,
  `resolved_bimamba_environment: mamba.mamba_ssm.modules.bimamba.BiMamba`.

### Test 3 — Negative fail-closed (vendor roots hidden)
`env -i HOME="$HOME" PATH="$PATH" bash scripts/run_with_provenance.sh audit/_test_negative_wrapper_v2 /bin/bash -lc 'echo SHOULD_NOT_RUN'`
- stdout: `[PROVENANCE FATAL] Binding check failed or unresolved. ... Not executing target command.`
- exit: **3**
- `echo SHOULD_NOT_RUN` never appears anywhere.
- `audit/_test_negative_wrapper_v2/train.log` does NOT exist (only provenance.yaml).
- This is not merely `PYTHONPATH=/dev/null`; the wrapper does not re-prepend
  vendor roots itself, so an unset `PYTHONPATH` truly hides both vendor roots.

### Bonus — no silent resume
Wrapper against existing non-empty dir `audit/_test_positive_wrapper_v2`:
`[PROVENANCE FATAL] Directory ... already exists and is not empty. Refusing to resume/overwrite.` exit=**1**; dir contents unchanged.

Result: **PASS**

## Gate 3 — Uniform GRACE semantics

Canonical family name: `uniform_grace_identity_ctrl`. Matrix/launcher call it
**identity embedding routing + GRACE auxiliary regularization** (NOT a plain baseline).

Evidence (`file:line`):
- `Meta_Ours/models/grace.py:109-110` — `uniform` control sets `alpha = 1/G`.
- `Meta_Ours/models/grace.py:37-38` — `scale = G * alpha`; with uniform `scale = 1`, so
  `routed = (1-beta)*h + beta*(h*1) = h` → identity routing.
- `Meta_Ours/core_ours.py:108-112` — routing only applied when `grace_routing == 'on'` (and beta>0).
- `Meta_Ours/core_ours.py:289` and `:442-455` — `grace_base_ce_weight=0.1`, `grace_lambda_unc=0.05`
  are non-zero, so `loss = main + 0.1*loss_base + lambda_unc_eff*loss_unc` stays active.
- All flags exist in the parser: `Meta_Ours/run_ours.py:674, 693, 721-749`.

Launcher/dry-run emits exactly:
`--use_grace --grace_routing on --grace_control uniform --grace_beta 1.0 --grace_warmup_epochs 5 --grace_beta_ramp_epochs 5 --patch_aux_gamma 0 --group_aux_gamma 0 --grace_base_ce_weight 0.1 --grace_lambda_unc 0.05`

Result: **PASS**

## Gate 4 — Run matrix

`audit/CANONICAL_LUNG_RUN_MATRIX.md`:
- Title exactly `BiMamba-topology-verified canonical matrix with legacy P6 baseline provenance`.
- Exactly **28** NEW job rows (verified: `grep -cE '^\| run-[0-9]{3} \|' audit/CANONICAL_LUNG_RUN_MATRIX.md` → 28).
- HIER f0–f4, IER f0–f4, uniform_grace_identity_ctrl f0–f4, ACMIL f1–f4, DSMIL f1–f4, TransMIL f0–f4.
- Every row: run ID, family/mode, fold, exact output path, split path, full split SHA-256,
  expected test rows, runner script, provenance class, pre-launch status, exact command template.
- Provenance-level table included (P6 baseline = retrospective; 28 new jobs = prospective wrapper).

Split hashes / test rows verified live: fold0 `8f625972…66dc45`/215, fold1 `bb22cd5e…d22020`/202,
fold2 `0052b635…efc94a8`/211, fold3 `18958b90…7b6841`/205, fold4 `f4205a5d…63daef3`/210.

Result: **PASS**

## Gate 5 — Launcher (`scripts/run_canonical_lung.sh`)

- `#!/usr/bin/env bash`, `set -euo pipefail`, `source scripts/env.sh`, `MAX_JOBS=2`.
- `--dry-run` has no side effects (verified: no dirs created, no processes, no files).
- Arrays only; no `eval`; no `bc`; no `rm`/`git checkout`/`git restore`/`git stash`/`pkill`
  (scanned, only benign false positives from the word "uniform").
- Every job routed through the provenance wrapper with an explicit `--model-family`.
- Direct baselines use real runners (verified via `--help`):
  - ACMIL `ACMIL/ACMIL/run_esca.py` — accepts `--fold/--split_csv/--feature_dir/--output_dir/--epoch/--seed/--label_smoothing/--num_workers` (no `--dataset`, no `--n_classes`).
  - DSMIL `dsmil-wsi/run_esca_uni.py` — same option set (no `--dataset`, no `--n_classes`).
  - TransMIL `TransMIL/TransMIL/run_esca.py` — same option set (no `--dataset`, no `--n_classes`).
  - `Meta_Ours/run_ours.py` confirmed to have **no** `--model` option (`--help` grep count = 0);
    the launcher never calls `run_ours.py --model`.
- HIER exactly: `--use_ier_patch --use_ahgr --patch_aux_gamma 0.1 --group_aux_gamma 0.1 --aux_warmup_epochs 5`.
- IER exactly: `--use_ier_patch --patch_aux_gamma 0.1 --aux_warmup_epochs 5`.
- Uniform: exact C4 flag set.
- Fail-closed scheduler (validated with a standalone harness replicating the exact logic):
  - Phase A (8 success jobs): all launched, exit statuses reaped, FAILED=false.
  - Phase B (job 3 fails): FAILED=true; later never-launched jobs SKIPped;
    already-running jobs waited and reported; final exit non-zero.
  - Phase C: after run-002 fails, run-003/run-004 never launched (their flags absent);
    already-running run-001 drained. No auto-retry.
- `bash -n scripts/run_canonical_lung.sh` → OK.

Result: **PASS**

## Gate 6 — Audit records honesty (C7)

- `audit/A1c_restore.md`: declares **PRE_RESTORE_EXACT_SNAPSHOT: UNAVAILABLE**; removed the
  malformed diff; exact archive layout stated. `results/_archive/wrong_backbone/` is a FLAT
  archive: `hier_seed42_fold2` was archived under renamed `canonical_TCGA-Lung_hier_seed42_fold2`
  (original relative tree NOT preserved for it); the other 4 keep their names. All 5 source and
  5 destination paths verified to exist.
- `audit/INTERRUPTED_RUNS.md`: all PIDs/commands now `UNKNOWN`; previous claims
  (75536/75692/74947, 61221/61280/62064/62066) flagged as having no captured ps evidence; no
  `pkill`/kill action asserted. All 6 interrupted archive destinations verified present.
- `audit/MOVE_LOG.csv`: 8 rows; every destination verified to exist (6 in
  `interrupted_metadata_or_provenance/…`, 2 new in `prelaunch_partial/…`).

Result: **PASS**

## Gate 7 — Prelaunch dry-run / collision / row-count

Fresh run on the clean state:
- `bash scripts/run_canonical_lung.sh --dry-run` → exit 0, exactly **28** jobs printed,
  each with run ID, output path, runner, exact command, split full SHA-256, expected test
  rows, and provenance model family.
- No output directory created by dry-run (only legacy `ACMIL_seed42_fold0` /
  `DSMIL_seed42_fold0` remain).
- Collision check: all 28 target paths are free (`no OCCUPIED` lines).
- Matrix row count: 28.

Result: **PASS**

## Gate 8 — GPU / process snapshot (observation only)

```
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
0, NVIDIA GeForce RTX 4090, 3471 MiB, 10 %
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
3878398, python, 3420 MiB
```
PID 3878398 belongs to user `khoipv` (`python -m qavu run …`), a different project —
NOT repo-owned, left untouched. No repo-owned HIER/MIL process is running.

Result: **PASS**

## Pre-train re-verification (2026-08-02, second pass)

Independent re-check immediately before authorizing the batch. All non-training.

### Data / splits
- `splits/canonical/TCGA-Lung/fold_{0..4}.csv` columns `slide_id, patient_id, split, label, cohort`;
  every slide_id in all 5 folds has its `.h5` feature file (`0` missing per fold; 1043 files total).
- All 5 canonical CSVs byte-identical with the copies under
  `Meta_Ours/w8yi_suite/common/splits/TCGA-Lung/` (`cmp` = IDENTICAL).
- Feature dim verified **1536** (`data/TCGA-Lung/all_features/*.h5` keys `annots, coords, coords_patching, features`).

### End-to-end wrapper with REAL commands (non-training, `--help`)
All executed through `scripts/run_with_provenance.sh` inside the gmmamba env; all exit 0 and write
full provenance (resolved backbone `mamba.mamba_ssm.modules.bimamba.BiMamba`, mamba_ssm 2.2.2,
end fields appended):
- `--model-family hier` + `python Meta_Ours/run_ours.py --help` → exit 0, `model_backbone=BiMamba`.
- `--model-family ACMIL` + `python ACMIL/ACMIL/run_esca.py --help` → exit 0, `model_backbone=not_applicable_to_bimamba`.
- `--model-family DSMIL` + `python dsmil-wsi/run_esca_uni.py --help` → exit 0, `not_applicable_to_bimamba`.
- `--model-family TransMIL` + `python TransMIL/TransMIL/run_esca.py --help` → exit 0, `not_applicable_to_bimamba`.

### Forward-pass smoke (no_grad, NO training/backward) on canonical fold_0
Both configs built the full pipeline on real 1536-dim features with BiMamba:
- `uniform_grace` (grace uniform + routing on): val_function OK; GRACE `alpha=1/10`, `scale=1`,
  routing provably identity (`h_routed == h_all`, atol 1e-5); `loss_base≈0.57`, `loss_unc≈1.00`
  non-zero → aux reg active; prediction loop OK.
- `hier_ier_ahgr` (IER-Patch + AHGR): val_function OK; prediction loop OK.
- Model sizes: basedmodel 4.55M params, classifymodel 1.05M (small; 2 concurrent jobs trivially fit one 4090).

### GPU
`nvidia-smi`: RTX 4090, `40 MiB / 24564 MiB`, util 0% — GPU 0 free (prior PID 3878398 no longer listed).

### Dry-run regression
`bash scripts/run_canonical_lung.sh --dry-run` still prints exactly **28** jobs.

Result: **PASS**

## Routing-control redesign (2026-08-02, decision (a): replace)

`uniform_grace_identity_ctrl` is NOT a clean "uniform routing" control vs hier: a config diff
(reproduced with the real parser via `/tmp/opencode/dump_cfg.py`, flags identical to the launcher)
shows **7 differing keys** between `hier` and `uniform_grace_identity_ctrl`:

- `grace_control: none → uniform`
- `grace_routing: off → on`
- `group_aux_gamma: 0.1 → 0.0`
- `patch_aux_gamma: 0.1 → 0.0`
- `use_ahgr: true → false`
- `use_grace: false → true`
- `use_ier_patch: true → false`

It simultaneously adds the GRACE loss and removes IER+AHGR aux supervision, so
hier vs uniform_grace_identity_ctrl is confounded. The earlier
"hier − uniform_ctrl = −0.0374, p=0.046" analysis is **discarded** as confounded.

Replacement (implemented):

- New flag `--ahgr_identity` in `Meta_Ours/run_ours.py` + `Meta_Ours/models/AHGR_module.py`
  (`identity_mode`). Forward computes logits/entropy/w normally; `w_eff = ones_like(w)`;
  `h_prime = w_eff.unsqueeze(-1)*h`; aux still returns the ORIGINAL learned `w`. Unit test
  `/tmp/opencode/test_ahgr_identity.py` asserts `h'==h`, aux weight != 1, logits/entropy identical
  under toggle. → clean control **hier_identity** (w_eff≡1 with identical IER+AHGR supervision).
- Second near-free control: **hier_random** via existing `--use_random_routing`.
- `uniform_grace_identity_ctrl` keeps its name but is moved to the GRACE group (not launched now).
- Triplet: hier (learned) / hier_identity (≡1) / hier_random (random).

Revised batch = P1 (Lung ier/hier/hier_identity 15 + ESCA hier_identity 5 = 20), P2 (hier_random
10), P3 (SOTA 15) — see `audit/CANONICAL_LUNG_RUN_MATRIX.md`. Launchers:
`scripts/run_canonical_lung.sh` (P1 default; `--p2` `--p3`) and `scripts/run_canonical_esca.sh`
(P1 default; `--p2`). Backbone gate unchanged (fail-closed, `IMM.py` SHA-256 = HEAD).

## Remaining warnings for the operator (not launch blockers)

1. Legacy scripts must NOT be run during/around the batch — they call `run_ours.py`/runners
   DIRECTLY without the wrapper (no provenance) and some reuse the matrix output dirs:
   - `scripts/run_canonical_sota.sh` → writes `ACMIL/DSMIL/TransMIL_seed42_foldN` (same names as
     matrix runs) without provenance; any such output would later be quarantined.
   - `scripts/run_canonical_uniform.sh` → old `uniform_ctrl` naming, no `--use_grace`.
   - `scripts/run_canonical_ier.sh` → chains `run_canonical_lung.sh` (harmless, stale).
   **Mitigation applied (2026-08-02):** all three now abort with exit 1 unless `ALLOW_LEGACY=1`,
   printing a pointer to `scripts/run_canonical_lung.sh`. `bash -n` OK. After the routing-control
   redesign, dry-run counts are: Lung P1 = 15 (`--dry-run`), +P2/P3 = 35 (`--dry-run --p2 --p3`);
   ESCA P1 = 5, +P2 = 10.
2. `generate_report.sh` lines 25-26 still invoke the wrapper with the removed `--model` flag; if run
   it would FAIL. Historical, not part of the launch.
3. `scripts/run_with_provenance.py` (old Python wrapper, `provenance_execution.json`) is stale/unused.
4. `fix_mode_rules.py` is a one-off maintenance rewrite of `diagnostics/harvest_predictions.py`
   MODE_RULES (old naming); not used by the launcher.
5. mamba_ssm 2.2.2 emits harmless `torch.cuda.amp.custom_fwd/bwd` deprecation FutureWarnings on
   stderr; the wrapper tees them into `train.log`. Non-blocking.
6. Repos are git-dirty (audit artifacts untracked); provenance records `git_root_dirty: true`,
   `git_meta_dirty: true`.

## UNKNOWN / unresolved items (honest accounting)

- `PRE_RESTORE_EXACT_SNAPSHOT: UNAVAILABLE` — the pre-restore `IMM.py` snapshot was never
  captured; `audit/backup/IMM.py.current` is reconstructed evidence only.
- Interrupted-run PIDs and exact commands: `UNKNOWN` (no pre-termination ps snapshot).
- Exact termination action for prior interrupted runs: `UNKNOWN` (no pkill/kill evidence).
- `results/_smoke/backbone_verify` metadata contradiction: command passed `--dataset TCGA-Lung`
  but recorded `config.yaml` shows `dataset: TCGA-ESCA` → integration topology proof only, not a
  canonical Lung run.
- Legacy provenance: P6 baseline 5-fold and ACMIL/DSMIL fold0 outputs carry retrospective
  (checkpoint topology + config/split) provenance, not new wrapper provenance.

## Final verdict

All runnable prelaunch gates pass with real evidence. Routing-control redesign (decision (a))
implemented and unit-verified; launchers dry-run to the revised 20-run P1 target
(Lung 15 + ESCA 5). P1 training launched in tmux session `p1` (2026-08-02) with the
fail-closed scheduler (MAX_JOBS=2); P2/P3 deferred pending GPU/disk availability.

**VERDICT: PRELAUNCH_APPROVED (P1)**

The independent reviewer should inspect `audit/PRELAUNCH_FIX_SNAPSHOT.md`,
`audit/PROVENANCE_WRAPPER_TEST.md`, `audit/CANONICAL_LUNG_RUN_MATRIX.md`,
`scripts/run_canonical_lung.sh` (dry-run + code review), and this report before
authorizing the 28-run batch.
