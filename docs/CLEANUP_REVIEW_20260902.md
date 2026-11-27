# Cleanup review — 2026-09-02

## Kept intentionally

- Canonical data, splits, checkpoints, predictions and provenance.
- Incomplete learned-router checkpoints, because they can still be resumed.
- `ideaspark_run/`, `soict_cggr/`, diagnostics and archives because current
  research claims reference them.
- Source-frozen `*.bak` / `*.fallback_backup` files that are tracked by Git;
  deleting them would invalidate source manifests and provenance.
- Root manuscript figures (`fig2.png`, `fig4.png`, `fig_overview.png`) because
  `reports/manuscript/conference_101719.tex` references them.

## Removed

- Generated `__pycache__`, `.pytest_cache` and `.pyc` files.
- `.DS_Store` metadata.
- Empty agent terminal logs and the empty failed `phaseB_v1.log`.
- Empty abandoned directories: RGGS `run_v2`, diagnostic cache and
  `scripts/analysis`.

## Organization and safety changes

- Added `docs/PROJECT_ENTRYPOINTS.md` as the repository navigation map.
- Documented `canonical_v2`, CGGR and learned-router result policies.
- Changed the learned-router runner to resume by default. `FRESH=1` now renames
  the previous run rather than recursively deleting it.

## Functional defects fixed

- `mask_ratio=0` is now a real no-masking control in GMMamba IMM.
- The canonical evaluator now reports Brier score and binary NLL at both slide
  and patient level, and rejects invalid probabilities.

## Remaining structural debt

- The root repository contains a dirty nested `Meta_Ours` Git repository; its
  current experimental code must be committed/pinned before publication.
- `common_evaluator.py` has a divergent legacy copy at
  `scripts/audit/common_evaluator.py`; canonical execution must use the root
  implementation.
- Historical logs occupy about 208 MB. They were retained because they are the
  only provenance for several runs; archive/compress them only after linking
  each canonical result to its internal `train.log`.
- `.git` occupies about 1.4 GB. No Git garbage collection was performed because
  it affects recoverability and is not required for runtime cleanliness.

## Verification

- Relevant contract suite: 89 passed, 1 skipped.
- Learned-router shell syntax: valid.
- Git whitespace checks: clean.
