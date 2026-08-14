# REPOSITORY_STATUS.md — Census / Inventory of the Repository (cleanup-time snapshot)

> Generated 2026-08-08 (branch `chore/repository-standardization-20260808`) as a point-in-time
> census. NOTE: many large/generated directories are **git-ignored**; the census below is of the
> *worktree*, not the git index.

---

## 1. Git state

- HEAD: `chore/repository-standardization-20260808` (was `main`); the branch is currently only a
  single-commit copy of the (pre-existing) working state — **NO cleanup commit yet made.**
- `git status` before census: **106 changed entries** → 40 tracked deletions + 14 modified +
  untracked (full listing: `audit/repository_cleanup/git_status_before.txt`; deletions list in
  `/tmp/opencode/pre_existing_deletions.txt`). **None of those are ours; leave untouched.**
- `.gitmodules` **absent**; gitlinks (mode 160000) exist for `Meta_Ours` + `dsmil-wsi` (nested
  repos, unregistered). DO NOT run `git submodule`.
- git-ignored: `data/`, `data_cache/`, `results/`, `logs/`, `snapshots/`, `archive/cleanup_*/`,
  model checkpoints `*.pth`, `*.h5`, most `*.csv` under `results/`.
- Symlinks: root `best_result.md`, `evidence_ledger.md`, `decision_log.md`, ... point into
  `research_os/` (legacy research-state files). Do not overwrite the symlinks.

## 2. Top-level directory census (this snapshot)

| dir | tracked? | state |
|---|---|---|
| `Meta_Ours/`, `GMMamba/`, `MambaMIL/`, `ACMIL/`, `IBMIL/`, `TransMIL/`, `dsmil-wsi/` | source roots | **[CANONICAL/EXTERNAL]** see ARTIFACT_REGISTRY |
| `data/` | git-ignored | large feature stores (TCGA-Lung/all_features UNI2-h 1536-D, TCGA-ESCA, TCGA-*…) |
| `data_cache/` | git-ignored | drop cache (collab/backup) — huge; do not touch |
| `results/` | git-ignored | canonical checkpoints + quarantine + archives (see §3) |
| `splits/` | tracked-ish | canonical split (frozen) + legacy/other corpora |
| `diagnostics/` | git-ignored | routing-audit engines & outputs (v3 = CURRENT), analysis_ladder, predictions, calibration |
| `scripts/` | tracked-ish | runners, audit scripts, duplicates of evaluator (see §4) |
| `experiments/` | tracked-ish | registry/manifests |
| `reports/` | tracked-ish | manuscripts/analyses incl. `candidate_e_cal` |
| `research_os/` | tracked-ish | legacy research-state files (symlink targets) |
| `archive/` | mixed | cleanup snapshots `cleanup_20260720_*`, `cleanup_20260807/`, `deprecated/`, `pending_review*` |
| `audit/` | tracked-ish | audit notes + **this cleanup record** (`repository_cleanup/`), MOVE_LOG.csv |
| `paper_candidate_e/` | tracked-ish | candidate e LaTeX manuscript |
| `logs/`, `snapshots/` | git-ignored | runtime | Recommended re-scan-frequency: on each major change |
| root `*.md` | tracked | papers/state/history (some symlinks → `research_os/`) |

## 3. results/ census (as of this snapshot)

```
results/
├── README.md                     (standardization notes, in Vietnamese)
├── fold_status_summary.csv
├── canonical/TCGA-Lung/
│   ├── hier_seed42_fold{0..4}/       ✅ best_model.pth + config/provenance + metrics + preds
│   ├── ier_seed42_fold{0..4}/        ✅
│   ├── hier_identity_seed42_fold{0,1,2}/  ✅ (3/4 present; fold3+4 missing/pending)
│   └── (other dirs)
├── canonical/TCGA-ESCA/
│   └── hier_seed42_fold{0..4}/       ✅
├── sota_canonical/               ⚠ 30-epoch fold-0 screens — not primary evidence
├── _quarantine_20260807/        ⚠ legacy + moved-out stuff (keep as-is)
├── _archive, _archive_foreign_baselines/  ⚠ older archives
```

## 4. Known duplicate / divergence risks (to resolve or document)

- **`common_evaluator.py` duplicated**: repo root + `scripts/audit/common_evaluator.py`.
  Verify both are identical (see `audit/repository_cleanup/duplicates.md`); run, don't diverge.
- **`run_fair_all.sh`** (the canonical fair runner) is the only "master" — `run_canonical_*.sh`
  are minimal wrappers; do not create parallel runners.
- **`diagnostics/routing_oracle_audit/` (v1) vs `…_audit_v2/` vs `…_audit_v3/`** — keep all three
  but mark v1 INVALIDATED (see ARTIFACT_REGISTRY §4).

## 5. Actionable status (what still needs doing)

- [x] create `audit/repository_cleanup/` + `git_status_before` + `checksums_before.txt`
- [x] write PROJECT_MAP / CANONICAL_PROTOCOL / EXPERIMENT_REGISTRY / ARTIFACT_REGISTRY /
      CURRENT_RESEARCH_STATE (this file)
- [ ] move nothing yet (anything large is git-ignored; fine)
- [ ] `duplicates.md` (hash compare common_evaluator + CSV pairs)
- [ ] `config.yaml` copy into `configs/canonical/` from the actual run config
- [ ] add SUPERSEDED header to ROUTING_ORACLE_AUDIT.md + v1 README (only tone-of-message changes)
- [ ] collect `move_manifest.csv` for any album-move performed later
- [ ] `PROPOSED_TIER2_CHANGES.md` (describe fair-baseline rerun, split-ratio read, duplicate moves)
- [ ] final `REPOSITORY_CLEANUP_REPORT.md`

## Validation markers used for this census
- `git ls-files --stage` for gitlink detection; `git status --porcelain` for worktree deltas;
  `ls -d */` for directory census; `git check-ignore` for ignore assertions.