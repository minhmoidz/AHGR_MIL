# REPOSITORY_CLEANUP_REPORT.md — Summary of the 2026-08-08 standardization

> TIER 1 (as auto-allowed by `spec`) execution record. All actions are **documentary**
> (new registry/readme/status docs, SUPERSEDED markers, config snapshots, checksums). No
> scientific asset was moved or deleted. Big data (`data/`, `results/`, `logs/`, `snapshots/`) are
> git-ignored and untouched.

---

## What was done

| action | output | notes |
|---|---|---|
| New branch | `chore/repository-standardization-20260808` | from main; clean |
| Before-state snapshot | `audit/repository_cleanup/git_status_before.txt` | 106 changed entries; user's uncommitted work left as-is |
| Checksums before | `audit/repository_cleanup/checksums_before.md5` | canonical folds + models + configs + common_evaluator hashed |
| Repository map | `PROJECT_MAP.md` | dir/asset→status classification, safety rules |
| Canonical protocol | `CANONICAL_PROTOCOL.md` | the authoritative eval spec (splits, which=patient-level, gate, gate-15, label_smoothing 0) |
| Experiment registry | `EXPERIMENT_REGISTRY.md` | runs + canonical patient-AUCs |
| Artifact registry | `ARTIFACT_REGISTRY.md` | file-level status incl. routing v1/v2/v3 lineage |
| Research state | `CURRENT_RESEARCH_STATE.md` | headline numbers (HIER 0.9347, IER 0.9429, oracle top-3 0.9534) with warnings |
| Repo status | `REPOSITORY_STATUS.md` | census + status of cleanup |
| Root README | `README.md` (replaced) | quickstart + safety |
| Config snapshots | `configs/canonical/{hier,ier}_tcga-lung.yaml` (+README documenting **group_aux_gamma 0.1 vs 0.01** quirk) | verbatim from run config.yaml |
| env template | `.env.example` | MAMBA_BACKEND, num_workers, threads, seed |
| splits README | `splits/README.md` (+ canonical already existed) | 647-warning reproduced |
| data README | `data/README.md` (ignored) + tracked `docs/DATA.md` | features detail |
| ownership map | `docs/CODE_OWNERSHIP_MAP.md` | module→origin→status |
| script inventory | `docs/SCRIPT_INVENTORY.md` | classify 20+ scripts |
| duplicates | `audit/repository_cleanup/duplicates.md` | **common_evaluator divergence detected** |
| SUPERSEDED labels | added to v1 audit doc + `diagnostics/routing_oracle_audit/README_SUPERSEDED.txt` | v1 invalidated; point to v3 |
| proposed changes | `audit/repository_cleanup/PROPOSED_TIER2_CHANGES.md` | P2-1..P2-7 all require owner approval |

## Key decisions / findings

1. **common_evaluator.py duplication is a real drift risk** — root is canonical patient-level,
   `scripts/audit/common_evaluator.py` is old slide-level; see `duplicates.md` + P2-1.
2. **HIER vs IER differ also in `group_aux_gamma`** (0.1 vs 0.01) — logged in
   `configs/canonical/README.md`; proposal P2-2.
3. **`results/sota_canonical/*` is a screen, not evidence** — fair baselines run is P2-3, needed
   before any baseline claim.
4. **Routing-oracle**: only v3 is quoteable. v1 invalidated (metric bug), v2 interim.
5. `Meta_Ours`/`dsmil-wsi` are gitlink placeholders without `.gitmodules` — untouched.

## Nothing executed
All changes are add-only (new files / labels / configs). A `git log` diff shows no deletions of
user content. Move manifest is empty except `data/README.md` creation.

## Next steps (need your approval)
P2 items in `PROPOSED_TIER2_CHANGES.md`: evaluator consolidation, IER γ0.1 rerun, fair-baseline
run, ESCA split standardize, dead-script quarantine, data provenance, env hygiene.

---
*Ready to be reviewed. T.2-P2 changes will be executed on approval & logged in `move_manifest.csv`.*