# ARTIFACT_REGISTRY.md — File/Artifact Registry with Status

> **Before rel/quote:** lookup the artifact status here. **Before deleting/moving any file**:
> check this registry first (see `audit/repository_cleanup/move_manifest.csv`).
> Statuses: **[CANONICAL]** frozen, **[ACTIVE]**, **[SUPPORTIVE]**, **[LEGACY]**, **[OBSOLETE]**,
> **[INVALIDATED]**, **[ARCHIVE]**, **[EXTERNAL]**.

---

## 1. Source trees

| path | status | provenance |
|---|---|---|
| `Meta_Ours/` | **[ACTIVE]** | our HIER + baseline impl, commit `6779549` (pre-GRACE snapshot) tracked as regular files |
| `GMMamba/GMMamba/` | **[EXTERNAL]** | vendored GMMamba (IMM/CSS modules); `datasets/` tracked; rest untracked |
| `MambaMIL/` | **[EXTERNAL]** | vendored mamba-ssm 2.2.2; partial tracking |
| `ACMIL/`, `IBMIL/`, `TransMIL/` | **[EXTERNAL]** | baselines, partial tracking |
| `dsmil-wsi/` | **[EXTERNAL]** | gitlink, unregistered (no `.gitmodules`) |
| `CandidateA_Rebuild/` | **[LEGACY]** | obsolete impl |

## 2. Data & splits

| artifact | status | notes |
|---|---|---|
| `data/TCGA-Lung/all_features/` | **[CURRENT]** (immutable) | UNI2-h 1536-D features |
| `splits/canonical/TCGA-Lung/fold_{0..4}.csv` | **[CURRENT]** | 1043 slides / 946 patients; checksums pinned |
| `splits/canonical/TCGA-Lung/CHECKSUMS.md5` | **[PROVENANCE]** | md5 list |
| `splits/TCGA-Lung/fold_*.csv` (old) | **[OBSOLETE]** | 647 corpus — do not use |
| `diagnostics/…` | see §5 |

## 3. Results

| artifact | status |
|---|---|
| `results/canonical/TCGA-Lung/hier_seed42_fold{f}/` (fold0–4) | **[CURRENT]** — HIER primary |
| `results/canonical/TCGA-Lung/ier_seed42_fold{f}/` (fold0–4) | **[CURRENT]** — IER |
| `results/canonical/TCGA-Lung/hier_identity_seed42_fold{0,1,2}/` | **[ACTIVE]** — control |
| `results/canonical/TCGA-ESCA/hier_seed42_fold{f}/` (fold0–4) | **[CURRENT]** — ESCA |
| `results/sota_canonical/**/` | **[OBSOLETE]** — 30-epoch screens, not fair protocol |
| `results/_quarantine_20260807/**` | **[QUARANTINE]** — do not use |
| `results/_archive*`, `results/canonical/_old_experiments` | **[ARCHIVE]** |
| `results/fold_status_summary.csv` | **[SUPPORTIVE]** |
| `results/README.md` | **[SUPPORTIVE]** standardization notes (in Việt) |

## 4. Routing-oracle / diagnostics — lineage (critical)

| artifact | status | which statement |
|---|---|---|
| `diagnostics/routing_oracle_audit/` (v1 outputs) | **[INVALIDATED]** | metric bug — **do not quote** |
| `ROUTING_ORACLE_AUDIT.md` (root) | **[INVALIDATED]** | same |
| `diagnostics/routing_oracle_audit_v2/` | **[SUPPORTIVE]** | v2 (interim, folded into v3) |
| `diagnostics/routing_oracle_audit_v3/` | **[CURRENT]** | **the** routing-aux study. `ROUTING_ORACLE_AUDIT_V3.md`, `summary_v3.json`, figures inside |
| routing-audit **engine** `diagnostics/scripts/run_routing_audit_v3*.py` | **[ACTIVE]** | corrected engine |
| `diagnostics/analysis_ladder*` | **[LEGACY]** | older analyses |
| `diagnostics/predictions/**` | **[SUPPORTIVE]** | collected pred snapshots |

## 5. Scripts

| path | status |
|---|---|
| `common_evaluator.py` (root) and `scripts/audit/common_evaluator.py` | **[ACTIVE]** — same code, **two copies** (see `audit/repository_cleanup/duplicates.md`) |
| `scripts/run_fair_all.sh` | **[ACTIVE]** — canonical fair master runner |
| `scripts/run_canonical_{lung,ier,esca_hier,sota}.sh` | **[ACTIVE]** |
| `scripts/audit/common_evaluator.py`-driven audit scripts | **[SUPPORTIVE]** |
| `scripts/{90,q1…}.sh`, `run_part*.sh` (legacy) | **[LEGACY]** (one-shot) |
| `diagnostics/scripts/*` | **[SUPPORTIVE]** hundreds of audit/plot scripts |
| `scripts/agent_*.py` | **[LEGACY]** — unused, retained |

## 6. Reports / research-state

| Root file | status |
|---|---|
| `ROUTING_ORACLE_AUDIT.md` | **[OBSOLETE — INVALIDATED]** refer to `ROUTING_ORACLE_AUDIT_V3.md` |
| `CURRENT_RESEARCH_STATE.md` | **[ACTIVE]** canonical summary |
| `REPOSITORY_STATUS.md` | **[ACTIVE]** census of repo |
| `PROJECT_MAP.md`, `CANONICAL_PROTOCOL.md`, `EXPERIMENT_REGISTRY.md`, `ARTIFACT_REGISTRY.md` | **[ACTIVE]** this suite |
| `README.md` (if any root) | **[OBSOLETE]** old readme (deleted from worktree by user; see `audit/repository_cleanup/git_status_before.txt`) |

## 7. archive/ (physical archive)

`archive/` → `archive/cleanup_2026*` (retain), `archive/deprecated/`, `archive/pending_review*`, `archive/candidate_e_cal/*`
→ **[ARCHIVE]**.

---

## Rules

1. Prefer adding status labels before deleting anything; never `rm` canonical/current data.
2. Move-only protocol: `git mv` (tracked) or `mv`+move_manifest.csv entry (untracked); update this
   file + `PROJECT_MAP` + `REPOSITORY_STATUS` when anything moves.
3. Do not overwrite symlinks; they point into `research_os/`.