# PROJECT_MAP.md — Repository Map and Asset Classification

> **START HERE.** Read this first, then `CANONICAL_PROTOCOL.md`, `CURRENT_RESEARCH_STATE.md`,
> `EXPERIMENT_REGISTRY.md`.

Status labels used throughout this file and the registry docs:

- **[CANONICAL]** — part of the frozen, provenance-logged main protocol
- **[ACTIVE]** — currently used / maintained
- **[SUPPORTIVE]** — helper for canonical work (evaluators, diagnostic tooling)
- **[LEGACY]** — superseded but retained for provenance
- **[OBSOLETE]** — superseded, must NOT be used for scientific claims
- **[INVALIDATED]** — results are wrong; do not quote
- **[ARCHIVE]** — moved out of the active tree; safe to ignore
- **[EXTERNAL]** — third-party / vendored code, not ours

---

## Repository purpose

Research repository for **HIER-MIL**: a hierarchical multiple-instance-learning model for
whole-slide-image (WSI) classification with a group-routing / AHGR component, plus fair
comparison against external baselines. Primary dataset: **TCGA-Lung (LUAD vs LUSC)**;
secondary: **TCGA-ESCA**. Evaluation is **patient-stratified 5-fold CV** with **patient-level
metrics** as the primary quantity.

---

## Top-level layout

```
./
├── [PROJECT SOURCE ROOTS]
├── Meta_Ours/        # ✅ [CANONICAL][ACTIVE]  HIER + baseline implementation (see §source)
├── GMMamba/          #   [EXTERNAL] backbone code we depend on (IMM/CSS modules)
├── MambaMIL/         #   [EXTERNAL] mamba-ssm / BiMamba (vendored module tree)
├── ACMIL/            #   [EXTERNAL] baseline
├── IBMIL/            #   [EXTERNAL] baseline
├── TransMIL/         #   [EXTERNAL] baseline
├── dsmil-wsi/        #   [EXTERNAL] DSMIL engine (gitlink)
├── CandidateA_Rebuild/  [LEGACY] older implementation; results quarantined
├── paper_candidate_e/   [ACTIVE] manuscript draft (LaTeX)
│
├── data/             #   [BIG DATA] features; DO NOT MOVE (§data)
├── splits/           #   [CANONICAL] dataset splits (§splits)
├── results/          #   [CANONICAL + LEGACY] checkpoints & metrics (§results)
├── diagnostics/      #   [LEGACY + ACTIVE] analysis + routing audits (§diagnostics)
├── experiments/      #   [SUPPORTIVE] registry/manifests
├── reports/          #   [LEGACY + ARCHIVE] analysis & manuscript reports
├── research_os/      #   [LEGACY] research state files; root *.md symlink to here
├── archive/          #   [ARCHIVE] frozen cleanup snapshots (§archive)
├── audit/            #   [SUPPORTIVE] audit notes + this cleanup record
├── logs/             #   [MAINTENANCE] run logs (git-ignored)
├── scripts/          #   [ACTIVE + LEGACY] run/eval/audit scripts (§scripts)
│
├── common_evaluator.py      [CANONICAL] shared patient/slide evaluator
├── requirements.txt         [MAINTENANCE]
├── .gitignore
├── PROJECT_MAP.md           (this file)
├── CANONICAL_PROTOCOL.md    [CANONICAL — must read]
├── EXPERIMENT_REGISTRY.md   [CANONICAL — must read]
├── ARTIFACT_REGISTRY.md     [CANONICAL — must read]
├── CURRENT_RESEARCH_STATE.md
├── REPOSITORY_STATUS.md
├── ROUTING_ORACLE_AUDIT.md  [INVALIDATED] → see §diagnostics
└── … (remaining root files — see §root)
```

---

## § source

| path | classification | notes |
|---|---|---|
| `Meta_Ours/` | **[CANONICAL][ACTIVE]** | Current **HIER & baseline** implementation. Reference repo commit `6779549` (pre-GRACE snapshot). Entry points: `run_ours.py` (train), `predict_candidate_e_fold.py`, `core_ours.py` (IERPatch→AHGR → CSS → Classifier). |
| `GMMamba/GMMamba/` | **[EXTERNAL]** | GMMamba repo (its `main.py`, `datasets/`, model modules). Provides `IMM`/`CSS_model` modules that the canonical architecture uses; a vendored fork. |
| `MambaMIL/MambaMIL/` | **[EXTERNAL]** | vendored `mamba-ssm` 2.2.2 + `BiMamba` module; `MAMBA_BACKEND=native` recommended. |
| `ACMIL/` | **[EXTERNAL]** | ASMIL baseline (fold-0 screen only). |
| `IBMIL/` | **[EXTERNAL]** | IBMIL baseline. |
| `TransMIL/` | **[EXTERNAL]** | TransMIL baseline. |
| `dsmil-wsi/` | **[EXTERNAL]** | DSMIL engine/gitlink. |
| `CandidateA_Rebuild/` | **[LEGACY]** | older alternate implementation; results in `results/_quarantine_20260807/`. |

**⚠ Submodule status (IMPORTANT).** There is **no `.gitmodules` file**. `Meta_Ours` and
`dsmil-wsi` exist in the root index as `gitlink` entries (mode 160000) *without* a
`.git/modules` registration — they are **unregistered nested repositories** whose `.git`
lives inside the directory. Do **not** run `git submodule` against them, and do not merge
them into the superproject. The other baselines (`GMMamba`, `MambaMIL`, `ACMIL`, `IBMIL`,
`TransMIL`) are tracked *as regular files* (a few of their entry files + datasets are tracked;
the rest is git-ignored or untracked). See `docs/CODE_OWNERSHIP_MAP.md` for the per-module
ownership table.

## § data

- `data/TCGA-Lung/all_features/` → **UNI2-h 1536-D** per-slide features, canonical feature
  store for the main (Lung) corpus. `data/TCGA-ESCA/`, `data/TCGA-LUAD/`, `data/TCGA-LUSC/`,
  `data/TCGA-RCC_Sample/` → other corpora.
- Everything under `data/` is git-ignored, **large**, and **immovable** during cleanup.
- A `data/README.md` documenting encoder/dimension/coverage is on the roadmap (see
  `PROPOSED_TIER2_CHANGES.md`).

## § splits

| Path | status | purpose |
|---|---|---|
| `splits/canonical/TCGA-Lung/` | **[CANONICAL]** | The **only** valid Lung split. 1043 slides / 946 patients, patient-stratified 5-fold, checksums frozen (`CHECKSUMS.md5`). |
| `splits/TCGA-Lung/` | **[OBSOLETE]** | 647-slide annotation-correlated filter. **Do not use for any claim.** |
| `splits/TCGA-ESCA/`, `TCGA-ESCA-152/`, `TCGA-ESCA-ResNet18/` | **[SUPPORTIVE]** | ESCA partitions (used by ESCA work only). |
| `splits/TCGA-BRCA/`, `splits/TCGA-RCC_Sample/` | **[LEGACY]** | other lineages (RCC used by candidate-e). |

See `splits/README.md` (added in this cleanup) for the big warning.

## § results

| Path | Status | Description |
|---|---|---|
| `results/canonical/TCGA-Lung/` | **[CANONICAL]** | `hier_seed42_fold{0..4}` (5/5), `ier_seed42_fold{0..4}` (5/5), `hier_identity_seed42_fold{0..3}` (fold4 pending). Each dir has `best_model.pth`, `config.yaml`, `provenance.yaml`, `metrics.json`, `predictions.csv`. |
| `results/canonical/TCGA-ESCA/` | **[CANONICAL]** | ESCA `hier_seed42_fold{0..4}` (5/5) |
| `results/sota_canonical/` | **[LEGACY screen]** | 30-epoch fold-0 SOTA screens (undersized; **not** the fair protocol) |
| `results/_quarantine_20260807/` | **[QUARANTINE]** | legacy results moved here (incl. 647-split baselines, old candidate runs). Do not use. |
| `results/_archive/` (old), `results/_archive_foreign_baselines/` | **[ARCHIVE]** | prior snapshots |
| `results/fold_status_summary.csv` | **[SUPPORTIVE]** | inventory of every result directory + metric path |
| `results/README.md` | **[CANONICAL]** | already describes standardization rules in Vietnamese |

**⚠** `results/` is entirely git-ignored (`.gitignore` rule `results/`). Physical moves must be
done via `mv` (not `git mv`) and recorded in `audit/repository_cleanup/move_manifest.csv`.

## § diagnostics — the routing-audit lineage (critical)

```
diagnostics/
├── scripts/run_routing_oracle_audit.py     # v1 engine      [OBSOLETE]
├── routing_oracle_audit/                   # v1 outputs      [INVALIDATED]
├── scripts/run_routing_audit_v2.py         # v2 engine       [ACTIVE, validated]
├── routing_oracle_audit_v2/                # v2 outputs      [SUPPORTIVE]
├── scripts/run_routing_audit_v3*.py        # v3 engine       [ACTIVE, corrected]
├── routing_oracle_audit_v3/                # v3 outputs      [CURRENT]
├── scripts/plot_audit_v2_figs.py, plot_audit_v3_figs.py   [SUPPORTIVE]
```

**Do not quote ROUTING_ORACLE_AUDIT.md (v1).** It was invalidated by the metrics bug; v2 replaced
it, and v3 is the current corrected version. There is also `diagnostics/analysis_ladder*` (older
analysis), `diagnostics/predictions/` (collected prediction snapshots), `diagnostics/scripts/`
(dozens of audit scripts). See `ARTIFACT_REGISTRY.md` for statuses.

## § archive

| path | note |
|---|---|
| `archive/cleanup_20260720_142918/` | prior cleanup snapshot |
| `archive/cleanup_20260807/` | prior cleanup snapshot (dev_junk, legacy_root_scripts, logs) |
| `archive/deprecated/` | deprecated keepable modules |
| `archive/pending_review_20260729/` | review-pending payload |
| `archive/candidate_e_cal/20260726/` | pre-GRACE candidate-e legacy |

`archive/` is partially git-ignored (`archive/cleanup_*/`). Keep as-is.

## § scripts

Inventory + classification in `docs/SCRIPT_INVENTORY.md` (this cleanup). Highlights:
- `scripts/run_fair_all.sh` — **[CANONICAL]** master runner of the fair protocol.
- `scripts/run_canonical_lung.sh`, `run_canonical_ier.sh`, `run_canonical_esca_hier.sh`,
  `run_canonical_esca.sh`, `run_canonical_sota.sh` — **[CANONICAL]** per-model runners.
- `common_evaluator.py` (repo root) and `scripts/audit/common_evaluator.py` — the shared
  patient-level evaluator. **Two copies** — see `duplicates.md`; do not diverge without notice.
- `scripts/*_a1..a4.py`, `agent_*.py` — [LEGACY] old agent scaffolding.
- `.sh` runners ending in `run_part*.sh`, `collect_*.sh` — [LEGACY] one-shot.

## SAFETY RULES (whole-repo)

1. Never `rm -rf`, `git clean -fd`, or extern delete in this repo.
2. Prefer `git mv`, quarantine, `archive/to-keep`, or a `move_manifest` entry over deletion.
3. Never touch `data/` (large, immutable); never touch `results`/checkpoint `.pth` unless a
   canonical script writing to it is running (and then only via the script).
4. **DO NOT mix `splits/TCGA-Lung/` (obsolete 647-slide) with `splits/canonical/TCGA-Lung/.`**
5. Routing-audit v1 numbers are **invalidated** — never quote.
6. Slide-level and patient-level metrics are different quantities; always label which one.

---

*Complement files: `CANONICAL_PROTOCOL.md`, `EXPERIMENT_REGISTRY.md`, `ARTIFACT_REGISTRY.md`,
`REPOSITORY_STATUS.md`, `CURRENT_RESEARCH_STATE.md`, `audit/repository_cleanup/*.`*