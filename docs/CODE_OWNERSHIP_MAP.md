# docs/CODE_OWNERSHIP_MAP.md — Who owns what (module → origin → modification)

> Helps decide what is "our" code vs vendored, and where canonical code lives vs its forks.
> **Do not edit vendored code unless absolutely required; if required, note it below.**

---

## Our canonical tree

| module | status | notes |
|---|---|---|
| `Meta_Ours/` | **[CANONICAL][ACTIVE]** | our HIER + baseline training/eval logic. Entry points `run_ours.py`, `predict_candidate_e_fold.py`, `core_ours.py` (IERPatch→AHGR→CSS→Classifier). Reference commit `6779549`. |
| `common_evaluator.py` (root) | **[ACTIVE]** | the shared patient/slide evaluator; **two copies** exist (see `audit/repository_cleanup/duplicates.md`) |
| `scripts/run_fair_all.sh`, `scripts/run_canonical_*.sh` | **[ACTIVE]** | fair-protocol runners |
| `candidate/a_*` (scripts) | **[LEGACY]** | unused agent scaffolding |
| `diagnostics/scripts/run_routing_audit_v3*.py` | **[ACTIVE]** | routing oracle engine (v3, corrected) |

## Vendored / external (do not own, do not rewrite)

| module | origin / upstream | what we link to |
|---|---|---|
| `GMMamba/GMMamba/` | GMMamba (github repo) | `models/IMM.py`, `models/CSS.py` consumed by canonical pipeline; `datasets/pre_input_data.py` used in preprocessing |
| `MambaMIL/MambaMIL/` | MambaMIL / mamba-ssm 2.2.2 | `mamba_ssm/`, `BiMamba` module (MAMBA_BACKEND=native) |
| `ACMIL/` | paper repo | baseline model (fold-0 screen) |
| `IBMIL/` | paper repo | baseline |
| `TransMIL/` | paper repo | baseline |
| `dsmil-wsi/` | DS-MIL gitlink (nested, unregistered) | DSMIL engine |

## Duplicates / copies

| path A | path B | status |
|---|---|---|
| `common_evaluator.py` (root) | `scripts/audit/common_evaluator.py` | identical? → checked in `audit/repository_cleanup/duplicates.md`; keep synced or redirect |

## Rules

1. Never commit new files under `GMMamba/`, `MambaMIL/`, `ACMIL/`, `IBMIL/`, `TransMIL/`,
   `dsmil-wsi/` — they are vendored or git-ignored; the tracked subset is immutable-upstream.
2. If you change `Meta_Ours/`, update `PROJECT_MAP.md`, `ARTIFACT_REGISTRY.md` and this file.
3. Any alias/import of a vendored module must stay inside `Meta_Ours/` (or a `support/` dir) and
   be declared here.