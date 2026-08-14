# audit/repository_cleanup/duplicates.md — Duplicate / Near-duplicate File Analysis

> Generated 2026-08-08 during the repository standardization. Goal: catalogue same-name or same-log
> files that exist in multiple locations, decide which is canonical, and avoid drift.

---

## 1. `common_evaluator.py` — **DUPLICATE WITH DIVERGENCE (action needed)**

| path | md5 | verdict |
|---|---|---|
| `common_evaluator.py` (root) | `c5c60a928c9f100b2424bafa7d8a3c1b` | **[CANONICAL]** — patient-level aggregation, `--split_csv`, named schema; used by fair protocol. |
| `scripts/audit/common_evaluator.py` | `c056bc900f55fd7c70c5cd7aad080598` | **[OLDER fork]** — slide-level ONLY, no patient aggregation (no `patient_id`/`split_csv`), 136-line diff, documented for ESCA fold runner. |

**Risk:** scripts/audit users get slide-level AUC silently deviating from canonical patient-level
protocol (`CANONICAL_PROTOCOL.md §4`).

**Decision:** Keep **root `common_evaluator.py`** as the single evaluator. Mark
`scripts/audit/common_evaluator.py` `[OBSOLETE]` (leave in place but read only); redirect audit
scripts to import the root one. If scripts/audit is used by alive runs, point them at root path.

## 2. Legacy script name collisions (older stages)

- `scripts/audit/` contains tens of `*_a1..a4.py` / `run_*.sh` one-shot audit scripts — most are
  unmaintained duplicates of `diagnostics/scripts/*`. Flagged `[LEGACY]`, no action beyond
  `REPOSITORY_STATUS`.

## 3. result dir name pairs (fold-0 screens vs canonical)

- `results/sota_canonical/*` vs `results/canonical/TCGA-Lung/*` — same model names, different
  protocols (30-ep screen vs 100-ep canonical). Not "duplicates" but confusingly named.
  **Mitigation:** `ARTIFACT_REGISTRY.md §3` labels; `sota_canonical` stays `[OBSOLETE screen].`

## 4. ROUTING v1/v2/v3 outputs

- `diagnostics/routing_oracle_audit/`, `_audit_v2/`, `_audit_v3/` — three generations of the same
  study. v3 is canonical; v1 invalidated, v2 interim. **Keep all three** (provenance) but status-mark.

---

## Rules

1. When creating a file that already exists in another directory, copy + delete the old one (or
   import) instead of a third copy.
2. Duplicate analysis re-runnable: `md5sum common_evaluator.py scripts/audit/common_evaluator.py`.