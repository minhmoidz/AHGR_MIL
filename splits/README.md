# splits/ — Dataset split files

> **ALWAYS read `splits/canonical/TCGA-Lung/README.md` first.** The canonical split is frozen and
> is the only corpus for main claims. Everything else here is legacy/other-corpus; do not build new
> experiments on the non-canonical Lung split.

## Canonical (use this)

| path | corpus | status |
|---|---|---|
| `splits/canonical/TCGA-Lung/` | TCGA-Lung (1043 slides / 946 patients, patient-stratified, folds 0–4; `CHECKSUMS.md5`) | **[CANONICAL]** frozen 2026-07-30 |

## Other corpora (secondary / legacy)

| path | use | status |
|---|---|---|
| `splits/TCGA-ESCA/` | ESCA (used by `results/canonical/TCGA-ESCA`), folds 0–4 | **[SUPPORTIVE]** for ESCA only |
| `splits/TCGA-ESCA-152/`, `splits/TCGA-ESCA-ResNet18/` | alternate ESCA partitions (RN18 feature lineage) | **[LEGACY]** |
| `splits/TCGA-Lung/` (old) | 647-slide *filtered* corpus | **[OBSOLETE]** — see big warning |
| `splits/TCGA-BRCA/`, `splits/TCGA-RCC_Sample/` | other lineages (RCC used by candidate-e) | **[LEGACY]** |

## ⚠ Big warning: the 647-slide split

`splits/TCGA-Lung/` was built by dropping patients **correlated with labels**
(242 class-0 vs 84 class-1), pushing prevalence 49% → 61%. AUCs on it (~0.97–0.98) are **not
comparable** to canonical results. Anything trained on it is **[LEGACY]/[QUARANTINE]** and may not
be quoted. Its cached runs live under `results/_quarantine_20260807/`.

## Rule

Mention in the canonical split README notes: every runner must reference exactly one split dir via
an env/arg (`--split_csv`), never hardcode; label_smoothing 0.0; patient-level metrics first.
See `CANONICAL_PROTOCOL.md`.