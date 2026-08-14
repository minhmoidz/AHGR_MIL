# configs/canonical/ — Pinned canonical configs

These are **verbatim copies** of the config files actually used by the canonical runs
(`results/canonical/TCGA-*/<model>_seed42_fold*/config.yaml`), captured during the 2026-08-08
repository cleanup. The per-run `config.yaml` under `results/canonical/**` remains the source of
truth (it records `output_dir`, absolute feature paths, etc.); these copies are for quick
inspection / diffing.

| file | source | notes |
|---|---|---|
| `hier_tcga-lung.yaml` | `results/canonical/TCGA-Lung/hier_seed42_fold0/config.yaml` | HIER canonical (fold0) |
| `ier_tcga-lung.yaml` | `results/canonical/TCGA-Lung/ier_seed42_fold0/config.yaml` | IER canonical (fold0) |

## Known cross-config differences (as of this cleanup)

| key | HIER | IER | note |
|---|---|---|---|
| `use_ahgr` | true | false | the differentiator |
| `group_aux_gamma` | **0.1** | **0.01** | ⚠ HIER uses 0.1, IER uses 0.01 (see below) |
| `ahgr_identity` | false | false | true only for hier_identity control |

## ⚠ Discrepancy note (group_aux_gamma)

- HIER canonical: `group_aux_gamma = 0.1`; IER canonical: `group_aux_gamma = 0.01`.
- The argparse default in `Meta_Ours/run_ours.py` for `--group_aux_gamma` is `0.1`. So IER runs
  explicitly set `0.01` (command-line override), while HIER used the default.
- Implication: HIER vs IER differ in *two* ways (`use_ahgr` on/off **and** aux-gamma 0.1 vs 0.01).
  For a clean HIER-vs-IER ablation you should re-run IER at `group_aux_gamma=0.1`, or document that
  the gamma difference is part of the current comparison. See `PROPOSED_TIER2_CHANGES.md`.
- This is exactly the class of "config-file vs argparse-default" divergence that
  `CANONICAL_PROTOCOL.md §2` says to record — the executed `config.yaml` is always the truth.

## Validation

Hashes of these files are included in `audit/repository_cleanup/checksums_before.txt` /
`checksums_after.txt` (compare identical to the source under `results/canonical/...`).