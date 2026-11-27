# Reproduction log — revision v5

All commands ran from `/mnt/data/minhtt/Gmmamba_ours` on 2026-09-08/09. No canonical dataset, split, feature cache, checkpoint, or historical prediction artifact was overwritten.

| Step | Command or artifact | Result |
|---|---|---|
| Baseline | `python3 -m pytest soict_siteconfound/ -q` | 120 passed, about 10 s. |
| E8 smoke | `python3 -m soict_siteconfound.revision_v5.run_e8_multimask --output-dir .../e8_smoke --smoke` | 1.56 s; supported all-family enumeration. |
| E8 final | fixed 61 chunk invocations of `run_e8_multimask.py`, followed by `aggregate_e8_chunks.py` | `e8_final_verified/aggregate_manifest.json`: 427 masks, 1,127,280 trajectory rows, status `COMPLETE_ENUMERATION`. |
| Runner regression | `bash run_pipeline_v3.sh --mode full --stage revision_v4 --revision-v4-out-dir /mnt/.../results/revision_v5/runner_absolute_path_repro` then `SOICT_E6_RESULTS_DIR=/mnt/.../runner_absolute_path_repro python3 build_tables.py` | fresh E6/E7/E8 artifacts and masking table built through absolute path. |
| Phikon smoke | `extract_phikon_features.py --n-samples 32 --batch-size 8` | 11.85 s wall; 2.044 s inference; 15.66 patches/s; CPU; IDs/labels/centers validated. |
| Phikon full | 88 non-overlapping `extract_phikon_features.py --run-label chunk` invocations, then `validate_phikon_chunks.py` | 22,402 rows, contiguous explicit IDs, 768 features; checkpoint SHA-256 `d01642bf...cfa68`. |
| Phikon external | `run_phikon_external.py --chunks-dir .../chunks --output-dir .../final_verified` | train-only head; 5,459 frozen reference predictions; manifest SHA-256 `8d8a4d...8122e`. |
| Phikon fresh-output reproduction | same command with `--output-dir .../final_repro_20260911` | all scientific outputs (`metrics.csv`, cell performance, masking diagnostics, and reference parquet) are byte-identical to `final_verified`; this is cached-feature reproduction, not a second image-extraction run. |
| Final PDF | `tectonic --keep-logs --outdir /tmp/cabv_upgrade_pdf2 paper.tex`, then pypdf and rendered page contact sheet | 15 total pages; body plus Disclosure ends on page 12; References start page 13; no `??` references; SHA-256 `495b44c2c2a77e25844f0611cd5ba200241602da1560267bd66244421849214f`. |

The Phikon extraction is a fresh image-to-feature CPU run. The v4 runner regression is explicitly a cached ResNet-feature reproduction. Final source/PDF and principal result hashes are recorded in `FINAL_ARTIFACT_SHA256SUMS.txt`.
