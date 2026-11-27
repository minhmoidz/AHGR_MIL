# Round 4 — reproduction commands actually run this session, with results

All commands run from `/mnt/data/minhtt/Gmmamba_ours` unless noted. No canonical
splits/checkpoints/predictions/paper ATC were modified; all new artifacts are under
`soict_siteconfound/results/revision_v3/`.

## 1. Full test suite (86/86)

```
$ python3 -m pytest soict_siteconfound/ -q
........................................................................ [ 83%]
..............                                                           [100%]
86 passed in 10.47s
```

## 2. Staged smoke reproduction (W7 runner, all stages)

```
$ ./soict_siteconfound/run_pipeline_v3.sh --mode smoke --stage all
=== stage: metadata (smoke) ===
...pytest test_siteconfound.py -q -> pass
=== stage: bounds (smoke) ===
...pytest test_bounds_engine.py -q -> pass
=== stage: inference (smoke) ===
...pytest test_inference_engine.py -q -> pass
=== stage: tables (smoke) ===
smoke mode: build_tables.py requires full-mode artifacts; import check only -> OK
=== stage: cli_e2e (smoke, same in both modes) ===
...pytest test_cabv_cli.py -q -> pass
cli_e2e OK: {'schema_version': 'cabv-3.0', 'declared_target_source': ...}
=== run_pipeline_v3.sh: stage 'all' completed in mode 'smoke' ===
```
Exit code 0, wall time < 1 minute.

## 3. Full-mode inference recompute (W4, the ~3-5 minute run behind Round 4 item 2/3)

```
$ python soict_siteconfound/revision_v3/w4_inference_recompute.py
...
empirical_type1_rate = 0.06625
ci_contains_zero_rate = 0.9325   (nominal 0.95, shortfall ~0.0175)
calibrated = False
verdict: EXPLORATORY percentile-bootstrap intervals only; Type-I rate elevated
  (+32% relative to nominal) AND own coverage falls short of nominal by 0.0175;
  no p-value or Holm-adjusted p-value is reported for any outcome.
```
Wrote: `results/revision_v3/inference_gap_recompute.csv`,
`results/revision_v3/inference_gap_recompute_secondary.csv`,
`results/revision_v3/null_calibration.json`.

## 4. Monte Carlo SE re-aggregation (E5.1, seed-first)

```
$ python soict_siteconfound/revision_v3/e51_recompute_monte_carlo_se.py
mean pairwise correlation among grid cells at fixed seed (rho=0.5): 0.62
seed-first SE / old (cell-pooled) SE ratio range: 1.2x - 2.5x
```
Wrote: `results/revision_v3/simulation_v3/monte_carlo_se_final_seed_first_CORRECTED.csv`.

## 5. Table regeneration

```
$ python soict_siteconfound/build_tables.py
(regenerated manuscript/tables/tab_simulation.tex, tab_certificate.tex,
 tab_consequence.tex, tab_inference.tex from results/revision_v3/*.csv)
```
Verified column names match `inference_engine.py`/`w4_inference_recompute.py`'s renamed
`exploratory_percentile_bootstrap_ci95_low/high` fields (a stale-reference bug this round
found and fixed — see IMPLEMENTATION_REPORT.md Round 4 item 4-6).

## 6. Manuscript compile

```
$ cd soict_siteconfound/manuscript && /opt/anaconda3/bin/tectonic paper.tex
note: Writing `paper.pdf` (140.41 KiB)
(only underfull/overfull hbox/vbox warnings; 0 errors)
```

## 7. PDF verification (full extracted text, not just .tex grep)

```
$ python3 -c "from pypdf import PdfReader; ..."
total pages: 17
page-by-page headers checked -> body pages 1-15, references pages 16-17
stale-string counts (0.436, 94.3%, 94%, Holm-corrected, earlier draft,
  earlier pass, nuisance subspace, 0/95, CABV-ready): all 0
unresolved '??' reference count: 0
```

## 8. Registry-prediction consistency counterexamples (new this round)

```
$ python3 -m pytest soict_siteconfound/test_cabv_cli.py -k "registry_prediction_join or preserves_zero_padded" -v
test_registry_prediction_join_accepts_multislide_patient_registry PASSED
test_registry_prediction_join_rejects_internally_inconsistent_multislide_registry PASSED
test_registry_prediction_join_rejects_swapped_domains_same_vocabulary PASSED
test_load_registry_preserves_zero_padded_tss_codes PASSED
test_load_predictions_preserves_zero_padded_domain_codes PASSED
```

## 9. Pinned-fetch commit verification (lightweight, no full clone)

```
$ git ls-remote https://github.com/Kinajus/DANTA-MIL d3cf44df27937e6581c574337142f3e8e40a82f9
d3cf44df27937e6581c574337142f3e8e40a82f9	<ref>   # confirmed reachable

$ git ls-remote <PathoROB remote> 6583cf0b0d902c8cc032308262fa3a3befdc0687   # confirmed reachable
$ curl -s https://huggingface.co/api/.../commits/60fde3a9138b2fb27a163ed6f3e2cf0ef7e8f387  # confirmed exists
```
All three pinned commits confirmed to exist and, at verification time, to be the current `main`
HEAD of their respective remotes. The scripts' full `git clone` + checkout path was NOT executed
end-to-end this session (network egress for a full clone was not attempted); only commit
reachability was confirmed. This is recorded as a residual item, not claimed as done.

## Not re-run this session (unchanged from Round 3, no code touched this round)

- `w1_domain_resolution_audit.py`, `w2_predictor_bounds_recompute.py`,
  `w2_target_sensitivity_recompute.py`, `e52_pathobench_audit.py` — outputs consumed as-is by the
  manuscript rewrite; no logic in these files changed in Round 4.

---

# Round 4b — end-to-end submission-candidate pass (2026-09-06, same day, continued session)

Supersedes item 9 above: all three fetch scripts were subsequently actually executed end-to-end,
not just commit-checked. Body page count went from 15 to 12. See `IMPLEMENTATION_REPORT.md`'s
Round 4b sections and `STATUS.md` for the full narrative; commands below are what was actually run.

## 10. Manuscript trim to 12 body pages + semantic fixes

```
$ cd soict_siteconfound/manuscript && /opt/anaconda3/bin/tectonic paper.tex
note: Writing `paper.pdf` (136.32 KiB)   # 0 errors
$ python3 -c "from pypdf import PdfReader; ..."
total pages: 15
page-by-page check: pages 1-12 = body (Introduction..Conclusion), page 13 = one-line
  "Disclosure of Interests" + start of References, pages 13(cont.)-15 = references
stale-string counts (0.436, 94.3%, 94%, Holm-corrected, earlier draft, earlier pass,
  nuisance subspace, 0/95, CABV-ready, Proposition 2): all 0
unresolved '??' reference count: 0
```
Fixed en route: a real code/manuscript mismatch (paper.tex named only schema `cabv-2.0` and
claimed CABV "never reads model outputs" unqualified; the actual CLI has a second `cabv-3.0`
envelope with an optional model-dependent `prediction_evaluation` stage) — paper.tex §4 rewritten
to state both schemas and the stage split; a stale hardcoded `Prop.~2` LaTeX citation inside
`build_tables.py::table_consequence` was replaced with a real `\ref{prop:site-only}` so table text
tracks theorem renumbering automatically; an "assumption-free" overclaim about Corollary 3's
generic envelope (which Sect. 3 itself states requires an achievable-range assumption) was
corrected in §8. Two real citations were verified via web search then added to `references.bib`:
`imbensmanski2004` (Econometrica 72(6):1845-1857, 2004) and `polo2024weak` (NeurIPS 2024,
arXiv:2312.04601).

## 11. Table 1 rebuilt from the corrected E5.1 artifact as the primary result

```
$ python soict_siteconfound/build_tables.py
=== tab_simulation ===
0.00 & 0.012 $\pm$ 0.001 & 0.012 $\pm$ 0.001 (point) & 1.00 & 0.000 \\
0.25 & 0.047 $\pm$ 0.002 & 0.011 $\pm$ 0.001 (point) & 1.00 & 0.000 \\
0.50 & 0.149 $\pm$ 0.002 & 0.010 $\pm$ 0.001 (point) & 1.00 & 0.000 \\
0.75 & 0.278 $\pm$ 0.002 & 0.011 $\pm$ 0.001 (point) & 1.00 & 0.000 \\
1.00 & 0.478 $\pm$ 0.001 & 0.228 $\pm$ 0.001 (midpoint) & 0.00 & 0.500 \\
=== legacy/tab_simulation_legacy_4500config (artifact only, not \rawinput by paper.tex) ===
(the original 4,500-configuration sweep -- 5 rows, reported/target/gap/coverage columns)
```

## 12. W7: three fetch scripts actually executed end-to-end (not just commit-reachability)

```
$ timeout 180 bash soict_siteconfound/fetch_danta_splits.sh /tmp/soict_danta_e2e_check
DANTA-MIL pinned at d3cf44df27937e6581c574337142f3e8e40a82f9 (matches manuscript citation).
... n_matched_to_frozen_local_registry: 946 ...
... fold test_seen_site_fraction: 0.9947 / 0.9737 / 0.9840 / 0.9788 / 0.9841 ...
(matches paper.tex Sect. 6.2's "97.4-99.5%" claim exactly)

$ timeout 300 bash soict_siteconfound/fetch_pathorob_metadata.sh /tmp/soict_pathorob_e2e_check
PathoROB pinned at 6583cf0b0d902c8cc032308262fa3a3befdc0687 (matches manuscript citation).
... all 94 TCGA 2x2 quartets + balanced Camelyon + Tolkach ESCA: positivity_coverage: 1.0 ...
(matches Table 2 exactly)

$ python3 -c "import urllib.request,json; print(json.load(urllib.request.urlopen(
    'https://huggingface.co/api/datasets/MahmoodLab/Patho-Bench'))['sha'])"
60fde3a9138b2fb27a163ed6f3e2cf0ef7e8f387   # confirmed still current HEAD of `main`

$ timeout 400 python3 soict_siteconfound/revision_v3/e52_pathobench_audit.py
downloaded 95/95 tasks
=== Status counts (real network fetch + full-file value check) ===
UNRESOLVED_WITHIN_AUDIT_SCOPE                    48
JOINABLE_PUBLIC_METADATA_CANDIDATE_UNVERIFIED    47
(exact match to paper.tex Sect. 6.3 and the previously-generated results/revision_v3/pathobench_audit_v2.csv)
```
All three fetches are now genuinely verified end-to-end, closing the round-4 residual noted in
item 9 above.

## 13. `run_pipeline_v3.sh` extended: `simulation` stage, `--full-out-dir`, real tables smoke check

```
$ timeout 90 bash soict_siteconfound/run_pipeline_v3.sh --mode smoke --stage all
=== stage: metadata (smoke) ===       23 passed in 1.25s
=== stage: bounds (smoke) ===         30 passed in 0.47s
=== stage: simulation (smoke) ===     (import-only check, both modules import cleanly)
=== stage: inference (smoke) ===      11 passed in 1.43s
=== stage: tables (smoke) ===         tables smoke check OK: table_registry() reproduces
                                       Lung n=1043/946/68, coverage 0.500
=== stage: cli_e2e (smoke) ===        22 passed in 6.75s; cli_e2e OK
=== run_pipeline_v3.sh: stage 'all' completed in mode 'smoke' ===

$ timeout 60 bash soict_siteconfound/run_pipeline_v3.sh --mode full --stage metadata
... wrote 78 local-input hashes to soict_siteconfound/results/revision_v3/full_repro_run/local_input_hashes.json
=== run_pipeline_v3.sh: stage 'metadata' completed in mode 'full' ===
```
The `tables` smoke check now asserts real expected values (not a bare import); a `simulation`
stage now explicitly names and (in full mode) runs the E5.1/E5.2 steps that were previously
un-named in the runner; full-mode metadata regeneration now also writes a SHA-256 hash manifest of
the exact local files it read, so a re-run with different local inputs is visible rather than
silent (the metadata JSON outputs are still regenerated in place at their default paths, which is
correct and safe since they are deterministic functions of the frozen, unmodified canonical
splits — not an "overwrite risk").

## 14. Final full test suite + full stale/reference re-check

```
$ python3 -m pytest soict_siteconfound/ -q
86 passed in 8.56s

$ python3 -c "from pypdf import PdfReader; ..."   # after every edit in this section
total pages: 15; body pages 1-12; ?? count: 0; all stale strings: 0
```

## 15. A self-inflicted incident and its recovery (disclosed in full)

While updating `issue_tracker.csv` via a Python read-modify-write script, a bug in that script
(`open(path, "w")` executed before the new row data was validated) truncated the file to its
header row only, destroying all 23 rows of R01-R23 history. The file was untracked by git, so it
could not be recovered from version control. It was reconstructed from three still-intact sources
(`SOICT2026_MASTER_IMPLEMENTATION_PLAN.md`'s original R01-R23 definitions,
`IMPLEMENTATION_REPORT.md`'s round-by-round narrative, and `STATUS.md`'s summaries), verified via
a round-trip read-back (23 rows, correct `id` values) before being treated as final. See
`IMPLEMENTATION_REPORT.md`'s "ROUND 4b — a self-inflicted data-loss incident" section for the full
account, including which rows' original exact wording could not be recovered verbatim and were
instead given a more conservative status note.
