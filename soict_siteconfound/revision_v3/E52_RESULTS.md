# E5.2 — Patho-Bench breadth audit (real network fetch, full-file value check)

**Status: done this pass, real network fetch succeeded — supersedes the "0/95, local-clone-required"
framing.** Script: `revision_v3/e52_pathobench_audit.py`. Output:
`results/revision_v3/pathobench_audit_v2.csv`; raw cached files (small TSV/YAML metadata only,
~5MB total) under `results/revision_v3/pathobench_cache/`.

## What changed vs. the pre-existing `audit_pathobench_readiness.py` (R11)

- **No local clone needed.** `curl` is broken in this environment (a library symbol-lookup
  error), but `urllib.request` over HTTPS to `huggingface.co` works (confirmed: HTTP 200). Used
  the HF dataset API to enumerate the full file tree (607 entries) and downloaded all 95 tasks'
  `config.yaml` + `k=all.tsv` files directly — no `--repo-root` local checkout required.
- **Full file, not `head(5)`.** Every task's complete split file was read and its actual column
  *values* inspected (uniqueness, TCGA-barcode pattern match rate), not just column names.
- **Real 4-state classification** (plan's required scheme), computed from actual data:

| Status | Count | Basis |
|---|---:|---|
| `EXPLICIT_FIELD` | 0 | No task's released file has a column literally naming a domain/site/scanner field with real values. |
| `DERIVABLE_ID` (verified) | 0 | No task's `sample_col` values matched the TCGA barcode pattern (`TCGA-XX-...`, where the 2nd field is the officially documented TSS code) at a >=95% rate. |
| `JOINABLE_PUBLIC_METADATA_CANDIDATE_UNVERIFIED` | 47 | Task directory name suggests a known public cohort (CPTAC, PANDA, BRACS, TCGA-named subsets) where an EXTERNAL join *might* exist, but this pass did not verify one. |
| `UNRESOLVED_WITHIN_AUDIT_SCOPE` | 48 | No provenance signal found in the released file, and no recognized public-cohort name hint. |

## What the "candidate" cases actually look like, checked by hand this pass

- **CPTAC tasks** (e.g. `cptac_coad/*`, 44 of the 47 candidates): `sample_col=case_id`, values
  like `01CO015`, `11CO010`, `05CO053` — NOT TCGA barcodes (this is CPTAC's own case-numbering
  scheme, unrelated to the TCGA TSS field). The two-letter/two-digit prefix *may* encode a CPTAC
  contributing-site code in CPTAC's own public documentation, analogous to TCGA's TSS field, but
  this session did not locate and verify that mapping — so this remains an **unverified
  candidate**, not a confirmed `DERIVABLE_ID`, consistent with the plan's explicit warning not to
  assume a join exists without checking keys.
- **PANDA** (`panda/isup_grade`): `sample_col=slide_id`, values are opaque hex hashes
  (`0005f7aaab2800f6170c399693a96917`) with **no visible provenance encoding** in the released
  file itself — confirms the plan's own note that PANDA's two-source structure requires an
  *external* join to the original PANDA study's released IDs, which is not present in this
  Patho-Bench split file. Still a plausible target for future work (PANDA is a genuine two-source
  study), but not resolved this pass.
- **BRACS** (`bracs/slidelevel_{coarse,fine}`): `sample_col=slide_id`, values are simple
  sequential IDs (`BRACS_280`, `BRACS_281`) with no provenance encoding at all.

## Reading this honestly against the plan's targets

- The plan's Sect. E5.2 wanted "3-5 registries/natural designs outside local TCGA... including at
  least one classification task not simply concatenating cancer-project labels." This audit did
  **not** find a verified, join-ready external registry within this session's time budget — the
  47 "candidates" are exactly that, candidates, and confirming even one (most plausibly CPTAC's
  site-coding scheme, since it is the most TCGA-like in structure) would require locating and
  reading CPTAC's own metadata/documentation, not done this pass.
- This is reported as the **real number achieved** (0 verified derivable/explicit, 47 unverified
  candidates, 48 unresolved), not padded to meet the plan's numeric target. Per the plan's own
  instruction: "Nếu không đủ, báo số thực và giữ limitation; không biến mục tiêu số lượng thành
  điều kiện bịa evidence."
- This audit is a genuine improvement in kind over the pre-existing one: it is based on the
  actual released files (fetched live, all 95 of them, in full) rather than an assumption that
  they were inaccessible, and every classification is traceable to a specific column/value check
  recorded in `pathobench_audit_v2.csv`, not a column-name allowlist.

## Not done this pass

- Locating and verifying CPTAC's contributing-site coding documentation (would potentially move
  44 CPTAC tasks from "candidate" to a verified state — the single highest-value next step here).
- PANDA external-ID join (would require matching Patho-Bench's opaque slide hashes against the
  original PANDA study's release, e.g. via image content hash or organizer-provided key, neither
  attempted here).
- No classification-task purity/omega computation was run on any task (that requires committing
  to a specific verified domain mapping first, which none of the 95 tasks reached this pass).
