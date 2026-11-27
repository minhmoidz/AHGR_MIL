# SOICT 2026 CABV submission — current status (round 5, 2026-09-06)

This is the short, current-state report. Full round-by-round history (rounds 1-4) is in
`IMPLEMENTATION_REPORT.md` and `STATUS.md`; this file states only where things stand now.

## Submission readiness

| Requirement | Status |
|---|---|
| Content outside References fits 12 pages, including Disclosure | **MET** — page 12 ends with the Conclusion and "Disclosure of Interests"; page 13 opens with reference 3 |
| Full test suite | **89/89 pass** (`python3 -m pytest soict_siteconfound/ -q`) |
| PDF free of stale/superseded claims | **MET** — verified via pypdf full-text extraction (not `.tex` grep): 0 occurrences of every previously-flagged stale string, 0 unresolved `??` references |
| Theorem numbering consistent (text vs. tables) | **MET** — `Corollary 1/2/3` and `Proposition 1` consistent everywhere, including a table-generator citation that was previously hardcoded and could drift |
| Author names/affiliations/funding | **NOT MET — genuinely pending.** Placeholder (`Author One`/`Author Two`), TODO-marked in `paper.tex`, blocked on real information from the user, not a technical gap |

## What changed this round (round 5), by requirement

1. **Disclosure moved to page 12.** Fixed via real prose cuts across most sections (Related
   Work, Known-Truth, Registry Audits, Case Study, Reporting/Discussion, Conclusion, all four
   table captions) plus one structural fix: moving Table 2's source position relative to its
   surrounding prose, which changed LaTeX's float scheduling without changing content. One
   float-placement experiment (`[htbp]` on all tables) was tried, made the layout worse, and was
   reverted — logged in the claim-evidence matrix (H5) so it isn't silently re-attempted.

2. **R12 (model provenance) done via read-only audit, no retraining.** MIL-A=HIER, MIL-B=IER;
   one shared Mamba-encoder MIL backbone, differing only in two optional entropy-reweighting
   heads; identical splits/seed (42)/checkpoint-selection rule (joint `val_auc+val_f1`, epoch≥15)
   for both. Full detail, including two disclosed provenance gaps, in
   `revision_v3/MODEL_CARDS.md`; a two-sentence pointer added to `paper.tex` Sect. 7. **Disclosed
   gaps, not hidden:** the UNI2-h encoder checkpoint has no recorded hash/version anywhere in the
   repository (UNKNOWN); the checkpoints' recorded training-time hash of `models/IMM.py` matches
   neither the current file nor the file at the recorded git commit (a real, unresolved
   provenance break, stated plainly). R13 (`train_named_mil.py`) confirmed **not** part of the
   evidence chain for any current claim (the checkpoints came from `Meta_Ours/run_ours.py`
   instead) and is marked **DEFERRED** per this round's explicit authorization.

3. **Table 3 caption/prose fixed.** Removed "so true intervals are at least this wide" and the
   implicit claim that a population/confidence interval is necessarily wider than the plug-in
   envelope. Now states plainly: this is a plug-in identified-region envelope, treats each
   observed cell's empirical accuracy as the population value, has no confidence-coverage
   guarantee, and a finite-sample account "would change these endpoints in a direction this paper
   does not compute, not necessarily widen them."

4. **Default-target wording fixed.** `paper.tex` previously said the diagnostic default target
   puts mass on "every observed site--label combination" — read literally, this description would
   make the certificate's own positivity check impossible, since the mechanism depends on
   including *unobserved* combinations. Verified directly against `bounds_engine.py::q_uniform`
   (Cartesian product of every domain × every declared label, including empirically unobserved
   cells) and corrected. `D0`/`D1` domain-resolution shorthand is now defined at first use
   (Sect. 6.1) and used consistently wherever a restricted/coarser target is discussed.

5. **R14 closed within scope.** `audit_pathorob_metadata.py` used `slide_id` as a `patient_id`
   placeholder (a technical necessity for the shared certificate engine to run at all on metadata
   with no real patient identifier) with no caveat attached. Fixed: a defensive assertion in
   `compact()` that no patient-keyed field can ever be included in the PathoROB report, an
   explicit `"patient_level_checks": "PATIENT_OVERLAP: NOT_ASSESSED..."` note per dataset in the
   output JSON, and matching statements in `paper.tex` Table 2's caption and Sect. 6.2 prose.
   Three new regression tests added. Re-ran the actual PathoROB fetch end to end against the
   pinned commit (`6583cf0...`); numbers unchanged (coverage 1.000 for all balanced designs).

6. **Tracker protection.** `revision_v3/safe_tracker_update.py` is a new, reusable helper:
   validates row count/uniqueness/schema **in memory before touching disk**, backs up the current
   file, writes to a temp file, re-reads and re-validates the temp file, then atomically replaces
   — used for every tracker edit this round. Every row in `issue_tracker.csv` now carries an
   explicit `provenance_note` column stating the file was reconstructed after an earlier
   accidental truncation, and is **not** a verbatim recovery of the original content (see item 7).

7. **A prior mistake, disclosed.** Earlier this session, a read-modify-write script bug truncated
   `issue_tracker.csv` to its header row, destroying all 23 rows of R01-R23 history. The file was
   untracked by git and could not be recovered from version control. It was reconstructed from
   the master plan's original R01-R23 definitions plus the implementation reports' own narrative,
   validated via round-trip read-back — **explicitly labeled as a reconstruction, not a recovery**,
   both in the tracker's own `provenance_note` column and in `IMPLEMENTATION_REPORT.md`'s
   "ROUND 4b" section, which has the full account.

## Deliverables in this handover

- `manuscript/paper.pdf`, `manuscript/paper.tex` — 12-page body (Disclosure included), compiles
  clean (0 errors).
- `revision_v3/MODEL_CARDS.md` — new, closes R12.
- `revision_v3/issue_tracker.csv` — reconstructed and protected; 23/23 rows, `provenance_note`
  column added; `revision_v3/safe_tracker_update.py` is the new safe-edit helper.
- `manuscript/claim_evidence_matrix.md` — updated with this round's fixes (B12, E22, D7-R14, H5).
- This file (`CURRENT_STATUS.md`) plus `IMPLEMENTATION_REPORT.md` (full history, rounds 1-4b-5)
  and `STATUS.md` for anyone wanting the round-by-round narrative.

## Outstanding (genuinely open, not deferred by omission)

- Author names, affiliations, ORCIDs, funding statement — blocked on the user.
- R12's two disclosed provenance gaps (UNI2-h encoder hash; `IMM.py` source-hash mismatch) are
  not resolvable without retraining or recovering an untracked working-tree snapshot, both out of
  this round's scope.
- R11: the 47 Patho-Bench `JOINABLE_CANDIDATE_UNVERIFIED` tasks remain candidates, not verified
  (CPTAC's own site-coding scheme was not located).
- R12/R13-adjacent: `train_named_mil.py` itself remains unfixed; if a future round uses its output
  as evidence, R13 must be reopened first.
