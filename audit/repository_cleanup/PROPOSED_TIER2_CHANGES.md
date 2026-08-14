# PROPOSED_TIER2_CHANGES.md — Tier-2 changes (require user approval)

> TIER 1 (docs/registries/config-labels) was auto-executed during the cleanup. TIER 2 modifies
> real files / source / result layout and **needs your approval before action**. This file is a
> proposal list only. Log any executed change in `move_manifest.csv`.
> Ordering: highest-value first. Nothing here has been executed.

---

## P2-1. Consolidate `common_evaluator.py` (HIGH — low risk)

- **What:** make the `scripts/audit/common_evaluator.py` copy delegate to the root (canonical)
  `common_evaluator.py`, or delete the copy after redirecting its consumers; mark
  `scripts/audit/common_evaluator.py` `[OBSOLETE]`.
- **Why:** the two copies have **diverged** (root = patient-level canonical; scripts/audit copy =
  slide-level, no patient aggregation). Silent discrepancy risk.
- **Verification:** `diff common_evaluator.py scripts/audit/common_evaluator.py | wc -l` (=136
  lines differ); grep consumers of the audit copy.

## P2-2. Re-run IER at `group_aux_gamma = 0.1` (consistency for HIER-vs-IER)
- **What:** IER canonical used `group_aux_gamma: 0.01`; HIER used `0.1`. For a clean ablation,
  re-run IER with `0.1` (or document the γ difference as part of the HIER comparison).
- **Why:** HIER vs IER currently differ in **two** axes (`use_ahgr` **and** aux-γ).
- **Cost:** needs GPU (fair with P2-3). See `configs/canonical/README.md`.

## P2-3. Run the fair baselines on the canonical split (paper-blocking)
- **What:** execute `scripts/run_fair_all.sh` to run the 6 external baselines (current/OURS) on
  `splits/canonical/TCGA-Lung/` with the canonical protocol (100 epochs, seed 42, patient-level eval).
- **Why:** `results/sota_canonical/*` are 30-epoch fold-0 screens only; they are not evidence-level.
- **Cost:** GPU-heavy; needs a confirmed allocation.

## P2-4. Standardize ESCA split placement
- `results/canonical/TCGA-ESCA` uses `splits/TCGA-ESCA/` (non-canonical location). Propose moving
  the ESCA folds to `splits/canonical/TCGA-ESCA/` + checksums, or marking them
  `[SUPPORTIVE]` and leaving in place. Verify ESCA fold checksums first.
- Effect: no scientific change; just bookkeeping.

## P2-5. Quarantine dead/legacy run-scripts (needs approval)
- Candidates: `scripts/run_part*.sh`, `run_multi_backbone_ls.sh`, old `agent_*.py`,
  `run_epsilon_ablation.py` (check). Move to `archive/parse20260808/` rather than delete.

## P2-6. Add data provenance note (`data/PROVENANCE.md` or `docs/DATA.md` section)
- Record encoder (UNI2-h), date, feature-dir hash for each corpus. Reads only publicity.

## P2-7. Verify `.env` / secrets hygiene
- Confirm no secrets or large artifacts were added on the cleanup branch; `.env.example` only.

---

## Go/no-go
Items P2-1, P2-2, P2-3 are the high-value ones. After you approve, I'll execute in order and log
each via `move_manifest.csv`, and report in `REPOSITORY_CLEANUP_REPORT.md`.