# venue_target.md — SOICT 2026

> Stage 3 artifact. Format per `24_VENUE_TARGETING.md`.

## Venue

- **Name:** SOICT 2026 (Symposium on Information and Communication Technology)
- **Proceedings:** Springer CCIS; accepted and presented papers are announced as
  indexed by Scopus, EI Compendex and SpringerLink.
- **Abstract deadline:** 2026-09-09.
- **Full-paper deadline:** 2026-09-16.
- **Page limit:** maximum 12 pages, excluding references.
- **Blind review:** single-blind; author names and affiliations remain in the paper.
- **Format:** Springer LNCS/CCIS, PDF without page numbers.
- **Official source:** https://soict.org/submission/paper-submission/ (verified
  2026-09-02).

## Venue-specific evidence requirements

- Convincing main table (proposed vs baseline vs controls) on at least ONE
  dataset with 5-fold patient-level evaluation.
- A clean mechanism analysis (alignment flip ρ −0.255 → positive) as the
  story backbone — matches the venue's emphasis on empirical/application work.
- Ablation via control arms is expected; full 5-fold on the primary dataset is
  the minimum for a defensible claim.
- Related work must be verified (no fabricated citations).

## Minimum acceptable result (tentative — locked at Stage 9 TRC)

- Mean slide AUROC (5-fold) of φ-router > AHGR baseline, with the
  label-permutation control returning to baseline (i.e., the gain is
  attributable to contribution grounding, not to training the MLP).
- Positive alignment ρ(s_g, δ_g) on held-out groups.
- If the AUROC gain is small (< 0.5 pp) but the alignment + control story is
  clean, the paper is still submittable as a mechanism/analysis paper — this
  is the fallback framing.

## Fallback venue path (if results too weak)

- Lower-tier regional venue or arXiv preprint with the mechanism-analysis
  framing; do NOT overclaim "state-of-the-art".

## Decision (DEC-CGGR-001)

- Selected SOICT 2026 as target: the Medical Image Analysis / Computer Vision
  and trustworthy-AI scope fits a focused empirical mechanism paper.
- Logged in decision_log.md.
