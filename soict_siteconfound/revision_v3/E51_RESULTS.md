# E5.1 — known-truth simulation: pooled vs. cell-standardized vs. CABV envelope vs. oracle

**Status: FINAL for this pass, Monte Carlo SE corrected (round 3).** Simulation itself
(`runs_final.csv`, n_seeds=50) is unchanged from the round-2 final run; this round fixes how its
uncertainty is SUMMARIZED, purely by re-aggregating the same CSV (no retraining — confirmed the
same rows are used, `revision_v3/e51_recompute_monte_carlo_se.py`).

## Round-3 fix: Monte Carlo SE was computed over correlated, not independent, replicates

The round-2 SE formula combined the 9 `(biology_strength, site_strength)` grid cells at a fixed
seed as if they were independent draws. They are not: `run_one` calls
`np.random.default_rng(seed)` fresh for every grid cell, so at a **fixed seed** the early random
draws (site-label assignment, base noise) are highly correlated across the 9 grid points before
the strength multipliers are applied. **Measured directly on the data**: the mean pairwise
correlation between grid cells at the same seed is **0.62** (some pairs above 0.99) — nowhere
close to independent. Treating them as independent understated the SE by roughly 1.2x-2.5x
(verified below).

**Fix** (`e51_recompute_monte_carlo_se.py`, reviewer-specified): for each `rho`, first average the
outcome **across the 9 grid cells within each seed** (giving 50 seed-level means — different seed
*values* do start independent RNG streams, so these 50 numbers are the genuine i.i.d. replicate
unit), then `SE = SD(seed-level means, ddof=1) / sqrt(50)`.

| rho | Pooled error (old SE) | Pooled error (corrected SE) | SE ratio (new/old) |
|---:|---:|---:|---:|
| 0.00 | 0.0121 (0.0004) | 0.0121 (0.0009) | 2.12x |
| 0.25 | 0.0472 (0.0008) | 0.0472 (0.0020) | 2.44x |
| 0.50 | 0.1492 (0.0007) | 0.1492 (0.0017) | 2.44x |
| 0.75 | 0.2776 (0.0007) | 0.2776 (0.0018) | 2.48x |
| 1.00 | 0.4780 (0.0005) | 0.4780 (0.0006) | 1.20x |

The point estimates (means) are unchanged — only the uncertainty around them was corrected. The
core finding survives the correction: the corrected SEs are still small relative to the effect
sizes (e.g., at rho=0.25, pooled error 0.047±0.002 vs. estimator error 0.011±0.0007 — clearly
distinguishable even under the larger, correct SE).

## Round-3 fix: point-estimator error and midpoint-heuristic error, reported as separate statistics

Previously, one "estimator error" column silently used the true point estimate when support was
complete and the envelope midpoint heuristic when it was not, relying on a reader to notice
`fraction_exact` to know which was which. Now reported as two explicitly separate rows/columns:

| rho | Fraction exact | Point error (support complete) | Midpoint-heuristic error (support incomplete) |
|---:|---:|---:|---:|
| 0.00 | 1.00 | 0.0121 (SE 0.0008, n=50 seeds) | n/a (0 replicates incomplete) |
| 0.25 | 1.00 | 0.0105 (SE 0.0007, n=50 seeds) | n/a |
| 0.50 | 1.00 | 0.0098 (SE 0.0006, n=50 seeds) | n/a |
| 0.75 | 1.00 | 0.0114 (SE 0.0009, n=50 seeds) | n/a |
| 1.00 | 0.00 | n/a (0 replicates complete) | 0.2285 (SE 0.0005, n=50 seeds) |

At this grid, every replicate at a given `rho` happens to be uniformly exact or uniformly
incomplete (support completeness is essentially determined by `rho` alone at this grid density),
so the separation does not change any number here, but it removes the previous implicit reliance
on `fraction_exact` to interpret the "estimator error" column, and would matter at a finer `rho`
grid where both regimes co-occur within one `rho` value.

## Result (unchanged point estimates, corrected uncertainty) — see full detail in the tables above

The headline finding is unchanged and remains supported under the corrected uncertainty: while
support is complete (`rho<=0.75`), the point estimator's error is flat at `0.010-0.012` regardless
of confounding strength, clearly distinguishable (even under the larger, correct SEs) from the
pooled estimator's error, which grows monotonically to `0.278`. At `rho=1` (matching the real
lung/kidney registries' structure), support fails exactly as theory predicts (8/16 cells missing
every replicate, envelope width exactly `0.500`) and the estimator reports a midpoint-heuristic
summary with its own, separately-tracked uncertainty.

## "Exact ties" mechanism (unchanged from the previous pass, still correct)

At low `biology_strength` (`=0.25`), the logistic model frequently learns no usable signal and
collapses to a degenerate rule; on the label-balanced oracle target this produces **exactly**
`0.500` accuracy for both the point estimate and the oracle — a genuine structural tie, verified
by inspecting raw per-replicate values, not an approximation or a bug. This is why
`envelope_containment` at `rho=0.5`/`0.75` is small but not always exactly `0`.

## What this does not establish

- The generator's confounding structure (`rho`) is synthetic; it illustrates the identification-
  vs-bias tradeoff the theory describes, not a claim about the real TCGA registries' actual
  generative mechanism.
- No IPW estimator variant was implemented (the plan lists it as optional).
- Not yet incorporated into the manuscript's simulation section (Table 1 still describes only the
  original `results/simulation/` pipeline) — folded into the manuscript rewrite in this same pass
  (see `manuscript/paper.tex` Sect. 6 and `claim_evidence_matrix.md`).
