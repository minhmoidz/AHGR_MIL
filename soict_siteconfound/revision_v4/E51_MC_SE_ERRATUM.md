# E5.1 Monte Carlo Standard Error Methodology Erratum and Effective Config

**Author:** CABV Audit & Revision Team  
**Date:** 2026-09-06  
**Status:** Versioned Audit Erratum (Preserving historical `revision_v3/e51_final_config.json` timestamp)

## 1. Background and Historical Context

The original simulation configuration `revision_v3/e51_final_config.json` was frozen at `2026-09-06T00:05:00Z` before running the 50-seed simulation. In that JSON, line 18 stated:
`"monte_carlo_se_method": "per (biology_strength, site_strength) grid cell across the 50 seeds (the genuine i.i.d. replicate unit), combined into a grid-mean SE via the law-of-total-variance formula for an equally-weighted mean of independent cell means -- NOT computed by pooling all (seeds x grid points) rows as if they were one i.i.d. sample."`

However, forensic inspection revealed that:
1. `run_one(seed, rho, biology, site, ...)` in `e51_simulation_standardized_estimator.py` initializes `np.random.default_rng(seed)` afresh for each grid cell.
2. Therefore, across the 9 combinations of `(biology_strength, site_strength)` at a **fixed seed**, the random realizations of the underlying site-label assignments and noise are substantially correlated (measured mean pairwise correlation = 0.62, with some pairs > 0.99).
3. Treating the 9 grid cells as independent when combining variances via a naive sum-of-variances formula understates the true Monte Carlo uncertainty.

## 2. The Seed-First Correction

In `soict_siteconfound/revision_v3/e51_recompute_monte_carlo_se.py`:
- The proper independent statistical unit is the **seed** ($n_{\text{seeds}} = 50$).
- For each $\rho$, the outcome metric is first averaged across the 9 grid cells **within each seed**:
  $$\bar{Y}_{\text{seed}, \rho} = \frac{1}{9} \sum_{b, s} Y_{\text{seed}, \rho, b, s}$$
- The grand mean and Monte Carlo standard error are then computed across the 50 independent seed-level means:
  $$\text{SE}_{\text{MC}} = \frac{\text{SD}(\bar{Y}_{\text{seed}, \rho}, \text{ddof}=1)}{\sqrt{50}}$$

## 3. Pipeline Synchronization

- `soict_siteconfound/run_pipeline_v3.sh` (and the revision_v4 pipeline) explicitly executes `soict_siteconfound/revision_v3/e51_recompute_monte_carlo_se.py`.
- This generates `results/revision_v3/simulation_v3/monte_carlo_se_final_seed_first_CORRECTED.csv`.
- `soict_siteconfound/build_tables.py::table_simulation_final()` reads this exact corrected file to build Table 1 (`manuscript/tables/tab_simulation.tex`).
- Historical configuration files (`e51_config.json`, `e51_final_config.json`) retain their original content and timestamps for provenance integrity.
