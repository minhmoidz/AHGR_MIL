# decision_log.md — CGGR (SOICT 2026)

> Append-only decision record. Newest last.

| DEC-ID | Date | Decision | Rationale |
|--------|------|----------|-----------|
| DEC-CGGR-001 | 2026-08-30 | Target venue = SOICT 2026 (deadline 2026-09-15) | 2-week window; empirical mechanism paper fits; single-GPU compute sufficient |
| DEC-CGGR-002 | 2026-08-30 | Use canonical 1043-slide TCGA-Lung split (never the obsolete 647 split) | Protocol + audit rules; paper ATC numbers on 647 split are non-comparable |
| DEC-CGGR-003 | 2026-08-30 | Reuse `loo_margin_true()` from routing-audit v2 for LOO labels | Verified primitive already produces audit-consistent margins |
| DEC-CGGR-004 | 2026-08-30 | HYP-CGGR-001 dialectical validation = APPROVED (score 8.0) | Survived adversarial critique; fatal-flaw claim resolved by single re-calibration round |
| DEC-CGGR-005 | 2026-08-30 | Proxy smoke PASS: phi(z_g) alignment +0.061 > 0, AHGR -0.257 (pooled) | LOO labels predictable from frozen content features; proceed to feature ablation + full runs |
| DEC-CGGR-006 | 2026-08-30 | Stage 11.5 proxy verdict PASS → proceed to exploratory + confirmatory | PROXY_PASS per experiment matrix |
| DEC-CGGR-007 | 2026-09-01 | PIVOT to diagnosis-paper: "Entropy-guided group reweighting is anti-aligned with group importance in Mamba WSI-MIL: a mechanism analysis" | Fold-0 Phase B v1 confirmed CGGR surrogate does not beat AHGR baseline (val_best 0.871 vs 0.917). Diagnosis (entropy anti-alignment + oracle headroom) is the confirmed novelty; surrogate is the open problem. Saves ~6 GPU-day vs continuing 5-fold CGGR. |
