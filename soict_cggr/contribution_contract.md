# contribution_contract.md — CGGR (SOICT 2026)

> Stage 8 artifact. Every claim is a hypothesis until confirmed with evidence.
> All claims trace to HYP-CGGR-001/002.

| Claim | Status | Evidence pointer |
|-------|--------|------------------|
| C1: AHGR's entropy-based group router is anti-aligned with LOO group importance (ρ≈−0.255) in GMMamba WSI-MIL | [CONFIRMED] | routing-audit v3 (`diagnostics/routing_oracle_audit_v3/summary_v3.json`) — existing verified evidence |
| C2: Replacing the entropy score with context-free φ(z_g) flips alignment to positive | [FALSIFIED] | ρ≈0.079; weak alignment only |
| C3: φ-router improves slide AUROC ≥ +0.5pp over AHGR on TCGA-NSCLC 5-fold | [NOT SUPPORTED] | integrated fold-0 training degraded validation performance; five-fold run was stopped |
| C4: Any AUROC gain is attributable to contribution grounding | [UNTESTED] | no valid gain exists to attribute |
| C5: Context-free content statistics are sufficient to recover decision relevance | [FALSIFIED] | feature ablations and top-k probes remain near random |
| C6: φ-top-k beats random-k at the locked k=3 operating point | [FALSIFIED] | 0.9248 vs random 0.9266 |
| C7: Oracle-support top-3 ≈ +0.02 AUROC ceiling is reproduced as the positive control | [CONFIRMED from audit; re-measured in EXP-CGGR-CONTROL-c] | audit v3 + EXP-CGGR-CONTROL-c |

## Overclaiming risk checklist

- [ ] No "state-of-the-art" / "first" claim before Stage 6 verified + Stage 16 gate
- [ ] Alignment (ρ≥0) clearly labeled diagnostic (not a performance claim)
- [ ] Baseline numbers only from canonical split (never 647 obsolete split)
- [ ] AUROC improvement claim requires the permutation control to pass
- [ ] Single re-calibration round disclosed as a limitation (not "fully converged co-adaptation")

## 2026-09-02 claim freeze

The paper is now diagnosis/faithfulness-first. C2–C6 above must be reported as
negative results, not left phrased as pending method claims. See
`idea_survey_20260902.md` for the five-fold evidence required before submission.
