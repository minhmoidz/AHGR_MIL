# experiment_notes.md — CGGR (SOICT 2026)

## EXP-CGGR-SMOKE-F0 (2026-08-30, fold 0, 200 test slides, canonical ckpt)
- Pre-registered: rho(phi(z_g), delta_g) > 0 (vs AHGR entropy < 0) + LOO primitive reproduces audit.
- Result: pooled rho(AHGR weight, delta) = -0.257 (audit -0.255, reproduced). Per-slide mean -0.200.
  rho(phi, delta) held-out = +0.061. => PROXY PASS on the sign.
- Caveat: absolute alignment is weak (+0.06..+0.08). This is expected if delta_g is
  zero-heavy (only the top few groups per slide matter; most groups have near-zero LOO).

## EXP-CGGR-FEAT (2026-08-30, fold 0, feature ablation)
- Pre-registered: find the strongest z_g input for predicting delta_g.
- Result: raw_instance_stats 0.040 | H_embedding_stats -0.013 | concat 0.079.
- DECISION: use CONCAT as the z_g input for the full run (weakest-to-best, but all weak).

## OPEN QUESTION (Stage 13 — direction)
- The learned phi alignment is weak. Two readings:
  (a) delta_g is genuinely hard to predict from frozen content features (surrogate ceiling low)
  (b) the surrogate is fine but MSE regression on a zero-heavy target ranks poorly.
- Next probe (cheap, NO retraining): AUROC of top-k selection by (i) oracle delta_g,
  (ii) phi concat score, (iii) AHGR entropy, (iv) random — on the same fold-0 held-out
  slides. This directly tests whether the +0.02 AUROC headroom is reachable via the
  learned surrogate before committing 3-4 GPU-day to the full 5-fold.

## EXP-CGGR-PROBE-TOPK (2026-08-30, fold 0, 120 held-out slides, no retrain)
- k=3 slide AUROC: oracle_delta=0.9432 | phi_concat=0.9227 | ahgr_entropy=0.8629 | random=0.9266.
- Confirms: (1) oracle LOO-margin selection recovers +0.025 over full (0.9432 vs 0.9183) —
  headroom is REAL and matches audit (+0.02). (2) entropy top-k (0.8629) worse than random (0.9266) —
  anti-alignment reproduced at the selection level, not just correlation.
- BUT: phi_concat (0.9227) < random (0.9266) at k=3. The learned surrogate does NOT yet reach
  the headroom. The bottleneck is the surrogate's alignment (rho=0.079), not the oracle signal.
- Stage 13 DECISION POINT (honest, no forced story): the DIAGNOSIS is the confirmed novelty
  (entropy anti-aligned; contribution-grounded selection recovers headroom). The SURROGATE is
  the open problem. Next cheap experiment: top-k-classification surrogate (predict P(group in
  oracle top-3)) instead of MSE regression — directly optimizes the selection criterion.

## EXP-CGGR-PROBE-TOPK2 (2026-08-30, fold 0, topk classifier surrogate)
- phi_topk (BCE on top-3-membership) beats phi_concat (MSE) at all k.
- k-sweep AUROC: topk 0.9138/0.9285/0.9248/0.9285/0.9341 vs random 0.8982/0.9264/0.9266/0.9302/0.9211.
  topk >= random at k=1,2,7; marginally below at k=3 (default). Oracle 0.9432 at k=3.
- CONCLUSION (Stage 13): topk surrogate is the right objective. Improvement over entropy is large and
  robust; vs random it is near-parity at default k but positive at other k. Full 5-fold decision:
  proceed with phi_topk as the router; report k-sweep honestly (claim "beats entropy, near/at random,
  approaches oracle"), NOT "beats all".

## EXP-CGGR-INTEG-SMOKE-F0 (2026-08-30, 3 epochs)
- run_ours.py --router cggr --cggr_router_dir ... runs end-to-end: train + val + test + predictions.
- 3-epoch test (last-epoch weights): slide_AUC=0.9345, patient_AUC=0.9266. NOT comparable to baseline
  (baseline = best-epoch gate-15 over 100 epochs). Proves integration works; real numbers come from full run.
- NOTE: Lg=0 (group aux loss) because CGGR replaces AHGR — expected. Lp still on (IERPatch aux).

## EXP-CGGR-V1-F0-ABORT (2026-09-01, fold 0, epoch 36/100, aborted)
- CGGR v1 (router-integrated warm-start from canonical AHGR) val_best=0.871 at epoch 36.
- AHGR baseline fold-0 val_best = 0.917 (at gate-15).
- gap = 0.047, no convergence toward baseline after 36 epochs.
- ABORTED via early-stop monitor (22 consecutive FAILING checks).
- CONCLUSION: CGGR v1 surrogate does not beat AHGR baseline in router-integrated training.
  The learned phi_topk is not strong enough to overcome the distribution shift of top-k
  selection vs entropy reweighting. The diagnosis (anti-alignment + oracle headroom) is
  the confirmed contribution; the surrogate is the open problem.
