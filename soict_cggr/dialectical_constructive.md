# dialectical_constructive.md — Constructive step for HYP-CGGR-001

> Stage 1.5 dialectical validation (constructive phase). The strongest possible
> mechanistic case FOR the hypothesis, with falsifiable pathway steps.

```yaml
mechanism: >
  The current AHGR router is targeted on a within-model uncertainty statistic
  (the entropy of each group's hidden/attention state; ρ(w, entropy) = 1.00).
  Because that score is a function of the model's own internal uncertainty
  state, it inherits the state's anti-alignment with group importance:
  high-entropy groups are up-weighted, but the audit shows high-entropy groups
  are disproportionately counter-evidence/marginal (signed Spearman
  ρ(AHGR-weight, δ_g) = −0.255, negative on 69.6% of slides, and removing the
  highest-weight group IMPROVES the true margin by +1.10). The proposed φ(z_g)
  breaks this at the input: z_g = mean/max/std of FROZEN instance embeddings
  is causally separated from the model's uncertainty state, so the predicted
  score cannot inherit the entropy anti-alignment. And it breaks it at the
  target: δ_g = |l(x) − l(x₋g)| (leave-one-out marginal contribution) is a
  label-derived, label-independent attribution whose ranking optimum IS group
  importance by construction — so a φ that fits δ_g well is aligned by
  definition. The change is therefore not "better selection" but a re-sourcing
  of the learning signal: the selector's supervisor switches from an
  unsupervised, task-agnostic dispersion objective (anti-correlated with
  decision relevance) to a supervised regression onto the actual marginal
  contribution of each group to the slide decision. Alignment ρ(s_g, δ_g) ≥ 0
  is then a property of fitting, and structural top-k keep/kill becomes a
  learned approximation of the oracle-support subset.

pathway: >
  1. φ(z_g) is trained to predict per-group LOO margins δ_g from frozen
  content features (single re-calibration round against the frozen base
  model's l(x)); because the target is defined on the label and the input is
  uncertainty-free, the fit is unconstrained by the entropy anti-alignment.
  2. Ranking groups by s_g = φ(z_g) reproduces the support ordering
  (ρ(s_g, δ_g) flips from −0.255 toward positive; constant-weight fraction on
  the 16% degenerate slides shrinks because φ has content input even where
  the entropy window has zero spread).
  3. Keep top-k (k≈3) groups → CSS→classifier sees the compact support subset
  rather than all 10 groups; the audit's oracle-support k-curve peaks at k=3
  (0.9534 vs full 0.9325), so this is where the structural headroom lives.
  4. Mean slide AUROC on TCGA-NSCLC 5-fold rises toward the oracle ceiling
  (≈ +0.02); the label-permuted φ (random δ_g targets) cannot encode group
  importance, so its selection reverts to ≈ random-k ≈ baseline, bounding the
  gain to the labels' signal. Each step is independently measurable
  (step 2 via ρ; step 3 via AHGR-top-k no longer < random-k; step 4 via AUROC
  and permutation control), so the chain is falsifiable link by link.

prior_evidence:
  - "User routing-oracle audit v3 (verified internal artifact, 2026-08-08,
    1043-slide TCGA-Lung, frozen checkpoints): LOO margins δ_g are
    heterogeneous on every slide (std 2.7–4.8, range 9–17, top-1 L1 share
    0.47) and the oracle-SUPPORT top-3 subset lifts slide AUROC 0.9325→0.9534
    and patient AUROC +0.021 (2000-resample bootstrap CI excludes 0); the
    AHGR/entropy router is anti-aligned to δ_g (signed Spearman −0.255, 95%
    CI [−0.29,−0.22], all 5 folds −0.20…−0.31) and its own top-3 selection
    (0.887) is below random-k (0.920) — the mechanism gap is the SUPERVISORY
    TARGET, not capacity, and the fix is exactly a margin-supervised φ."
  - "arxiv:2608.15970v1 (BagShift, 2026): patch-selection behavior changes the
    evidence seen by WSI-MIL even at fixed patch counts, and selector response
    can be isolated from case mix — establishes that the selector criterion
    (not the classifier) governs which evidence reaches the bag decision,
    which is precisely the lever φ(z_g) replaces."
  - "semanticscholar:6e5d15491f05036d7c17dd72a75d2e0a9a2c6b54 (Rényi Attention
    Entropy for Patch Pruning, 2026): uses attention entropy as the per-token
    importance proxy for pruning, explicitly flagging entropy as a proxy for
    task importance rather than a guarantee — direct precedent that
    entropy-statistic scoring is a fragile supervisory target, the very
    statistic HYP-CGGR-001 removes."
  - "dblp:conf/miccai/ZhangLSSLZY25 (AEM: Attention Entropy Maximization, 2025):
    entropy regularization is applied to counter attention over-concentration
    in WSI-MIL, but the entropy–performance correlation is reported as
    empirical, not causal, and the schedule is heuristic — corroborates that
    within-model entropy targets are task-weak and need replacement by a
    decision-grounded objective."
  - "dblp:journals/corr/abs-2509-11034 (Cluster-Level Sparse Multi-Instance
    Learning, 2025): explicitly discards non-informative instances at
    cluster level to gain robustness and interpretability — precedent that
    group/cluster-level keep/kill is an effective structural operator; φ(z_g)
    upgrades the criterion from a fixed a-priori sparsity heuristic to one
    learned from LOO contribution labels."
  - "dblp:journals/corr/abs-2603-06378 (MoEMambaMIL, 2026): learned MoE routing
    in Mamba-based WSI-MIL is reported to suffer routing collapse, implying
    learned routers need an aligned, decision-grounded supervisory signal to
    avoid degenerate routing — supports that φ's LOO-margin supervision (a
    non-degenerate, aligned target) is the right kind of training signal for a
    learned selector on a Mamba backbone."

prediction: >
  On TCGA-NSCLC 5-fold patient-stratified CV, mean slide AUROC for the
  φ(z_g) router improves by ≥ +0.5 pp over the entropy-AHGR baseline
  (baseline ≈ 0.9325) and moves toward the oracle-support top-k ceiling
  (≈ +0.02, i.e. up to ~0.953), with signed alignment ρ(s_g, δ_g) flipping
  positive. The gain is concentrated in structural selection: φ-top-k must
  beat random-k (unlike AHGR-top-3 = 0.887 < 0.920). Effect is attenuated
  when z_g content features carry weak group-discriminative signal (e.g. on
  slides whose groups are dominated by non-support tissue) and is absent for
  the entropy-input φ control (isolates causal separation) and for the
  label-permuted φ control (AUROC returns to ≈ baseline ≈ random-k ≈ 0.920).

falsification: >
  The mechanism is NOT operative if any of: (a) mean slide AUROC on TCGA-NSCLC
  5-fold does not improve ≥ 0.5 pp over the AHGR baseline; (b) the
  label-permutation negative control does not return AUROC to baseline (i.e.
  permuted φ retains the gain, implying the gain came from the φ architecture
  or selection mechanics rather than the δ_g labels); (c) φ-top-k still fails
  to beat random-k while ρ(s_g, δ_g) is also non-positive — which would mean
  the LOO labels themselves are not predictable from frozen content features
  and the oracle headroom is unreachable by any learned selector. A pass
  requires (a) AND (b) together, with (c) as a diagnostic for the
  load-bearing variable.
```
