# Dialectical Validation — HYP-CGGR-001

hypothesis_id: HYP-CGGR-001
date: 2026-08-30
status: APPROVED (with mandatory amendment)

## Constructive Argument

See `dialectical_constructive.md` (full). Summary:

- **mechanism:** φ(z_g) re-sources the selector's supervision: input z_g =
  mean/max/std of FROZEN instance embeddings is causally separated from the
  model's uncertainty state, and the target δ_g = |l(x) − l(x₋g)| is a
  label-derived attribution whose ranking optimum is group importance by
  construction → alignment ρ(s_g, δ_g) ≥ 0 becomes a property of fitting, and
  top-k keep/kill becomes a learned approximation of the oracle-support subset.
- **pathway:** φ fits δ_g (falsifiable via ρ) → ranks groups by support
  (falsifiable: φ-top-k > random-k) → CSS sees the support subset
  (falsifiable: AUROC rises) → permutation control bounds the gain to labels.
- **prior_evidence (6, all grounded):** audit v3 (LOO margins heterogeneous,
  oracle top-3 +0.021 AUROC, AHGR ρ=−0.255); BagShift (arxiv:2608.15970v1);
  Rényi Attention Entropy (semanticscholar:6e5d1549...); AEM
  (dblp:conf/miccai/ZhangLSSLZY25); Cluster-Level Sparse MIL
  (dblp:journals/corr/abs-2509-11034); MoEMambaMIL
  (dblp:journals/corr/abs-2603-06378).
- **prediction:** ≥ +0.5 pp slide AUROC over AHGR on TCGA-NSCLC 5-fold,
  toward oracle ceiling ≈ +0.02; ρ flips positive; φ-top-k > random-k.
- **falsification:** NOT operative if (a) AUROC gain < 0.5 pp, OR
  (b) permutation control does not return to baseline, OR (c) φ-top-k <
  random-k with ρ ≤ 0.

## Adversarial Critique

See `dialectical_adversarial.md` (full). Summary:

- **prior_failure (4):** MoEMambaMIL learned-routing collapse; Learnable
  Token Sparsification drops critical tiles; ADMIL PriorNet fidelity gap vs
  oracle; Cluster-Level Sparse MIL cluster-separability assumption.
- **condition_violation (5):** (1) non-stationary LOO targets after head
  re-training; (2) frozen embeddings may not encode group-interaction info
  needed to predict δ_g; (3) ~800 slides/train fold small for noisy
  regression; (4) LOO stability depends on group count; (5) "causal
  separation" feature must be verified distinct from entropy.
- **alternative_explanation (4):** (1) MLP-auxiliary regularization;
  (2) implicit bag-augmentation from top-k; (3) trivial gain from removing
  anti-alignment (vs random-k, not AHGR); (4) MLP learnable capacity, not
  δ_g supervision.
- **fatal_flaw claimed:** YES — non-stationary oracle (δ_g stale after head
  re-training → results uninterpretable without iterative loop).

## Adjudication

### Resolution of the claimed fatal flaw

The adversarial's fatal-flaw claim ("no iterative loop → uninterpretable")
applies to the HYPOTHESIS TEXT ALONE. The actual CGGR method (idea-spark
Phase 4, refined_candidate) already contains the required fix, which the
adversarial never saw (isolation by design):

1. **Single re-calibration round** (method Step 6 / M5): after re-training
   the aggregator head with the φ-router in the loop, the LOO labels are
   REGENERATED with the re-trained head and φ is re-trained on the fresh
   labels. The deployed φ is therefore aligned to the deployed model's
   margins, not stale ones. (z_g is invariant because instance embeddings are
   frozen.)
2. **All controls run through the full re-calibration pipeline** (method
   Step 8): label-permutation, entropy-input, oracle, and random-k arms each
   get the head re-trained with that arm's router, so the oracle ceiling and
   the permutation control are computed under the deployed model — exactly
   addressing adversarial points (a)–(c).

A single round may not fully converge to the fixed point of
(φ, classifier) co-adaptation, but it makes the experiment interpretable:
the comparison is between routers under matched, fully re-trained models, and
the residual non-stationarity is bounded by the single-round protocol, which
is disclosed as a limitation. → **Not fatal.**

### Scores

- mechanistic_specificity: **8** — names the re-sourcing of the supervisory
  signal and the causal-separation constraint precisely; a specific
  computational change.
- literature_support: **8** — 6 grounded prior-evidence entries (internal
  audit v3 + 5 connector-verified papers) supporting the mechanism families.
- falsifiability: **9** — specific metric, direction, minimum delta,
  and a 3-part falsification condition (AUROC, permutation control, φ vs
  random-k), each measurable.
- adversarial_resistance: **7** — survives the four alternative explanations
  (each mapped to a control arm in the method: permutation → alt-1/2,
  entropy-input → alt-4, random-k → alt-3) and the fatal-flaw claim
  (resolved by the method's re-calibration round); residual concern is the
  single-round sufficiency, which is a limitation not a collapse.
- **aggregate_score: 8.0**
- **fatal_flaw: NO** (claimed by adversarial but resolved by the method's
  re-calibration step, which the adversarial did not see)

## Decision

decision: APPROVED (with mandatory amendment)
reason: >
  Aggregate 8.0 ≥ 6.0 and no unresolved fatal flaw. The hypothesis is
  mechanistically specific, literature-grounded, and falsifiable. The
  adversarial's strongest challenge (non-stationary oracle) is addressed by
  the method's single re-calibration round and by running every control arm
  through the full re-calibration pipeline. MANDATORY AMENDMENT: the
  hypothesis text must explicitly state the single re-calibration round and
  that all controls (including the oracle ceiling) are computed under the
  re-trained model, so the protocol is unambiguously interpretable.

next_action: >
  APPROVED → proceed to Stage 2/6; update hypothesis_registry.md with
  dialectical_score=8.0, validation_status=APPROVED, validation_file;
  then Stage 5 literature grounding + Stage 6 prior-art/SOTA check.
