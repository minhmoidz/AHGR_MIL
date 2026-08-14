# Dialectical Validation — HYP-CAL-E-001

hypothesis_id: HYP-CAL-E-001  
date: 2026-07-26  
status: APPROVED_FOR_BOUNDED_PROXY_PLANNING  
scope: epistemic authorization for proxy planning only; not method, novelty, compute, or paper authorization

## Revised hypothesis

Under finite-sample WSI MIL training with a completely matched true-CE baseline, experimentally separable factors—label smoothing, normalized entropy anti-saturation, and an exploratory max-softmax confidence-margin penalty—may reduce held-out NLL and Brier score while keeping AUROC and AUPRC within predeclared noninferiority margins. The hypothesis is supported only if the effect replicates on an independent validation proxy and is not dominated by simpler factors or validation-only temperature scaling.

The factors are not assumed to be mechanistically independent. The max-softmax margin is not treated as a novel or principled calibration objective; it is an exploratory anti-saturation factor.

## Constructive argument

### Mechanism

In finite-data training, cross-entropy can produce increasingly large logit gaps after many samples are already correctly classified. If this creates probability saturation, a small number of confident errors can disproportionately worsen NLL. Label smoothing, an entropy anti-saturation term, and a confidence margin may reduce excessive logit sharpness through different but overlapping gradients.

The proposed factorial design does not assume synergy. It is intended to determine whether:

- one factor is sufficient;
- multiple factors are redundant;
- a combination causes underconfidence;
- any selected operating point improves proper scoring rules without a material ranking loss.

### Pathway

`light calibration-oriented regularization`
→ `fewer saturated probabilities / smaller high-confidence-error tail`
→ `lower NLL and potentially lower Brier`
→ `similar AUROC/AUPRC if sample ranking is largely preserved`.

Failure pathway:

`excessive or redundant regularization`
→ `underconfidence and weaker discriminative gradients`
→ `NLL/Brier do not jointly improve or AUROC/AUPRC cross the kill margins`.

### Verified prior evidence

- Pereyra et al., *Regularizing Neural Networks by Penalizing Confident Output Distributions*, 2017, https://arxiv.org/abs/1701.06548 — directly establishes low-entropy confidence penalties and their relationship to label smoothing.
- Müller et al., *When Does Label Smoothing Help?*, NeurIPS 2019, https://arxiv.org/abs/1906.02629 — supports potential calibration gains from label smoothing while warning that smoothing changes logit information.
- Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017, https://proceedings.mlr.press/v70/guo17a.html — establishes temperature scaling as a mandatory simple post-hoc control.
- Kumar et al., *Trainable Calibration Measures for Neural Networks from Kernel Mean Embeddings*, ICML 2018, https://proceedings.mlr.press/v80/kumar18a.html — establishes direct train-time calibration penalties through MMCE.
- Mukhoti et al., *Calibrating Deep Neural Networks using Focal Loss*, NeurIPS 2020, https://arxiv.org/abs/2002.09437 — shows that loss choice can affect calibration and that temperature scaling may provide additional gains.
- Krishnan and Tickoo, *Improving model calibration with accuracy versus uncertainty optimization*, NeurIPS 2020, https://arxiv.org/abs/2012.07923 — provides a correctness-aware alternative to unconditional confidence suppression.
- Karandikar et al., *Soft Calibration Objectives for Neural Networks*, NeurIPS 2021, https://arxiv.org/abs/2108.00106 — establishes differentiable soft calibration objectives and the possibility of an accuracy–calibration trade-off.
- Liu et al., *The Devil is in the Margin: Margin-based Label Smoothing for Network Calibration*, CVPR 2022, https://arxiv.org/abs/2111.15430 — is a close margin/label-smoothing prior and blocks novelty claims for a generic calibration margin.

These sources support the plausibility of a bounded transfer experiment. They do not establish novelty or expected success in WSI MIL.

### Prediction

For at least one pre-registered factorial cell on the primary ESCA validation proxy:

- NLL and Brier will both improve relative to matched true CE;
- AUROC and AUPRC will remain within predeclared noninferiority margins;
- the direction will replicate on an independent ESCA validation proxy;
- a simpler factor must be preferred if it is equivalent to the full combination;
- raw and validation-only temperature-scaled comparisons will be reported separately.

No numerical result is predicted as a fact. Provisional gate values belong to the Candidate E TRC and require explicit approval before compute.

### Falsification

Reject or narrow HYP-CAL-E-001 if any of the following occurs:

1. No pre-registered cell improves both NLL and Brier by the approved minimum deltas.
2. The shortlisted cell crosses the AUROC or AUPRC kill margin.
3. The effect fails independent proxy replication.
4. The apparent gain is only lower ECE while NLL/Brier do not jointly improve.
5. CE plus validation-only temperature scaling dominates the raw Candidate E objective on both primary metrics, and Candidate E plus temperature scaling offers no additional value.
6. A single known factor explains all benefit; in that case the combination/synergy interpretation is rejected.
7. The result requires changing coefficients, threshold, fold, seed, checkpoint rule, or metric after observing outcomes.

## Independent adversarial critique

### Prior failure / overlap

No verified work was found that tried the exact three-factor WSI MIL factorial configuration and failed. However, all components have close prior art, creating High overall novelty threat and Critical threat for standalone entropy or label-smoothing novelty. The factorial study can be informative, but the loss cannot currently be positioned as new.

### Condition violations

- Cross-entropy is a proper scoring rule at the population level; fixed anti-confidence terms can bias probabilities away from the true posterior. The hypothesis must therefore be finite-sample and regularization-specific.
- Small validation partitions may be unstable for variant selection, checkpoint selection, temperature fitting, and calibration evaluation.
- Five folds are not five independent studies, and one seed per fold cannot separate optimization and split variance.
- Patient/slide grouping, class imbalance, class weighting, oversampling and prevalence changes can invalidate probability interpretation.
- Noninferiority cannot be concluded from means alone; paired patient-level uncertainty is required for final evidence.

### Max-softmax margin critique

A threshold penalty on maximum softmax probability:

- is not correctness-aware;
- is not a proper scoring rule;
- penalizes confident correct and incorrect predictions alike;
- ignores the rest of the probability vector;
- contains a dead zone below the threshold;
- may induce systematic underconfidence;
- overlaps with label smoothing and entropy regularization;
- has no universal threshold across class counts or datasets.

It is therefore acceptable only as an exploratory factor. Treating it as the central principled or novel contribution would be a fatal positioning flaw.

### Alternative explanations

A positive result could arise from:

1. global logit shrinkage;
2. ordinary regularization rather than calibration-specific learning;
3. a few extreme confident errors dominating NLL;
4. fold prevalence effects;
5. larger search budget for Candidate E;
6. checkpoint-selection differences;
7. majority-class improvement hiding minority-class degradation;
8. noisy temperature estimation;
9. winner's curse from selecting among factorial variants.

### Mandatory controls

- true CE on the same code path;
- raw CE, CE+validation-only TS, raw Candidate E, Candidate E+validation-only TS;
- the full 2³ factor table at proxy scale or a predeclared staged equivalent;
- matching splits, seeds, optimizer, scheduler, epoch budget, checkpoint rule, sampling and augmentation;
- logit norms, confidence distributions, high-confidence errors and margin activation rate;
- classwise calibration/proper scores;
- paired patient-level uncertainty for final evidence;
- focal loss before Q1 confirmatory adequacy and, if feasible, MMCE/AvUC/soft calibration objective controls.

### Cheap proxy judgment

A small validation-only proxy is justified as a **kill test**, not as support for a paper claim. It may determine whether high-confidence errors create calibration headroom, whether temperature scaling already removes that headroom, and whether any factor produces a reproducible validation signal. It cannot establish novelty, generalization, clinical reliability, or final performance.

## Adjudication

mechanistic_specificity: **7.5/10** — the finite-sample logit-saturation pathway is explicit, but max-softmax margin remains heuristic.  
literature_support: **7.0/10** — strong generic calibration prior art is verified; direct WSI-MIL evidence and recent coverage remain incomplete.  
falsifiability: **9.0/10** — dual proper-score endpoints, ranking kill margins, independent replication, TS controls and no-rescue rules make the hypothesis readily refutable.  
adversarial_resistance: **6.0/10** — the hypothesis survives only after narrowing from a novel objective to a bounded factorial transfer test.  
aggregate_score: **7.4/10**  
fatal_flaw: **NO**, conditional on the revised framing and strict separation of selection, temperature fitting and final evaluation.

## Decision

decision: **APPROVED_FOR_BOUNDED_PROXY_PLANNING**

reason: >
  The hypothesis is epistemically warranted as a small, pre-registered falsification experiment. It is not approved as a novelty claim or as authorization for compute. The max-softmax margin is explicitly exploratory, component novelty is rejected, and the experiment must be terminated if simpler factors or temperature scaling explain the result.

next_action: >
  Draft and obtain explicit approval for the Candidate E TRC, proxy matrix, thresholds, protected files and compute budget. Then implement and verify Candidate E v2. No training is authorized until GOVERNANCE_APPROVED and CODE_READINESS_PASS.
