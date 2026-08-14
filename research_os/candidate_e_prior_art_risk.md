# Candidate E Prior-Art Risk Assessment

generated: 2026-07-26  
scope: governance and hypothesis validation; not Related Work prose  
proposed_contribution: calibration-only WSI MIL training objective with independently controlled label smoothing, normalized entropy anti-saturation, and max-softmax confidence-margin penalties; primary goal is lower NLL/Brier with AUROC/AUPRC noninferiority.

## Search constraints

- No project-specific paper-qa index was available.
- Local PDFs found were test fixtures, an internal figure, and an old manuscript; none formed an admissible literature corpus for this topic.
- Evidence below was fetched from original arXiv, PMLR, NeurIPS/CVPR, OpenAlex, Nature metadata, or journal pages.
- A deep workflow was attempted, but its web-search agents were blocked by the user's tool-deny rules; manual verified-source retrieval was used instead.
- Recent 2024–2026 WSI-MIL calibration coverage remains incomplete and is explicitly marked as a blocking uncertainty.

## Verified prior art

| Paper | Year / venue | Verified contribution | Overlap with Candidate E | Threat |
|---|---|---|---|---|
| Pereyra et al., *Regularizing Neural Networks by Penalizing Confident Output Distributions* | 2017; arXiv 1701.06548, submitted ICLR 2017 | Penalizes low-entropy output distributions; systematically evaluates maximum-entropy confidence penalty and label smoothing. | Direct overlap with normalized entropy anti-saturation and its connection to label smoothing. | **Critical for claiming entropy-penalty novelty** |
| Guo et al., *On Calibration of Modern Neural Networks* | ICML 2017, PMLR 70 | Establishes modern-network miscalibration and simple one-parameter temperature scaling as an effective post-hoc baseline. | Makes validation-only temperature scaling a mandatory control. | High baseline threat |
| Kumar et al., *Trainable Calibration Measures for Neural Networks from Kernel Mean Embeddings* | ICML 2018, PMLR 80 | Introduces trainable differentiable MMCE jointly optimized with NLL. | Directly precedes training-time calibration penalties; more principled than unconditional confidence suppression. | High |
| Müller et al., *When Does Label Smoothing Help?* | NeurIPS 2019; arXiv 1906.02629 | Reports that label smoothing improves calibration while changing logit geometry/information. | Direct overlap with label smoothing as a Candidate E factor and warning against treating it as a neutral CE detail. | High for LS novelty; medium for the full factorial question |
| Mukhoti et al., *Calibrating Deep Neural Networks using Focal Loss* | NeurIPS 2020; arXiv 2002.09437 | Uses focal loss for improved calibration; temperature scaling improves further. | Strong calibration-aware training baseline and evidence that Candidate E must beat simpler alternatives. | High |
| Krishnan and Tickoo, *Improving Model Calibration with Accuracy versus Uncertainty Optimization* | NeurIPS 2020; arXiv 2012.07923 | Proposes differentiable correctness-aware AvUC loss, encouraging certainty on correct predictions and uncertainty on incorrect predictions. | Competes with Candidate E; exposes the weakness of unconditional entropy/confidence penalties that do not condition on correctness. | High |
| Karandikar et al., *Soft Calibration Objectives for Neural Networks* | NeurIPS 2021; arXiv 2108.00106 | Proposes differentiable soft-binning calibration objectives and reports calibration gains with a small accuracy cost; considers post-hoc temperature scaling. | Direct threat to any broad “new differentiable calibration objective” claim. | High |
| Liu et al., *The Devil is in the Margin: Margin-based Label Smoothing for Network Calibration* | CVPR 2022; arXiv 2111.15430; DOI 10.1109/CVPR52688.2022.00018 | Frames calibration as constrained optimization and imposes controllable inequality margins on logit distances. | Strong conceptual overlap with label smoothing plus a calibration margin, though Candidate E thresholds max-softmax probability rather than logit distances. | **High to Critical** |
| Syrykh et al., *Accurate diagnosis of lymphoma on whole-slide histopathology images using deep learning* | npj Digital Medicine 2020; DOI 10.1038/s41746-020-0272-0 | WSI diagnosis with Bayesian uncertainty/certainty estimation and unfamiliar-case detection. | Domain-level WSI uncertainty prior art, but fetched metadata does not show probabilistic calibration metrics or a MIL calibration objective. | Medium domain threat |
| Ahmed et al., *Failure Detection in Deep Neural Networks for Medical Imaging* | Frontiers in Medical Technology 2022; DOI 10.3389/fmedt.2022.919046 | Bayesian predictive variance, abstention thresholds, and failure detection under noise/adversarial stress on medical image classification tasks. | Makes abstention/failure-detection evaluation relevant; not WSI MIL or the same training objective. | Medium evaluation threat |
| Bungert et al., *Understanding Silent Failures in Medical Image Classification* | MICCAI 2023; arXiv 2307.14729 | Benchmarks confidence scoring under distribution shift and finds no confidence score reliably prevents silent failures. | Strong warning against translating lower ECE into clinical safety/trustworthiness. | Medium claim threat |
| Cattelan and Silva, *How to Fix a Broken Confidence Estimator* | UAI 2024, PMLR 244; arXiv 2305.15508 | Evaluates post-hoc confidence estimators for selective classification and distribution shift. | Requires competitive post-hoc confidence/selective-prediction controls beyond raw MSP. | Medium evaluation/control threat |
| Pignet et al., *Robust sensitivity control in digital pathology via tile score distribution matching* | MICCAI 2025; arXiv 2502.20144 | WSI digital-pathology method using optimal transport and MIL to control sensitivity at calibration time under shift with small calibration samples. | Nearby pathology deployment/reliability work; not the same loss, but raises the evidence bar beyond ECE. | Medium |

## Direct technical assessment

### Entropy component

Novelty is not defensible. Low-entropy/confidence penalties and their relationship to label smoothing were explicitly studied by Pereyra et al. in 2017.

### Label smoothing component

Novelty is not defensible. Label smoothing and calibration were directly analyzed by Müller et al. in 2019 and are also linked to confidence penalties in earlier work.

### Margin component

A probability threshold penalty on `max softmax > tau` is not identical to Liu et al.'s logit-distance inequality margin. However, the broad idea of margin-based calibration with label smoothing is already established. A standalone “calibration margin” novelty claim is therefore high-risk. The fixed `tau=0.95` requires validation-only sensitivity and mechanistic justification.

### Combined objective

The exact three-term implementation may not have been found verbatim in the verified sources, but combining established regularizers is not, by itself, a strong Q1 contribution. The scientifically defensible question is empirical and bounded:

> Does a controlled factorial combination produce a reproducible calibration–discrimination operating point in WSI MIL that is not achieved by simpler components or validation-only temperature scaling?

This is a hypothesis for proxy testing, not a novelty conclusion.

### WSI/MIL-specific gap

The search found WSI uncertainty and nearby digital-pathology reliability work, but no verified direct paper using this exact three-factor loss in WSI MIL. This remains **insufficient to claim novelty**, because:

- there is no local paper-qa corpus;
- recent 2024–2026 search coverage is incomplete;
- direct WSI MIL calibration papers may exist under different terminology;
- broad method components already have strong prior art.

`TODO_EVIDENCE_NEEDED: complete a dedicated 2024–2026 WSI MIL calibration/uncertainty sweep and read any high-overlap PDFs before Stage 6 can pass.`

## Required baselines and controls implied by prior art

1. True CE.
2. Label smoothing alone.
3. Entropy confidence penalty alone.
4. Max-softmax margin alone.
5. Factor combinations/full objective.
6. CE plus validation-only temperature scaling.
7. Selected Candidate E plus validation-only temperature scaling.
8. At least one train-time calibration baseline such as focal loss.
9. If implementation budget permits, a more direct calibration objective such as MMCE, AvUC, or soft calibration loss.
10. Risk–coverage/AURC and high-confidence failure analysis; ECE alone is insufficient.

## Overall threat

overall_threat_level: **HIGH**  
component_novelty_threat: **CRITICAL** for entropy penalty or label smoothing as standalone novelty  
combined_objective_threat: **HIGH**  
WSI-specific novelty_status: **UNKNOWN / INCOMPLETE SEARCH**

## Recommendation

decision: **NARROW_CLAIM_AND_RUN_BOUNDED_PROXY**

Rationale:

- Do not position Candidate E as a novel calibration loss at this stage.
- A small validation-only proxy remains epistemically justified because the factorial WSI MIL operating-point question is falsifiable and cheap to test.
- Full experiments remain blocked until dialectical validation, formal TRC approval, code readiness, and an additional recent WSI/pathology search pass are complete.
- If the selected objective does not outperform simpler factors and CE+temperature scaling while satisfying discrimination noninferiority, terminate Candidate E method expansion.

## Verified URLs

- https://arxiv.org/abs/1701.06548
- https://proceedings.mlr.press/v70/guo17a.html
- https://proceedings.mlr.press/v80/kumar18a.html
- https://arxiv.org/abs/1906.02629
- https://arxiv.org/abs/2002.09437
- https://arxiv.org/abs/2012.07923
- https://arxiv.org/abs/2108.00106
- https://arxiv.org/abs/2111.15430
- https://doi.org/10.1038/s41746-020-0272-0
- https://www.frontiersin.org/articles/10.3389/fmedt.2022.919046/full
- https://arxiv.org/abs/2307.14729
- https://arxiv.org/abs/2305.15508
- https://arxiv.org/abs/2502.20144
