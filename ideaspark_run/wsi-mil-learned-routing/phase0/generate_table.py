#!/usr/bin/env python3
"""Generate lit_table.md from lit_results.json with per-paper ideation pattern tags.

Each paper_id maps to: (pattern_tags_list, bottleneck, open_issue, resolves_problem)
"""

import json

def load_json(path):
    with open(path) as f:
        return json.load(f)

def clean_venue(v):
    v = (v or '').strip()
    if not v:
        return 'arXiv'
    if 'arxiv' in v.lower():
        return 'arXiv'
    # strip parenthetical qualifiers like (Print)
    import re
    v = re.sub(r'\s*\(.*?\)\s*$', '', v).strip()
    return v

# paper_id -> dict(tags=[...], bottleneck=..., open=..., resolves=...)
ANN = {
  "semanticscholar:a5cbbf4a04f34c38d0bff3b485ec6b1f3f89915a":
    dict(tags=["structural_prior_encoding","heterogeneous_decomposition"],
         bottleneck="Redundant instances and loss of spatial information when serializing WSIs for context-aware MIL",
         open="Semantic-anchor selection still assumes region-local representativeness; global context across the whole slide and cross-slide transfer remain heuristic"),
  "semanticscholar:372798666e4e2f592fb06186a47b6563f13a01ee":
    dict(tags=["unify_into_shared_representation","heterogeneous_decomposition","decompose_and_delegate"],
         bottleneck="Inconsistent modality granularity and semantic disparity when fusing WSI patches with bulk gene expression for survival prediction",
         open="Dynamic modality weighting is a heuristic reweighting; end-to-end learnability of fusion weights and handling of missing modalities are not closed"),
  "semanticscholar:3b3a0bb5364c9643cfe22c86d0cc0ff2e6f78a03":
    dict(tags=["unify_into_shared_representation","decompose_and_delegate"],
         bottleneck="Missing slice-level annotations and unknown key CT features limit multimodal radiation pneumonitis risk prediction",
         open="Single-cohort retrospective validation; no external cohort or prospective validation, and dual-layer attention selection is task-specific"),
  "semanticscholar:972962702b0ead5359f0be55971022b6e78d192d":
    dict(tags=["self_supervised_signal_engineering","unify_into_shared_representation"],
         bottleneck="No consensus on a single pathology foundation model and prohibitive ensemble cost for WSI classification",
         open="Distillation inherits teacher biases and requires selecting which teachers; no fixed protocol for student architecture or loss balance across tasks"),
  "semanticscholar:6e5d15491f05036d7c17dd72a75d2e0a9a2c6b54":
    dict(tags=["decompose_and_delegate","reframe_as_solvable_object"],
         bottleneck="Quadratic self-attention cost from processing all patches; need principled per-patch importance estimation",
         open="Entropy of the attention distribution is a proxy for task importance, not a guarantee; no evidence the criterion transfers across data distributions"),
  "semanticscholar:7138799b54f6d2c6cdaa8d852191cbe0281cd936":
    dict(tags=["reframe_as_solvable_object","structural_prior_encoding","self_supervised_signal_engineering"],
         bottleneck="Bag-label ambiguity, boundary over-smoothing, and test-time latency in weakly supervised hyperspectral target detection",
         open="Confidence-aware refinement still relies on pseudo-label quality; domain transfer of the distilled student across sensors is not established"),
  "semanticscholar:3138c26081f45d64fed910c6330b1bd25603fa51":
    dict(tags=["assumption_audit_and_pivot","architectural_operator_substitution","targeted_self_supervised_objective"],
         bottleneck="Attention allocation misaligned with histopathological diagnostic regions due to spurious statistical correlations",
         open="Counterfactual regularization is heuristic and dataset-specific; no formal guarantee that spurious correlations are provably removed"),
  "semanticscholar:4fe2195f69096e6f61b49958cf32daa746ec7185":
    dict(tags=["controlled_diagnostic_design"],
         bottleneck="Lack of large-scale, standardized comparison of MIL architectures, encoders, and patch extraction for prostate cancer",
         open="Benchmark conclusions are tied to PANDA cohort and specific preprocessing; no causal attribution of which factor matters most across organs"),
  "semanticscholar:e74a02eb8074e16fbec8638233001dd96bd04b93":
    dict(tags=["architectural_operator_substitution","assumption_audit_and_pivot"],
         bottleneck="Attention concentration in MIL aggregators produces overconfident, unstable predictions",
         open="Normalization/gating choices are empirical; no theory connecting them to attention entropy or calibrated uncertainty"),
  "semanticscholar:37b23f68b4845e6054be034d606c6be1a9efc24b":
    dict(tags=["decompose_and_delegate"],
         bottleneck="Privacy-restricted WSI data distributed across hospitals prevent centralized MIL training",
         open="Abstract unavailable; federated aggregation for gigapixel heterogeneous slides (drift, communication, label skew) remains only partially addressed"),
  "semanticscholar:58f2c2236a6fcc888c44dcc47d014a3f2ad0c7ef":
    dict(tags=["reframe_as_solvable_object","algebraic_equivalence_unification","decompose_and_delegate"],
         bottleneck="Existing patch selection ignores task-relevant quality, redundancy control, and adaptive budget",
         open="Selection is decoupled from downstream MIL retraining; no end-to-end diagnostic improvement claim, and teacher-derived relevance inherits teacher bias"),
  "semanticscholar:1b762865db1e848535211ebe536e460b67d2087d":
    dict(tags=["adapt_via_conditioning","unify_into_shared_representation","decompose_and_delegate"],
         bottleneck="Costly joint text-video embedding and overfitting in weakly supervised video anomaly detection",
         open="Language-as-gate is a fixed linear filter, not learned conditioning; generalization to unseen anomaly semantics is unaddressed"),
  "semanticscholar:6bbe51829a7d9b4b611d88cf9a9c044050eac8fa":
    dict(tags=["decompose_and_delegate","targeted_self_supervised_objective"],
         bottleneck="Image quality variation and inter-individual morphological differences degrade cervical WSI screening robustness",
         open="Quality module and cell comparison are engineered heuristics; multi-center generalization beyond the five institutions is untested"),
  "semanticscholar:adb2da109129356c379aeb8c0284ce1eca77719e":
    dict(tags=["assumption_audit_and_pivot","decompose_and_delegate","unify_into_shared_representation"],
         bottleneck="Visual noise and the assumption that more visual input is always better degrade multimodal radiology summarization",
         open="Multi-stage pipeline (segmentation, clustering, tokenization) is brittle to new anatomies; factual alignment and evaluator bias not fully controlled"),
  "semanticscholar:7031b9ff5e16543d4b79e860939822a72e242f71":
    dict(tags=["generative_process_redesign","heterogeneous_decomposition"],
         bottleneck="Data scarcity in medical MIL, especially missing classes and small cohorts, limits model training",
         open="GMM-derived recipes assume instance exchangeability and can overfit cluster geometry; privacy and fidelity of generated patients not formally guaranteed"),
  "semanticscholar:637116d7b417b239606b65a98a07d21ffabe879c":
    dict(tags=["self_supervised_signal_engineering","architectural_operator_substitution"],
         bottleneck="High-resolution exhaustive patch encoding is computationally prohibitive and misses global low-magnification cues",
         open="Distillation gap depends on teacher quality and resolution mismatch; low-res inference may lose fine morphological detail needed for some tasks"),
  "semanticscholar:78f985bbe31beb93e9089fb9d607528b2b73fbf4":
    dict(tags=["assumption_audit_and_pivot","architectural_operator_substitution","unify_into_shared_representation"],
         bottleneck="Implicit assumption that all modalities are equally reliable causes feature degradation in multimodal segmentation",
         open="Self-gated reliability is learned implicitly; no supervision or prior for true per-modality reliability, and multi-modality scope is fixed (RGB-D/T)"),
  "semanticscholar:b802a538f1631817901c363a778ee8ffdd2d6693":
    dict(tags=["outside_taxonomy"],
         bottleneck="Applying interpretable attention MIL to ESCC versus EAC subtyping with limited slide-level labels",
         open="Single retrospective cohort; external operating threshold was domain dependent and prospective multicenter validation with prespecified cutoff is required"),
  "semanticscholar:9a1a7cbaaf87f344fb0100b98a10b7e0d83b63be":
    dict(tags=["outside_taxonomy"],
         bottleneck="Explainable, annotation-free early screening of mild cognitive impairment from wearable EEG",
         open="Single-site 126-subject study; attention-based evidence attribution is correlational, not causal, and device/domain shift across EEG headsets is unaddressed"),
  "semanticscholar:cfe207c16a211357f87f94d07994778aa7892674":
    dict(tags=["architectural_operator_substitution","controlled_diagnostic_design"],
         bottleneck="Weak patch representations limit CLAM-based RCC subtype classification",
         open="Single-cohort TCGA study; external validation, calibration, domain-shift analysis, and expert region-level assessment are explicitly absent"),
  "semanticscholar:bca754d56cc3e2c8ce78cdda7fe05affcbf551a3":
    dict(tags=["heterogeneous_decomposition","architectural_operator_substitution"],
         bottleneck="Single-prototype class modeling fails to capture heterogeneous morphological patterns in oral SCC WSI",
         open="Relation modeling among prototypes is heuristic; interpretability claims are not rigorously evaluated against clinician judgment"),
  "semanticscholar:8e079ff2b1575c979a835c4a1c344e36054d1566":
    dict(tags=["heterogeneous_decomposition","architectural_operator_substitution"],
         bottleneck="Single prototypes under-represent compound morphological patterns in WSI classification",
         open="Abstract unavailable; compound prototype composition criteria and their robustness across datasets are not detailed"),
  "semanticscholar:e83f5ae41b0fff0a0ba6c1f53b40a17ddcecb458":
    dict(tags=["unify_into_shared_representation","heterogeneous_decomposition"],
         bottleneck="Text prompts lack pathological prior knowledge and VLM pretraining is resource-intensive for WSI classification",
         open="LLM-generated descriptive prompts can hallucinate; prototype grouping granularity and cross-center distribution shift are not fully controlled"),
  "semanticscholar:a83e67e5eb1dddfd01077ca996a879095d6dc25e":
    dict(tags=["self_supervised_signal_engineering","reframe_as_solvable_object"],
         bottleneck="Disentangling interpretable phenotypes from CLIP-derived pathology embeddings under weak supervision",
         open="Neuron selection is a linear readout of sparse autoencoder units; full semantic coverage of phenotypes and cross-model transfer are not established"),
  "semanticscholar:f67601a9f857d45c30995be9068b1cbb07e28b31":
    dict(tags=["assumption_audit_and_pivot","decompose_and_delegate"],
         bottleneck="Instance-relationship assumption is not explicitly modeled; bags may be related or unrelated",
         open="Representation selection subnetwork adds a learned gate but provides no principled criterion for when to trust instance dependencies"),
  "semanticscholar:a4696fe121023d502cedde1d25d68f9363162a60":
    dict(tags=["architectural_operator_substitution","structural_prior_encoding"],
         bottleneck="MIL models neglect channel-dimension variability of instance features in WSI classification",
         open="Channel-attention block interleaving is empirical; interaction with bag size and slide-level scale is not theoretically grounded"),
  "semanticscholar:a58954c430d4eb6113c1c6a2efebf6a27055ec3f":
    dict(tags=["unify_into_shared_representation","targeted_self_supervised_objective","self_supervised_signal_engineering"],
         bottleneck="Unsupervised slide representation learning ignores textual semantics available in pathology",
         open="Patch-text contrast relies on LLM-generated descriptions whose quality bounds the prototypes; parameter-free aggregation limits expressivity"),
  "semanticscholar:0efae40a166c10ee8c6126cbd1df4ebe670299fd":
    dict(tags=["controlled_diagnostic_design","assumption_audit_and_pivot"],
         bottleneck="No guidance on selecting pre-trained feature extractors to maximize WSI MIL performance",
         open="Findings are empirical across two datasets; mechanisms behind why SSL method and backbone depth dominate are not formally explained"),
  "semanticscholar:5b25cdc78ad437178d0231aecaa4d40402151b0d":
    dict(tags=["heterogeneous_decomposition","architectural_operator_substitution"],
         bottleneck="MIL aggregation models instance correlation but overlooks inherent instance diversity",
         open="Diversification via DPP is approximate; the interaction between global-vector count and bag content is not resolved"),
  "semanticscholar:6117e5e40af4a3eda6c68bb6a042981acf84d51e":
    dict(tags=["structural_prior_encoding","targeted_self_supervised_objective"],
         bottleneck="Foundation models omit global tissue spatial structure and local contextual relationships for tumor microenvironment analysis",
         open="Spatial encoding and losses are heuristic; gains are modest and survival/classification coupling across cancer types is not fully explained"),
  "semanticscholar:60d33d54adb5f7ad6cceb731fe9a1813ddf916a0":
    dict(tags=["heterogeneous_decomposition","targeted_self_supervised_objective","structural_prior_encoding"],
         bottleneck="Attention MIL struggles to differentiate between instances, causing tissue misidentification in WSI",
         open="Attribute scoring relies on supervised constraints that need tuning; pathology-adaptive feature fine-tuning cost and generalization are open"),
  "semanticscholar:b7f90d2612062562f0a7c782b229feda02957e76":
    dict(tags=["architectural_operator_substitution","structural_prior_encoding"],
         bottleneck="Spatial patch features fail to capture global dependencies in WSI classification",
         open="Frequency branch is hand-designed (FFT + Min-Max); fusion ratios and frequency-crop selection are empirical, not adaptive to task"),
  "semanticscholar:0546a93fadb0360955a3706e6a1d41548ab7eb28":
    dict(tags=["assumption_audit_and_pivot","architectural_operator_substitution","targeted_self_supervised_objective"],
         bottleneck="Inaccurate attention localization from weak supervision and imbalanced instance distribution in MIL",
         open="Attention modification and Mixup/Masking augmentations are heuristic; no guarantee of calibrated attention or robustness to severe imbalance"),
  "semanticscholar:b266a37852153d38149036eb5025df1564230546":
    dict(tags=["decompose_and_delegate","architectural_operator_substitution"],
         bottleneck="Excess tokens and undifferentiated local feature importance hurt transformer micro-expression recognition",
         open="Token selection thresholds and norm designs are dataset-tuned; small-scale dataset generalization remains fragile"),
  "semanticscholar:1bf9a3142d9529fe0b9eaa8ef289661db932269e":
    dict(tags=["structural_prior_encoding","algebraic_equivalence_unification","assumption_audit_and_pivot"],
         bottleneck="Deep MIL models violate the iff constraint, inflating metrics and hurting generalization",
         open="VSA encoding forces a specific prior but restricts expressivity; scaling VSA representations to gigapixel histology and large bags is untested"),
  "semanticscholar:bd185f06cc119ed7b1d2dc8e9cc16f2cba067901":
    dict(tags=["assumption_audit_and_pivot","reframe_as_solvable_object"],
         bottleneck="MIL learns spurious associations (e.g., color) that undermine WSI classification",
         open="Front-door adjustment assumes mediator completeness and correct graph structure; causal assumptions are untested against hidden confounders"),
  "semanticscholar:b9983575deeaea22825e9b602abffe825f3ba82f":
    dict(tags=["self_supervised_signal_engineering","decompose_and_delegate","heterogeneous_decomposition"],
         bottleneck="Privacy, data heterogeneity, and model heterogeneity in federated ovarian cancer WSI analysis",
         open="Patch-CAM distillation trades off privacy vs. utility; convergence and fairness across highly skewed site distributions are not fully characterized"),
  "semanticscholar:b93a8944980e56f42ba804a4bcd49a7e1ca5d570":
    dict(tags=["outside_taxonomy"],
         bottleneck="Manual gating in flow cytometry is labor-intensive and biased; MIL offers automated phenotype-associated cell selection",
         open="Attention-based cell subset identification is correlational and dataset-specific; rare-cell sensitivity and cross-platform transfer remain open"),
  "semanticscholar:52a276ebc6deede405ab3b8b28e0f1b829969043":
    dict(tags=["reframe_as_solvable_object","self_supervised_signal_engineering"],
         bottleneck="Attention-based explanations do not faithfully capture MIL decision mechanisms nor allow human intervention",
         open="Concept discovery via sparse autoencoder is unsupervised and concepts may be unstable; intervention robustness across slides is not established"),
  "semanticscholar:41d1cffa4c0b6100541a208f55008bd902a53e1b":
    dict(tags=["architectural_operator_substitution","targeted_self_supervised_objective"],
         bottleneck="MIL models neglect channel-dimension feature weights and suffer from imbalanced positive/negative data",
         open="Channel-attention weighting and augmentation balance are heuristic; single-dataset evidence (CAMELYON) limits generality"),
  "semanticscholar:f529b136f86a793b4ca2a6c2a782a3390a427925":
    dict(tags=["heterogeneous_decomposition","decompose_and_delegate","adapt_via_conditioning"],
         bottleneck="Prenatal ultrasound diagnosis requires standard-plane localization and lacks case-level modeling",
         open="Medical-knowledge feature selection and prototype prompts depend on expert priors; rare anomaly classes and multi-plane generalization remain open"),
  "semanticscholar:00f06cdbbd93f96deffa138d3f9baac54e3b0555":
    dict(tags=["assumption_audit_and_pivot","architectural_operator_substitution","structural_prior_encoding"],
         bottleneck="MIL scarcely models the data distribution itself (staining/acquisition variation) in WSI classification",
         open="Distribution re-calibration and VQ are heuristic; theoretical properties of the metric-loss bag separation assumption are not established"),
  "semanticscholar:cbd6bbb49883c368ba81e83233ba1fe57f3e34ad":
    dict(tags=["self_supervised_signal_engineering","decompose_and_delegate","generative_process_redesign"],
         bottleneck="Fixed-segment selection in weakly supervised video anomaly detection yields a biased classifier",
         open="Self-paced pseudo-label curriculum can reinforce initial classifier errors; selection schedule and threshold tuning are dataset-dependent"),
  "semanticscholar:98adae1623a6f67de4acccd1358e46d568cd925c":
    dict(tags=["unify_into_shared_representation","reframe_as_solvable_object"],
         bottleneck="Aligning gigapixel WSIs with scarce diagnostic captions for joint classification and captioning",
         open="Multi-task sharing may cause task interference; caption quality and hallucination control under limited WSI-caption pairs are not closed"),
  "semanticscholar:be1e219bdc60efe9149075df189dcc9396c465bd":
    dict(tags=["decompose_and_delegate","heterogeneous_decomposition"],
         bottleneck="Continual learning for MIL suffers catastrophic forgetting in single-cell hematologic diagnosis",
         open="Rehearsal exemplar selection is heuristic (attention + distance); privacy and growing memory across many incremental tasks are not addressed"),
  "semanticscholar:e64a031f900a1fb9cfc2c9604c72c3f7bbfe44f6":
    dict(tags=["reframe_as_solvable_object","self_supervised_signal_engineering","decompose_and_delegate"],
         bottleneck="Instance-level prediction is underexplored and unreliable in bag-label-only MIL for WSI",
         open="Counterfactual sub-bag assessment is heuristic; pseudo-label quality and error propagation into bag prediction are not bounded"),
  "semanticscholar:091891f1801ed4b9866b1063752e0302249bd9fd":
    dict(tags=["decompose_and_delegate","architectural_operator_substitution"],
         bottleneck="MIL lacks an efficient 3D feature encoder and representative instance selection for weak CT cues (PD-L1)",
         open="2.5D encoder transfers 2D knowledge heuristically; top-K selection and clinical deployment on varied CT protocols remain open"),
  "openalex:W4404879644":
    dict(tags=["assumption_audit_and_pivot"],
         bottleneck="Conventional attention-based MIL may be challenged on its aggregation assumptions for WSI classification",
         open="Abstract unavailable; whether the challenge yields a principled alternative or only an empirical counterexample is not documented"),
  "openalex:W4409488923":
    dict(tags=["controlled_diagnostic_design","self_supervised_signal_engineering"],
         bottleneck="No established clinical benchmark for comparing public self-supervised pathology foundation models",
         open="Benchmark covers selected tasks/organs and centers; model ranking may shift with new tasks, stains, or deployment conditions"),
  "openalex:W4410718818":
    dict(tags=["architectural_operator_substitution","structural_prior_encoding"],
         bottleneck="Aggregating local and global tissue spatial relationships across WSI tiles for prognosis",
         open="GNN+Mamba combination has the largest parameter count; the marginal contribution of each component and scalability to full gigapixel slides are not fully isolated"),
  "openalex:W4404349892":
    dict(tags=["architectural_operator_substitution","reframe_as_solvable_object"],
         bottleneck="Transformer complexity and limited dataset sizes hinder predicting gene expression profiles from WSIs",
         open="Linearized attention trades off some expressivity; gene-level prediction noise and transfer to unseen cancer types are not fully resolved"),
  "openalex:W4407264768":
    dict(tags=["structural_prior_encoding","heterogeneous_decomposition","architectural_operator_substitution"],
         bottleneck="Capturing multi-scale tissue structure and attention guidance for meningioma WHO grading",
         open="Abstract unavailable; graph construction and multi-scale fusion parameters are not documented, limiting reproducibility assessment"),
  "openalex:W4404201271":
    dict(tags=["structural_prior_encoding","architectural_operator_substitution"],
         bottleneck="Positional information loss limits transformer-based MIL for histopathology WSI classification",
         open="Abstract unavailable; choice of positional encoding and interaction with attention pooling are not detailed"),
  "openalex:W4412690552":
    dict(tags=["reframe_as_solvable_object","heterogeneous_decomposition"],
         bottleneck="Deep models for skin lesion diagnosis lack interpretable edge and color-texture features and precise heatmaps",
         open="Bag-of-local-features reconstruction is hand-designed; clinical validation and generalization across skin tones are not established"),
  "openalex:W4404301943":
    dict(tags=["architectural_operator_substitution","structural_prior_encoding"],
         bottleneck="MIL fails to capture interdependence among patches and overfits under weak slide-level labels",
         open="Dual-attention spatial+channel modeling is validated only on Camelyon16; generalizability to other organs and staining protocols is open"),
  "openalex:W4415017449":
    dict(tags=["outside_taxonomy"],
         bottleneck="Triple-negative breast cancer identification and prognosis prediction from H&E WSIs across a multicentre cohort",
         open="Multicentre retrospective design; prospective validation, calibration for different scanners, and regulatory/clinical deployment pathways remain open"),
  "openalex:W4415667207":
    dict(tags=["decompose_and_delegate","architectural_operator_substitution"],
         bottleneck="Detecting, localizing, and staging breast cancer lymph node metastases from gigapixel WSIs",
         open="Selective neighborhood attention selection is heuristic; external cohort and multi-center generalization beyond CAMELYON are limited"),
  "openalex:W4403780638":
    dict(tags=["structural_prior_encoding","decompose_and_delegate","reframe_as_solvable_object"],
         bottleneck="Loss of global spatial context in MIL due to independent patch extraction",
         open="SAM-guided masking and pseudo-bag augmentation depend on segmentation quality; method validated on limited datasets and class imbalance mitigation is heuristic"),
  "openalex:W4410886066":
    dict(tags=["architectural_operator_substitution","assumption_audit_and_pivot"],
         bottleneck="Attention-based MIL is ineffective for modeling global context in WSI HRD prediction",
         open="Transformer global context is validated mainly on HRD/gene mutation endpoints; calibration and interpretability of sufficient/representative selection are not fully shown"),
  "openalex:W4409483171":
    dict(tags=["architectural_operator_substitution","heterogeneous_decomposition"],
         bottleneck="Deep models for gastric cancer classification lack interpretability, adaptability, and noise sensitivity",
         open="Multi-channel attention is validated on patch-level image datasets, not gigapixel WSIs; interpretability is not formally evaluated"),
  "openalex:W4409369909":
    dict(tags=["adapt_via_conditioning","unify_into_shared_representation","heterogeneous_decomposition"],
         bottleneck="Incremental WSI classification cannot efficiently preserve prior knowledge; static MIL must retrain on all data",
         open="Prototype and VLM-based rehearsal reduces but does not eliminate forgetting; class order and long-horizon incremental scenarios are not deeply characterized"),
  "openalex:W4409599711":
    dict(tags=["outside_taxonomy"],
         bottleneck="Automated Nottingham grading of breast cancer from H&E WSIs using foundation-model features",
         open="TCGA-only training with limited external validation; grade distribution imbalance and inter-observer ground truth variability are not resolved"),
  "openalex:W4406260040":
    dict(tags=["architectural_operator_substitution","structural_prior_encoding"],
         bottleneck="Linear-complexity global instance dependency modeling without destroying topology in gigapixel WSI MIL",
         open="Topology-aware scanning serialization may lose some graph structure; scaling to very large graphs and survival tasks is underexplored"),
  "openalex:W4411300911":
    dict(tags=["architectural_operator_substitution","structural_prior_encoding"],
         bottleneck="Single-scan Mamba limits context capture for WSI MIL classification",
         open="Abstract unavailable; multi-scan redundancy/overhead trade-off and aggregation of multiple scans are not detailed"),
  "openalex:W4413019637":
    dict(tags=["assumption_audit_and_pivot","architectural_operator_substitution","generative_process_redesign"],
         bottleneck="Attention-only instance aggregation constrains MIL to local optima and may overlook key regions",
         open="Adversarial intervention on attention is heuristic; GAN training instability and the benefit over simpler regularization are not fully characterized"),
  "openalex:W4402481765":
    dict(tags=["targeted_self_supervised_objective","heterogeneous_decomposition"],
         bottleneck="Learning discriminative multi-scale instance representations for WSI classification",
         open="Abstract unavailable; contrastive sampling strategies across scales and computational cost are not documented"),
  "openalex:W4410950486":
    dict(tags=["heterogeneous_decomposition","unify_into_shared_representation"],
         bottleneck="Integrating global and local features for MIL-based WSI classification",
         open="Abstract unavailable; interaction between global/local streams and robustness to scale mismatch are not detailed"),
  "openalex:W4414373981":
    dict(tags=["architectural_operator_substitution"],
         bottleneck="Attention direction (top-down vs bottom-up) in MIL for WSI analysis",
         open="Abstract unavailable; whether top-down attention resolves attention concentration or only reorders it is not documented"),
  "openalex:W4403727496":
    dict(tags=["architectural_operator_substitution","reframe_as_solvable_object"],
         bottleneck="Selective state space models are defined for 1D sequences, limiting multi-dimensional data modeling",
         open="Abstract unavailable; scan ordering for arbitrary ND data and computational overhead for high-dimensional inputs are not documented"),
  "openalex:W4404169180":
    dict(tags=["outside_taxonomy"],
         bottleneck="Weakly supervised BCC detection in Mohs surgical sections with attention-map localization",
         open="External dataset required no fine-tuning but sensitivity/false-positive trade-offs on edge cases; prospective clinical workflow validation remains open"),
  "openalex:W4411101651":
    dict(tags=["unify_into_shared_representation","heterogeneous_decomposition","adapt_via_conditioning"],
         bottleneck="Weakly supervised multimodal classification must combine visual features with pathological knowledge despite staining variability",
         open="Text prototypes are expert-defined and may not generalize across centers; dynamic prototype refinement stability is not deeply analyzed"),
  "openalex:W4410186204":
    dict(tags=["heterogeneous_decomposition","structural_prior_encoding","decompose_and_delegate"],
         bottleneck="Integrating slide-level and noisy instance-level labels for Gleason grading in mixed MIL",
         open="Hierarchical attention suppresses noisy labels heuristically; robustness to annotation noise levels and multi-center data is not established"),
  "arxiv:2603.09953v1":
    dict(tags=["self_supervised_signal_engineering","reframe_as_solvable_object"],
         bottleneck="Slide-level MIL ignores inter-annotator disagreement (slide difficulty) during prostate cancer grading",
         open="WSD relies on a non-expert annotator whose definition may not transfer; weighting schemes are empirical and effect on downstream calibration untested"),
  "arxiv:2605.16392v1":
    dict(tags=["reframe_as_solvable_object","structural_prior_encoding","assumption_audit_and_pivot"],
         bottleneck="MIL projection layer is a morphology-only bottleneck that misses molecular state governing biomarker/survival endpoints",
         open="Requires paired spatial transcriptomics during training; cross-tissue generalization of molecular anchors and long-run biomarker coverage are open"),
  "arxiv:2608.11607v1":
    dict(tags=["reframe_as_solvable_object","structural_prior_encoding","decompose_and_delegate"],
         bottleneck="Foreground masks can form incorrect instance sets (duplicate/fragmented/merged) while preserving pixel overlap",
         open="Complete relational path is evaluated on limited seeds; stable cross-domain transfer to new surgical domains and component-specific effects remain unproven"),
  "arxiv:2608.15970v1":
    dict(tags=["controlled_diagnostic_design","assumption_audit_and_pivot"],
         bottleneck="Patch selector changes at deployment alter the evidence seen by WSI-MIL even at fixed patch counts",
         open="Isolates selector response from case mix but does not fix it; how to design selectors that preserve evidence across deployment conditions is left open"),
  "arxiv:2608.14759v1":
    dict(tags=["adapt_via_conditioning","decompose_and_delegate"],
         bottleneck="Instance selection modules for WSI MIL require additional training and retraining",
         open="Training-free selection is a heuristic over frozen features; multi-view ensemble increases cost and the selection criterion is not theoretically grounded"),
  "arxiv:2607.22687v2":
    dict(tags=["controlled_diagnostic_design","architectural_operator_substitution"],
         bottleneck="Aggregator choice constrains interpretability and performance of foundation-model patch tokens for volumetric classification",
         open="Findings are specific to KiTS23 and DINOv3 features; an interpretability-performance trade-off for prototype heads is exposed but not resolved"),
  "arxiv:2604.17254v1":
    dict(tags=["reframe_as_solvable_object","decompose_and_delegate"],
         bottleneck="Massive WSI size and tissue heterogeneity make full-instance processing computationally prohibitive",
         open="Subsampling via MLE makes assumptions about instance sampling that may not hold under real tissue heterogeneity; robust to mis-specification but not fully general"),
  "arxiv:2605.12575v1":
    dict(tags=["controlled_diagnostic_design","decompose_and_delegate","assumption_audit_and_pivot"],
         bottleneck="Attention scores are misused as post-hoc explanations; compact model-sufficient rationales are not characterized",
         open="Measures selection headroom but does not fix selection-saturation regimes; rationale readout adds training and is backbone-dependent"),
  "arxiv:2608.15353v1":
    dict(tags=["decompose_and_delegate","structural_prior_encoding"],
         bottleneck="End-to-end WSI report generation obscures contributions/failures of recognition, reasoning, and language generation",
         open="Organ-conditioned graph routing improves reasoning but organ selection under domain shift remains a bottleneck; language hallucination is not fully controlled"),
  "arxiv:2603.16423v1":
    dict(tags=["architectural_operator_substitution","assumption_audit_and_pivot"],
         bottleneck="Mamba's recurrent unidirectional scanning limits non-causal interactions and is slow at short token lengths",
         open="Patch swapping and batch folding are engineering fixes; no unified theory of optimal scan design for 2D vision, and short-sequence efficiency remains task-dependent"),
  "arxiv:2608.22066v1":
    dict(tags=["self_supervised_signal_engineering","decompose_and_delegate"],
         bottleneck="Exhaustive foundation-model inference on every foreground tile is wasteful when attention concentrates on a subset",
         open="PriorNet fidelity to teacher attention depends on the teacher; top-K selection is fixed and selection errors can drop critical tiles"),
  "arxiv:2605.17456v1":
    dict(tags=["assumption_audit_and_pivot","reframe_as_solvable_object","decompose_and_delegate"],
         bottleneck="Attention weights conflate evidence with classification, yielding insufficient/unnecessary/unrecoverable evidence subsets",
         open="Explicit S/N/R objectives are proxies; grounding and threshold-plus-repair recovery remain heuristic across backbones"),
  "arxiv:2606.23494v1":
    dict(tags=["unify_into_shared_representation","adapt_via_conditioning"],
         bottleneck="Transferring 2D foundation VLM representational power to 3D CT with minimal annotation reliance",
         open="LLM-extracted structured labels inherit LLM noise; uncertainty-aware fusion and dual-stream consistency on rare pathologies are not fully validated"),
  "arxiv:2606.06458v1":
    dict(tags=["adapt_via_conditioning","reframe_as_solvable_object","generative_process_redesign"],
         bottleneck="MIL algorithms struggle in low-label regimes; flexible models overfit and rigid ones fail to adapt",
         open="Synthetic-data pretraining may misalign with real bag distributions; in-context learner capacity and out-of-distribution bags are not fully characterized"),
  "arxiv:2603.20386v1":
    dict(tags=["structural_prior_encoding","targeted_self_supervised_objective"],
         bottleneck="MIL treats patches as exchangeable, overlooking spatial and topological tissue structure",
         open="Jigsaw regularization is heuristic; benefit varies by cancer type and interaction with graph construction choices is not fully isolated"),
  "arxiv:2605.17719v1":
    dict(tags=["decompose_and_delegate","architectural_operator_substitution","structural_prior_encoding"],
         bottleneck="Pixel-wise scanning disrupts local 2D structure and directional fusion is not adaptive in Mamba segmentation",
         open="MoE directional fusion adds parameters and routing overhead; generality across segmentation tasks beyond polyps/skin is limited"),
  "arxiv:2608.08374v2":
    dict(tags=["assumption_audit_and_pivot","structural_prior_encoding","architectural_operator_substitution"],
         bottleneck="Local spatial redundancy in pathology weakens subtle diagnostic deviations in self-attention",
         open="Redundancy axis estimation is local and head-wise; gain is small and the mechanism is validated only on TCGA cohorts"),
  "arxiv:2604.16362v1":
    dict(tags=["generative_process_redesign","reframe_as_solvable_object"],
         bottleneck="Instance-level augmentation fails to capture intra-bag dependencies in representation-space MIL data",
         open="Flow-matching set generation is class-conditioned and scale-conditioned but not guaranteed to preserve task-relevant statistics; privacy guarantees unquantified"),
  "arxiv:2604.07298v1":
    dict(tags=["decompose_and_delegate","relax_discrete_search_to_continuous","structural_prior_encoding"],
         bottleneck="Unconstrained MoE routing collapses utilization in WSI MIL, reverting to a near-single-pathway solution",
         open="Entropic OT routing is capacity-constrained but optimal transport cost and expert specialization quality trade-offs are not deeply analyzed"),
  "arxiv:2608.14757v1":
    dict(tags=["structural_prior_encoding","architectural_operator_substitution","decompose_and_delegate"],
         bottleneck="Vision-only selective state-space dynamics misallocate evidence accumulation in large sparse WSIs",
         open="Knowledge modulation relies on LLM-generated vocabularies that can be noisy; parameter and compute overhead of vocabulary retrieval is not fully quantified"),
  "arxiv:2606.12126v1":
    dict(tags=["unify_into_shared_representation","reframe_as_solvable_object"],
         bottleneck="Patient-level supervision misaligns with slide-level MIL, causing unstable optimization for patient-level prediction",
         open="Anchor-guided evidence accumulation is heuristic; evidence integration across heterogeneous WSIs per patient and rare-disease cohorts remain open"),
  "arxiv:2603.22074v1":
    dict(tags=["reframe_as_solvable_object","decompose_and_delegate"],
         bottleneck="Time series classification struggles with variable length and high dimensionality; MIL offers interpretable bags of subseries",
         open="Hoeffding tree restricts to axis-aligned splits; deep temporal features and very large bag counts are not supported"),
  "arxiv:2606.31100v1":
    dict(tags=["structural_prior_encoding","reframe_as_solvable_object"],
         bottleneck="Flat label classification contradicts the hierarchical coarse-to-fine nature of clinical WSI diagnosis",
         open="Multi-granularity text generation can still drift off-taxonomy; generation cost and fine-grained class granularity limits are not fully explored"),
  "arxiv:2603.06938v1":
    dict(tags=["architectural_operator_substitution","decompose_and_delegate","algebraic_equivalence_unification"],
         bottleneck="Applying MoE to SSM token mixers multiplies the cost of the recurrent state update",
         open="Parameter-space MoE shows slightly better performance but with latency slowdown; scaling laws and expert specialization quality are not deeply characterized"),
  "arxiv:2606.20338v1":
    dict(tags=["outside_taxonomy"],
         bottleneck="Clip-level labels are unsuitable for frame-level stuttering classification and segmentation",
         open="MIL on audio is validated on limited datasets; frame-level segmentation granularity and robustness to speaker/acoustic variability remain open"),
  "arxiv:2606.07590v1":
    dict(tags=["self_supervised_signal_engineering","targeted_self_supervised_objective","controlled_diagnostic_design"],
         bottleneck="Mismatch between slide-level supervision and patch-level pretraining data construction for pathology foundation models",
         open="Pseudo-label mining inherits MIL attention noise; scored-pool curation effects on downstream tasks are shown to be controllable but not optimized"),
  "arxiv:2607.27274v2":
    dict(tags=["assumption_audit_and_pivot","self_supervised_signal_engineering","targeted_self_supervised_objective"],
         bottleneck="Inherited instance labels assume all EEG instances carry equally reliable diagnostic evidence",
         open="Decoupled pretraining is tuned for EEG; variance/covariance regularization and feature-retention hyperparameters are dataset-specific"),
  "arxiv:2605.22031v1":
    dict(tags=["structural_prior_encoding","decompose_and_delegate","architectural_operator_substitution"],
         bottleneck="Unrolled MRI reconstruction treats persistent resident-carrier and update-dependent non-resident evidence uniformly in Mamba stages",
         open="Ownership routing is hand-specified per stage; generalization to other unrolled solvers and the optimal state-ownership split are not formalized"),
  "arxiv:2604.12100v1":
    dict(tags=["assumption_audit_and_pivot","controlled_diagnostic_design","heterogeneous_decomposition"],
         bottleneck="Slide-level MIL is underconstrained, erasing anatomical structure by mismatching supervision scale to clinical reasoning scale",
         open="Shows anatomical context is an independent generalization axis but does not close the best supervision-mixing schedule; multi-organ transfer is untested"),
  "arxiv:2605.26355v1":
    dict(tags=["architectural_operator_substitution","structural_prior_encoding","decompose_and_delegate"],
         bottleneck="Standard attention treats all tokens as equally salient and all positions as equally local",
         open="Superadditivity finding is on a single corpus (TinyShakespeare); energy salience and wavelet locality generalization to large-scale vision/text is unproven"),
  "arxiv:2603.20074v1":
    dict(tags=["architectural_operator_substitution","structural_prior_encoding"],
         bottleneck="Fixed multi-directional SSM traversal introduces redundancy and distorts 2D spatial relationships in vision",
         open="Multi-filter scan design and adaptive weighting are empirical; theoretical characterization of scan redundancy is not provided"),
  "arxiv:2608.02803v1":
    dict(tags=["reframe_as_solvable_object","decompose_and_delegate"],
         bottleneck="ABMIL attention maps give only local where-looks explanations, not which histological features drive predictions",
         open="Concept dictionary coverage is fixed at 25 concepts and may miss domain-specific morphology; cohort-level aggregates are descriptive, not causal"),
  "arxiv:2606.09453v1":
    dict(tags=["controlled_diagnostic_design","architectural_operator_substitution","targeted_self_supervised_objective"],
         bottleneck="Uncertainty over whether H&E WSIs carry prognostic signal beyond Gleason grade, confounded by improper checkpoint selection",
         open="Rigorous benchmark but single-dataset (TCGA-PRAD); grade-disentanglement improves BCR but generalization to other cancers and endpoints is untested"),
  "arxiv:2608.19813v1":
    dict(tags=["structural_prior_encoding","architectural_operator_substitution","reframe_as_solvable_object"],
         bottleneck="Unconstrained SSM state evolution causes representational drift, losing fidelity to local features in medical images",
         open="Physics-constrained formulation is a learned potential with no guarantee of global stability; validated on four datasets with limited diversity"),
}

def main():
    data = load_json('/mnt/data/minhtt/Gmmamba_ours/ideaspark_run/wsi-mil-learned-routing/phase0/lit_results.json')
    ids_in_json = [d['paper_id'] for d in data]
    ann_ids = set(ANN.keys())

    missing_ann = set(ids_in_json) - ann_ids
    extra_ann = ann_ids - set(ids_in_json)
    if missing_ann:
        print(f"WARNING: papers missing annotation: {missing_ann}")
    if extra_ann:
        print(f"WARNING: annotations with no paper: {extra_ann}")

    rows = []
    for d in data:
        pid = d['paper_id']
        a = ANN[pid]
        tags = ', '.join(a['tags'])
        rows.append({
            'paper_id': pid,
            'year_month': d.get('year_month', ''),
            'venue': clean_venue(d.get('venue', '')),
            'title': d['title'],
            'tags': tags,
            'bottleneck': a['bottleneck'],
            'open': a['open'],
            'resolves': a.get('resolves', ''),
            'retrieved_via': d.get('retrieved_via', ''),
        })

    lines = []
    lines.append('| paper_id | year_month | venue | title | ideation pattern tags | bottleneck this paper targets | open issue / unresolved gap | resolves_problem | retrieved_via |')
    lines.append('| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    esc = lambda s: (s or '').replace('|', '\\|').replace('\n', ' ').replace('\r', ' ')
    for r in rows:
        lines.append(f"| {esc(r['paper_id'])} | {esc(r['year_month'])} | {esc(r['venue'])} | {esc(r['title'])} | {esc(r['tags'])} | {esc(r['bottleneck'])} | {esc(r['open'])} | {esc(r['resolves'])} | {esc(r['retrieved_via'])} |")

    table = '\n'.join(lines)
    out_path = '/mnt/data/minhtt/Gmmamba_ours/ideaspark_run/wsi-mil-learned-routing/phase0/lit_table.md'
    with open(out_path, 'w') as f:
        f.write(table)
    print(f"Written {len(rows)} rows to {out_path}")

    # Verification
    ids_in_table = set(r['paper_id'] for r in rows)
    print(f"Coverage: table={len(ids_in_table)} json={len(ids_in_json)} match={ids_in_table == set(ids_in_json)}")
    assert ids_in_table == set(ids_in_json), "1:1 coverage FAILED"

    from collections import Counter
    pc = Counter()
    ot = 0
    for r in rows:
        for p in r['tags'].split(', '):
            p = p.strip()
            if p == 'outside_taxonomy':
                ot += 1
            elif p:
                pc[p] += 1
    print("\nPattern distribution (paper-tag incidences):")
    for k in sorted(pc):
        print(f"  {k}: {pc[k]}")
    print(f"  outside_taxonomy: {ot}")
    print(f"\nPapers with resolves_problem: {sum(1 for r in rows if r['resolves'])}")

if __name__ == '__main__':
    main()