# Mitigating Batch Effects in Histopathology via Language-Mediated Robust Embedding Generation

paper_id: dblp:journals/corr/abs-2606-28697
tier: H
source_used: html_arxiv
warning: none

## Intro

Pathology foundation models (PFMs), pre-trained on large-scale unannotated histology data, have reshaped computational pathology by enabling diverse downstream clinical and scientific tasks. State-of-the-art PFMs are primarily vision encoders trained via self-supervised learning on hematoxylin-and-eosin (H&E) whole-slide images (WSIs)
[
12
,
78
,
52
,
86
,
48
]
. Beyond patch-level encoders, PFMs integrate slide-level context through attention-based multiple instance learning or hierarchical transformers that aggregate patch embeddings into whole-slide representations
[
75
,
72
,
77
,
20
]
. Multimodal extensions integrate additional stains
[
21
,
33
]
, molecular profiles
[
79
,
72
]
, or paired image-text data
[
47
,
76
]
. Pairing these encoders with large language models (LLMs) powers generative systems such as PathChat+
[
11
]
, SlideChat
[
13
]
, and PRISM2
[
66
]
. Collectively, these capabilities position PFMs as a transformative tool for applications such as tissue classification, disease subtyping, and survival analysis, with promising potential for supporting clinical decision-making and advancing precision medicine in pathology.
Yet PFMs are susceptible to batch effects, which are non-biological artifacts linked to tissue source institutions (TSIs)
[
32
,
40
,
16
,
41
]
that commonly arise from variations in tissue fixation, processing, staining, and scanner hardware
[
31
,
10
]
. Recent studies highlight the deleterious impact of these batch effects, showing that TSI signatures in modern PFMs (including their newer iterations) can dominate embedding geometry, create bias in downstream tasks, and harm out-of-distribution performance, even despite traditional stain normalization
[
44
,
16
,
3
]
. These artifacts can correlate with disease severity or other clinical variables, making TSI-specific signatures difficult to disentangle from biological signals. Consequently, state-of-the-art PFMs encode TSI information more strongly than biomedical attributes such as disease status
[
16
,
41
]
, leading to inflated accuracy estimates via site-specific shortcuts
[
32
]
and causing real-world failure under clinical distribution shifts. Such failures propagate clinical bias when institutional signatures are associated with clinical variables of interest
[
17
]
, and risk unsafe generalization across different labs and devices in high-stake medical settings
[
44
,
3
]
. For example, artifact-dominated embeddings can cause image retrieval systems to return cases based on staining similarity rather than morphology, and can undermine multimodal learning framework that integrates histology images with other tissue modalities (e.g. spatial transcriptomics), where biologically coherent representations across slides is essential
[
56
,
34
]
. Despite these risks and obstacles caused by batch effects, many studies in computational pathology continue to benchmark PFMs using data from a single source institution, providing limited evaluation of their generalizability across TSIs. Mitigating batch effects and assessing their effects on pathology models is therefore critical for generalizable and safe deployment.
Various techniques have been developed to mitigate batch effects in histology images. These solutions primarily rely on color normalization
[
60
,
50
,
71
]
and augmentation strategies that broaden model exposure to stain variability
[
67
,
51
]
. However, as these pixel-level remedies cannot remove higher-order artifacts introduced by tissue processing and scanner hardware, TSI signatures persist in learned representations of most PFMs
[
39
,
40
]
.
To overcome the limitations of existing PFMs and batch effect correction methods, we developed the General-purpose LLM-Mediated Pathology model (GLMP) (
Figure 1
). In contrast to standard PFMs that map a histology image patch directly to a numeric feature vector, our approach generates an intermediate textual description of given histology image patches using a pretrained general-purpose MLLM (e.g. Gemini 2.5 Pro
[
15
]
). A structured prompt guides the MLLM to describe only biological characteristics, such as cellular morphology and tissue architecture, and filter out non-biological information, such as stain colors and image brightness. The resulting text is then encoded into a final embedding using a pretrained general-purpose text encoder. Rather than directly assessing the clinical accuracy of the intermediate text, we measure the utility of our text-mediated model by the performance of the final embeddings on various downstream tasks. This work demonstrates that compared with existing PFMs, GLMP prioritizes genuine biological differences in tissues over artificial technical artifacts due to TSIs, yielding more robust and consistent feature representations for downstream analysis.
Figure 1
:
The GLMP framework. Instead of directly encoding a histology image patch, GLMP first uses a pathology foundation model (e.g. Virchow2) to cluster patches in a whole-slide image into histology clusters. An MLLM (e.g. Gemini 2.5 Pro) then generates a text description of each cluster’s biological content, which is converted into a cluster-level embedding by a text encoder (e.g. Gemini Embedding). The final, unique embedding for each patch is then computed as a weighted average of these cluster-level embeddings, where the weights are proportional to soft cluster memberships.

## Method

We introduce GLMP, a pathology model designed to generate generalizable patch-level histology embeddings that are robust to batch effects (
Figure 1
). In contrast to standard vision-only PFMs, GLMP leverages an MLLM to derive text representations that serve as a middleman between the image patch and the numeric embedding.
First, after partitioning a WSI into patches of size
128
×
128
​
μ
​
m
2
128\times 128\,\mu\mathrm{m}^{2}
(approximately
256
×
256
256\times 256
pixels under
20
×
20\times
magnification) using a non-overlapping sliding window, GLMP employs a PFM (Virchow2
[
86
]
in our implementation) to perform a within-sample clustering. This process identifies a set of distinct histology clusters and makes the analysis scalable by enabling the selection of a manageable subset of patches for MLLM prompting.
We then use an MLLM (Gemini 2.5 Pro
[
15
]
in our implementation) to generate text descriptions for the clusters of image patches. Guided by a single structured prompt per WSI (
Suppl. J.1
), the MLLM generates a distinct output for each of the histology clusters. This process directs the model to focus on histopathologic features that are relevant to the underlying biological characteristics, yielding semantic descriptions that minimize non-biological, TSI-specific artifacts (see
Suppl. K
for examples).
These cluster-level descriptions are processed by a text encoding model (Gemini Embedding
[
43
]
in our implementation) to produce a core embedding for each cluster. Patch-level PFM features are used to calculate soft-membership scores via a temperature-scaled softmax over cosine similarities between patch embeddings and cluster centroids. The final, unique embedding for each individual patch is then computed as a weighted sum of cluster embeddings. See
Suppl. A
for the technical details of the full workflow.
