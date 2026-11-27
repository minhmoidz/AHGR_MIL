# Misanthrope: A Privacy-Preserving Keypoint Detector

paper_id: arxiv:2608.23012v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Finding correspondences across images is a fundamental task in computer vision. It sits at the core of many traditional geometric computer vision tasks and downstream applications spanning from Simultaneous Localization and Mapping (SLAM)
[
1
,
27
]
to Visual Localization
[
31
,
35
]
, and beyond
[
57
]
.
A traditional image matching pipeline consists of three steps: keypoint detection, keypoint description (i.e., local feature extraction), and finally local feature matching. While the threat to privacy that images pose is apparent and is actively regulated
[
4
,
52
]
, modern
inversion attacks
[
14
,
40
,
10
,
56
]
have shown that sparse image features similarly constitute a threat to privacy by revealing the contents of the image from which the features have been extracted or the scene in which they have been embedded. A model capable of revealing scene contents from Structure from Motion (SfM) point clouds poses a significant privacy threat to any Visual Localization system reliant on such a map representation
[
45
]
.
The Visual Localization community has responded to these attacks with obfuscation-based strategies that modify the 3D structure of SfM maps to resist inversion while aiming to preserve localization performance
[
34
,
49
,
32
]
. However, this line of defense is increasingly fragile: newer inversion methods have demonstrated successful attacks against several of these obfuscated representations
[
7
,
8
]
.
Fundamentally, obfuscation-based approaches treat all scene content as uniformly private, which necessitates non-standard map representations that are incompatible with keypoint-based pipelines
[
45
,
31
]
, and reduces localization accuracy
[
49
,
34
,
37
,
32
]
. This assumption holds in settings such as private residences or industrial facilities, where the scene itself is sensitive. However, it does not hold in general. In many practical deployment settings, such as outdoor urban environments or tourist landmarks, the scene geometry required for localization is inherently public, and privacy-sensitive content is limited to semantically distinct elements within it, most notably people. In these settings, detection and redaction of private data at the image level prior to feature detection is already common practice
[
20
]
, often as a requirement by law
[
4
,
52
]
.
We argue that—where private and localizable content are separable—a more effective strategy is to prevent privacy-sensitive features from being produced in the first place, rather than to obfuscate the entire representation after the fact. Crucially, people also act as visual distractors that degrade matching performance, meaning that a detector that avoids them confers a localization benefit alongside the privacy one.
However, existing keypoint detectors are not designed to avoid people. Naïve attempts to filter keypoints on people using a separate segmentation network are sound but computationally expensive and introduce additional latency, which is particularly problematic for edge devices, where a fixed computational budget means any segmentation network comes at the expense of the feature extractor itself.
To overcome these shortcomings, we introduce Misanthrope: a keypoint detector trained via a novel, privacy-directed self-distillation
[
36
]
scheme that avoids detecting keypoints on people. In particular, we leverage DeDoDe
[
16
]
—a pre-trained state-of-the-art model for local feature extraction—as a teacher. Its keypoint predictions on the large-scale COCO dataset
[
28
]
are filtered using semantic person masks, creating a privacy-aware supervisory signal. An identical student network is then trained to replicate this filtered output, teaching it to detect robust keypoints while inherently avoiding people (Figure
1
). This removes the need to deploy a separate segmentation network at inference time, streamlining the pipeline and reducing latency on edge devices compared to techniques that redact private information at the image level before feature extraction.
In this work, we make the following contributions:
i.
To the best of our knowledge, we provide the first demonstration that individuals can be re-identified from imagery reconstructed via inversion attacks on sparse features.
ii.
We propose Misanthrope, a keypoint detector trained via privacy-directed self-distillation that avoids detecting features on people at inference time, without requiring a separate segmentation module.
iii.
We show that avoiding keypoints on people simultaneously strengthens privacy and improves matching, achieving top results among sparse feature extractors on 7 out of 9 scenes in the Image Matching Challenge 2021 (IMC2021) Phototourism benchmark
[
25
]
.

## Method

3.1
Overview
We propose a simple, yet effective, training procedure for a keypoint detector that inherently avoids detecting features on people, thus mitigating privacy leakage at the source. Our approach, Misanthrope, is based on self-distillation: a student network is trained to mimic a teacher’s predictions while avoiding regions semantically identified as people.
Crucially, the detector architecture remains unchanged, and our approach modifies only the training supervision. This allows any existing detector to be adapted into a privacy-aware variant with minimal implementation changes. In this work we use DeDoDe
[
16
]
as the base model: its separate detector and descriptor networks allow us to retrain only the detector while leaving the descriptor untouched. For architectures where the keypoint detector and descriptor heads are attached to a single backbone, such as
[
42
,
13
,
58
,
51
]
, the distillation scheme would need to be extended to fine-tune the detections while maintaining the original descriptors, which is beyond the scope of this work.
3.2
Teacher-Student Distillation with Semantic Filtering
We adopt the DeDoDe
[
16
]
detector for both teacher and student networks. Let
I
I
be an input image and
M
M
its corresponding semantic mask, where
M
⁡
(
p
)
=
1
M(\mathrm{p})=1
if the pixel
p
\mathrm{p}
belongs to a person and
0
0
otherwise. Let
T
⁡
(
I
,
θ
T
)
∈
ℝ
H
×
W
T(I;\theta_{T})\in\mathbb{R}^{H\times W}
denote the teacher’s keypoint activation map for the image
I
I
given the teacher parameters
θ
T
\theta_{T}
. The activation map indicates the likelihood of a pixel being a keypoint.
Our training procedure consists of the following steps:
1.
Teacher prediction:
For each input image
I
I
, we calculate the teacher’s keypoint probability map
P
T
​
(
I
,
θ
T
)
=
softmax
⁡
(
T
⁡
(
I
,
θ
T
)
)
P_{T}(I;\theta_{T})=\mathrm{softmax}(T(I;\theta_{T}))
, where the softmax is taken over all spatial locations, yielding a distribution over pixels.
2.
Semantic masking:
We then element-wise zero out the probabilities in regions corresponding to people:
P
T
′
​
(
I
,
θ
T
,
M
)
​
(
p
)
=
{
P
T
​
(
I
,
θ
T
)
​
(
p
)
,
if
​
M
​
(
p
)
=
0
0
,
if
​
M
​
(
p
)
=
1
P_{T}^{\prime}(I;\theta_{T};M)(\mathrm{p})=\begin{cases}P_{T}(I;\theta_{T})(\mathrm{p}),&\text{if }M(\mathrm{p})=0\\
0,&\text{if }M(\mathrm{p})=1\end{cases}
3.
Re-normalization:
To maintain a valid probability distribution, we rescale the masked
P
T
′
​
(
I
,
θ
T
,
M
)
P_{T}^{\prime}(I;\theta_{T};M)
P
^
T
​
(
I
,
θ
T
,
M
)
​
(
p
)
=
P
T
′
​
(
I
,
θ
T
,
M
)
​
(
p
)
∑
p
′
P
T
′
​
(
I
,
θ
T
,
M
)
​
(
p
′
)
\hat{P}_{T}(I;\theta_{T};M)(\mathrm{p})=\frac{P_{T}^{\prime}(I;\theta_{T};M)(\mathrm{p})}{\sum_{\mathrm{p}^{\prime}}P_{T}^{\prime}(I;\theta_{T};M)(\mathrm{p}^{\prime})}
4.
Student supervision:
The student network with parameters
θ
S
\theta_{S}
is trained to predict a keypoint probability map
P
S
​
(
I
,
θ
S
)
P_{S}(I;\theta_{S})
that replicates
P
^
T
​
(
I
,
θ
T
,
M
)
\hat{P}_{T}(I;\theta_{T};M)
using the Kullback–Leibler (KL) divergence as the loss:
ℒ
KL
(
θ
S
)
=
KL
(
P
^
T
(
I
;
θ
T
;
M
)
∥
P
S
(
I
;
θ
S
)
)
\mathcal{L}_{\text{KL}}(\theta_{S})=\mathrm{KL}\left(\hat{P}_{T}(I;\theta_{T};M)\,\|\,P_{S}(I;\theta_{S})\right)
The result is a student keypoint detector that learns to assign low activation scores to regions where people appear while preserving robustness in the remaining parts of the image.
3.3
Training Data
We use the COCO dataset
[
28
]
since it has proven to be a reliable dataset for the training of image matching models
[
13
,
22
]
and provides person segmentation masks. We filter for images containing at least 1% of pixels labeled as people, yielding a total of
64,115
64{,}115
training images and
2,696
2{,}696
validation images. A limitation of COCO is that its segmentation masks are derived from polygon annotations and therefore provide only coarse boundaries. However, alternative datasets offering pixel-level semantic masks for people, such as LIP
[
23
]
, are dominated by portraiture-style images in which individuals stand against uniform backgrounds and are untested in the training of image matching models. Other candidate datasets are limited either in the number of images containing people
[
9
,
19
]
or in scene diversity
[
5
,
9
]
.
3.4
Training
We implement the distillation procedure in PyTorch using DeDoDe-L
[
16
]
as our base model. Both teacher and student networks share the same architecture and pre-trained weights. The teacher model remains frozen throughout training, while only the student is updated.
We train for
60,000
60{,}000
iterations with a batch size of
14
14
images using AdamW
[
29
]
with a weight decay of
10
−
4
10^{-4}
and Automatic Mixed Precision. We implement a
500
500
-iteration learning rate warm-up from
10
−
9
10^{-9}
to
5
⋅
10
−
4
5\cdot 10^{-4}
. Every
100
100
training iterations, we evaluate the KL divergence loss on
15
15
batches sampled from a held-out validation split of the filtered COCO dataset, and halve the learning rate if no improvement is observed for
30
30
consecutive validation runs. Training was performed on a single NVIDIA RTX 3090 Ti over a 14-hour period.
