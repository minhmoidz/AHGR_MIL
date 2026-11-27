# Leveraging whole slide difficulty in Multiple Instance Learning to improve prostate cancer grading

paper_id: arxiv:2603.09953v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Prostate Cancer is one of the most frequent cancers among men. The examination of Whole Slide Images (WSIs) of prostate biopsies by pathologists and their Gleason grading is crucial for orienting the treatment of patients.
Deep Learning applied to histopathology has been very successful in cancer diagnosis and detection, especially for fully supervised tasks, such as patch classification or segmentation. However, gathering both qualitative and quantitative patch-level or pixel-level labels on WSIs is time-consuming and expensive due to the size of the slides (at least 1Go). Hence, the development of weakly supervised methods such as multiple instance learning (MIL) based on slide-level labels has become the new standard. Moreover, the emergence of histopathology-specific foundation models has simplified the extraction of relevant features. Recent literature
[
12
,
17
]
encourages to combine the feature extraction of these foundation models with simple MIL architectures, such as ABMIL
[
7
]
.
When assigning a diagnosis to a slide, some images are more difficult to label than others due to factors such as misleading patterns, small regions of interest or tissue alteration. Most of the time, these elements are detected by expert pathologists but can be missed or mistaken by less qualified pathologists. When comparing diagnoses, easy examples usually lead to consensus among annotators while disagreements can showcase a difficulty inherent to the slide. Thus, gathering a second opinion from a less expert annotator and comparing it to the one of an expert annotator, considered as ground truth, can provide information about the sample difficulty, which can be used during training.
In this study, inspired by Query-by-Committee
[
16
]
, we introduce the notion of Whole Slide Difficulty (WSD) that captures the difficulty of a WSI based on the
disagreement
between an expert pathologist and a non-expert one.
We consider the labels provided by the expert as ground truth, thus differing from methods exploiting noisy annotations, such as
[
8
,
22
]
. Furthermore, we distinguish the notion of difficulty of a slide from a lack of certainty or confidence in the labels, as explored in
[
13
,
1
]
, since experts can be very confident in their diagnosis yet consider the slide to be complex for a non-expert. Finally, our framework differs from multiple annotators (or crowdsourcing )
[
6
,
10
,
15
]
and multi-teacher learning
[
21
]
, which focus on learning from several annotators (or teachers) with low or varying experience, without an actual expert considered as ground truth.
Our contributions are the following. First, we introduce WSD and propose a way to infer it from the disagreement between an expert and non-expert pathologist. Then, we explore methods to leverage WSD as a prior during MIL training for histopathology.

## Method

Gleason Grades
When inspecting prostate slides, pathologists look for Gleason patterns, also called Gleason grades of the prostate glands. Tumourous glands degenerate from Gleason Grade 3 to Gleason Grade 5, while Gleason Grades 1 and 2 are benign. From these observations, pathologists assign a Gleason Score to the slide, which consists of the pair of the most frequently occuring grade and of the highest secondary grade, e.g., 3+5
[
5
]
. For prostate cancer, most papers focus on Gleason grading, essentially for tumour segmentation
[
2
,
3
]
. Some MIL methods explore the Gleason Group, based on the total sum of the Gleason Score (e.g., 3+5=8) and others the Gleason Score
[
14
,
19
]
. We decided to use the highest grade present in the slide, corresponding to the maximum of the two terms of the Gleason Score. This fits well with the MIL paradigm in which one gland of the highest grade is sufficient to label the whole slide. We used 4 classes for classification: Benign, Gleason 3, 4 and 5.
Dataset
We use a private dataset composed of 2,914 HE-stained WSIs along with their Gleason Score. These scores were assigned by a an expert uro-pathologist (ground truth) who had access to all the clinical details of the patients as well as immunohistochemical stainings of the slides. The WSIs were then reviewed by a senior pathologist,
not expert
of the prostate, who gave them a Gleason Score based on the slides only. 1,995 slides were used for training, 507 for validation and 412 for testing, with a similar balance of classes among the sets.
Whole Slide Difficulty
We introduce a Whole Slide Difficulty (WSD) score which corresponds to the difficulty inherent to a slide and that can be captured by the disagreement between the expert and the non-expert pathologist. In order to infer the WSD, we first define three levels of disagreement between the pathologists:
•
a
homogeneous consensus
, for which both pathologists agree on the two terms of the Gleason Score, allowing them to disagree on the order (
e.g.
, 3+4 and 4+3).
•
a
heterogeneous consensus
, for which both pathologists agree on the worst Gleason grade but disagree on the other grade of the Gleason Score (
e.g.
, 4+4 and 3+4).
•
no consensus
, for which both pathologists disagree on the worst grade present in the slide (
e.g.
, 4+5 and 4+3).
Slides with less consensus are then considered more difficult than others. In our dataset, 67.7% of the WSIs have a homogeneous consensus, 14% have a heterogeneous consensus and 18.3% have no consensus. Classes with the least consensus correspond to Grade 3 and Grade 5, which tend to be the most complicated patterns to evaluate for non-experts.
Architecture backbones
The WSIs are split into non-overlapping patches of dimension 224x224 at magnification x5 that are extracted from a tissue mask, obtained with an in-house trained U-Net. Patches are then passed to histopathological foundation models and their embeddings are used to train MIL architectures. At every epoch, slides are shuffled and all their instances are used (due to the variability of tissue size between the slides, the number of patches ranges from 68 to 1,187). Two foundation models are used: CTransPath
[
20
]
and UNI2-h
[
4
]
. These models have been shown to be robust, relatively small (less than 100M parameters) and can thus meet usual computational limitations of pathologist consoles (i.e., no or small GPUs).
We use five highly-used MIL methods: MaxMIL, which is instance-based, and ABMIL
[
7
]
, CLAM
[
11
]
, DSMIL
[
9
]
and TransMIL
[
18
]
, which are embedding-based and which all use an attention mechanism that can be exploited for visualisation and interpretation.
For each foundation model and MIL method, a baseline slide classifier is first trained using only the annotations of the expert pathologist. Then, we also train two new WSD-based methods that we describe in the following.
Multi-task learning (MT)
The first proposed method is to add a regression head to the baseline classification framework, so that the model can predict the WSD score along with the highest Gleason grade of the slides. Both the regression and the classification heads are trained using a common multi-task loss, defined in Eq. (
1
).
ℒ
MT
=
α
​
ℒ
class
+
β
​
ℒ
reg
{\cal L}_{\text{MT}}=\alpha{\cal L}_{\text{class}}+\beta{\cal L}_{\text{reg}}
(1)
Classification loss weight
The second proposed method is a weighting of the classification loss by a difficulty weight
w
WSD
w_{\text{WSD}}
assigned to the slides based on their disagreement level. Empirically, we found that slides with homogeneous consensus should receive a weight
w
HoC
w_{\text{HoC}}
of 1.0, slides with heterogeneous consensus a weight
w
HeC
w_{\text{HeC}}
between 1.3 and 4.0 and slides with no consensus a weight
w
NC
w_{\text{NC}}
between 2.0 and 10.0, depending on the used foundation model and MIL architecture, to promote difficult slides. The resulting loss used for training is defined in Eq. (
2
) and (
3
).
ℒ
weighted
=
w
WSD
​
ℒ
class
{\cal L}_{\text{weighted}}=w_{\text{WSD}}{\cal L}_{\text{class}}
(2)
w
WSD
=
{
w
NC
no consensus,
w
HeC
heterogeneous consensus,
w
HoC
homogeneous consensus.
w_{\text{WSD}}=\begin{cases}w_{\text{NC}}&\text{no consensus,}\\
w_{\text{HeC}}&\text{heterogeneous consensus,}\\
w_{\text{HoC}}&\text{homogeneous consensus.}\end{cases}
(3)
Hyperparameters and Experimental setup
In all experiments, Cross-Entropy (CE) is used for
ℒ
class
{\cal L}_{\text{class}}
and Mean Squared Error (MSE) for
ℒ
reg
{\cal L}_{\text{reg}}
. Optimal hyper-parameters, that is
(
α
,
β
)
(\alpha,\beta)
for the multi-task approach, classification weights
w
WSD
w_{\text{WSD}}
for the second approach and learning rates for each architecture are empirically found based on grid searches on the validation set.
All experiments are ran using Adam optimizer and each one is ran twice using two random seeds. The average value on the test set is reported. We assess statistical significance using a paired permutation test and estimate confidence intervals via bootstrap.
