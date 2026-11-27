# A Data-Free Membership Inference Attack on Federated Learning in Hardware Assurance

paper_id: arxiv:2604.19891v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Semiconductor manufacturers increasingly depend on third‑party IP and external vendors across many stages of the integrated circuit (IC) supply chain
[
1
]
. The globalized IC supply chain contains serious security threats, including hardware Trojans, IP piracy, IC counterfeiting, and IC overproduction
[
2
]
. As a result, hardware assurance has emerged as a core national priority, as emphasized in the CHIPS Act
[
3
]
. To counter these threats, deep learning (DL) technology is being utilized as a key tool for automating security analysis. AI models perform sophisticated tasks such as identifying Trojans that are difficult to detect with conventional methods, as well as chip reverse-engineering and defect analysis from scanning electron microscopy (SEM) images. However, these advanced AI models have an inherent limitation: they require a vast amount of specialized data for their training process. The data needed for model training can only be obtained through the high-cost, slow process of de-layering a chip and capturing SEM images, which creates a serious bottleneck for technological advancement. Consequently, it is challenging for a single organization to acquire enough data to train the advanced models.
Federated Learning (FL)—technique that allows multiple organizations to collaboratively train a single powerful AI model without directly sharing their sensitive raw data—has emerged as a promising approach to solve this data scarcity problem. Although FL is structured to protect user privacy by avoiding direct raw data exposure, it is still vulnerable to serious privacy compromises. A primary example is the Membership Inference Attack (MIA)
[
4
,
5
]
, a foundational privacy attack where an adversary seeks to ascertain whether a particular piece of data was used when training the model
[
6
]
.
Most existing MIA studies in the FL environment
[
7
,
8
,
9
,
10
]
concentrate exclusively on analyzing information from the targeted client’s updates, utilizing metrics such as gradient norms, loss values, and gradient differences. Recently, research has emerged
[
11
,
12
]
that attempts to boost the effectiveness of MIAs by introducing shadow models into the FL environment. While using shadow models can offer attackers extra information, these techniques depend on having a distinct auxiliary dataset for training these models. This assumption might be impractical in typical FL scenarios where the central server lacks access to the private data held by clients
[
13
]
.
Our core motivation stems from the distinct challenges of applying FL to hardware assurance. Proprietary datasets, such as collections of IC layouts or SEM images, are highly sensitive intellectual property (IP). Traditional attacks fail because public datasets cannot match the unique statistical properties of private hardware data, which vary significantly across different semiconductor manufacturing processes (e.g., 32nm vs. 90nm nodes). To overcome these limitations, this paper introduces a novel MIA methodology targeting image segmentation models trained via FL in the hardware assurance domain.
Our key insight is that an adversary can use the detailed layout masks from widely accessible standard cell library layouts (SCLLs) as powerful candidate labels to guide a gradient inversion attack (GIA)
[
14
]
which reconstructs private training data by optimizing dummy inputs until their gradients match observed target (victim) gradients (e.g., from federated learning), thereby revealing sensitive information. By intercepting a client’s update from the FL model, our method attempts to reconstruct the original image from the target’s dataset. We hypothesize that data points that were true members of the target’s training set will exhibit significantly higher reconstruction fidelity during this process. This allows us to perform a MIA by analyzing the quality of the reconstructed images via a GIA, determining if a specific data point was part of the training set.
Crucially, in hardware assurance domain, this membership inference extends beyond individual data points, as an adversary can infer the specific hardware metadata (node or layer) characteristic of the client’s training data. This leakage of hardware-specific membership information is a critical enabler for physical attacks, as it accelerates reverse engineering
[
15
]
, facilitates identification of design weaknesses
[
16
]
to launch non-invasive attacks, and streamlines IP piracy
[
17
]
.
The main contributions of our work are as follows:
•
A Novel Data-Free Attack: We propose the first MIA methodology targeting FL segmentation models that uses SCLLs to guide a GIA, eliminating the need for any domain-specific private datasets for the attack.
•
Hardware-Specific Inference: We demonstrate that an adversary can infer specific hardware characteristics of a client’s private data, successfully distinguishing between layers (e.g., metal vs. diffusion) and technology nodes (e.g., 32nm vs. 90nm), by measuring the differential reconstruction success using various SCLLs as priors for the GIA.
•
Reconstruction-Based Membership Detection: We validate that reconstruction fidelity is effective metric for distinguishing members from non-members in the hardware assurance domain.
The remainder of this paper reviews background on FL and MIAs (Section
II
), details our methodology and threat model (Section
III
), presents our results (Section
IV
), discusses our results (Section
V
), suggests future works (Section
VI
), and concludes (Section
VII
).

## Method

In this work, we investigate the vulnerability of FL to MIAs
without relying on any auxiliary data from the target (victim)
. Our experimental pipeline, shown in Figure
1
, proceeds in three stages. First, multiple clients collaboratively train a global segmentation model using standard FL rounds, exchanging only model updates while keeping raw images private. Second, a GIA is performed on the shared model updates to obtain the reconstructed scores. Third, an MIA is then conducted using the reconstructed scores to evaluate the vulnerability of FL to privacy attacks and determine whether sensitive information can be distinguished. This methodology combines a clear definition of the threat model with concrete dataset and environment specifications to enable a systematic analysis of privacy risks in realistic FL deployments.
III-A
Dataset and Environment Setup
The experiment uses two distinct datasets of Standard Cell Library Layouts (SCLLs): one comprising metal layers and the other comprising diffusion layers, each from the 32nm and 90nm technology nodes in Synopsys’ Open Educational Design Kit (SAED).
These SCLLs were extracted from the 32nm and 90nm SAED standard cell libraries, using a whitelist to select only the core set of basic logic gates (AND, NAND, OR, NOR, XOR, and XNOR cells) of varying input counts.
In addition to these fundamental gates, any other cell whose associated image dimensions fall at or below the median width and height of the full library is also retained, allowing supplementary standard cells (e.g., inverters, buffers, flip‑flops) that meet the size‑based criterion to be included. This dual‑filter approach ensures the final 141 SCLLs reflect both the essential logic gates and any additional cells that satisfy the dimensional filter.
For the purpose of our segmentation task, we utilized the REFICS
1
1
1
Link: https://trust-hub.org/#/data/refics
tool
[
22
]
to generate synthetic SEM images and masks, a subset of 141 SEM images with a shot noise parameter set to 20 and 10
μ
\mu
sec/pixel dwelling time. The background and foreground means are 75 and 135, respectively, with a standard deviation of 20. We resized all images to 256
×
\times
256 pixels to fit the segmentation model. All experiments were conducted on an AMD EPYC ROME CPU with 32GB of RAM and an NVIDIA B200 GPU with 180GB of GPU RAM. End-to-end, each experiment took around 1 hour to train the FL model and perform GIA and MIA.
III-B
Threat Model
The threat model operates under an “honest-but-curious” assumption, where any participant can become an adversary seeking to uncover sensitive information about other clients via MIAs. Such an adversary is passive, strictly following the FL protocol without tampering with the model or aggregation process. The attack proceeds with the adversary having access to public information such as model weights or gradients, but not private hyperparameters such as the local learning rate
η
\eta
. In a departure from standard MIA assumptions, this adversary does not need an auxiliary dataset from a similar distribution but instead is equipped with a set of known SCLLs potentially acquired from PDKs.
III-C
Phase 1: Federated Learning
The experimental setup replicated a FL environment for an image segmentation task. This environment was composed of a central server and two clients, each holding 50 image-mask pairs. The training process employed the FedAvg algorithm, which was deliberately chosen as it represents a more challenging and realistic attack scenario than FedSGD and was conducted over 200 communication rounds, using a segmentation model (U-Net)
[
23
]
as the global model. Within each round, clients completed 2 local training epochs with a batch size of 10 and a learning rate of 0.01.
III-D
Phase 2: GIA with SCLLs
III-D
1
Gradient Extraction
The attack is initiated at a target communication round (e.g., Round 200). The adversary intercepts the model update sent by the target client. The adversary can calculate the client’s aggregated gradients (
∇
ℒ
\nabla\mathcal{L}
) for that training round using the global model weights from the start of the round (
W
p
​
r
​
e
​
v
W_{prev}
), the client’s updated weights (
W
c
​
u
​
r
​
r
W_{curr}
), and an estimated learning rate (
η
\eta
):
∇
ℒ
=
W
p
​
r
​
e
​
v
−
W
c
​
u
​
r
​
r
η
\nabla\mathcal{L}=\frac{W_{prev}-W_{curr}}{\eta}\vskip-5.69054pt
(1)
These captured target gradients are a rich source of information about the client’s private training batch and serve as the foundational input for the GIA. For our experiments, we set the attacker’s estimated learning rate (
η
\eta
) to 0.01. While our experiments demonstrate the attack’s feasibility with a single, assumed learning rate, a more determined adversary could further improve the results. For instance, an attacker could perform a simple grid search over a set of common learning rates and select the one that yields the most plausible reconstructed data.
Fig. 2
:
Representative examples of images reconstructed by GIA, illustrating the large visual quality gap in the metal-as-member case versus the smaller gap in the diffusion-as-member case.
III-D
2
Reconstruction via Guided GIA
With the target gradients secured, the adversary performs a differential reconstruction to identify the source of the client’s data. This process enhances the standard GIA by using SCLLs as a fixed dummy label and comparing the resulting reconstruction quality.
•
Our key insight is that the quality of a GIA reconstruction can be used to perform a powerful MIA. This is possible because reconstruction quality serves as a direct proxy for the structural correspondence between a client’s gradients and a known candidate label. By measuring this correspondence for different candidate labels (e.g., metal vs. diffusion), we can infer membership, as the true member’s label will yield a significantly higher reconstruction quality.
•
The adversary runs the GIA optimization process twice in a blind, comparative manner. In the first run, the GIA is guided by a fixed dummy label (
y
′
y^{\prime}
) from the metal SCLL. This process is then repeated in a second run, this time using a fixed dummy label from the diffusion SCLL. In each run, the optimization begins with a randomly initialized dummy image (
x
′
x^{\prime}
). The optimizer’s sole task is to iteratively update (4000 iterations) only the dummy image to minimize the following composite loss function,
L
t
​
o
​
t
​
a
​
l
L_{total}
:
L
t
​
o
​
t
​
a
​
l
=
L
g
​
r
​
a
​
d
+
λ
t
​
v
​
L
t
​
v
−
λ
d
​
u
​
m
​
m
​
y
​
L
d
​
u
​
m
​
m
​
y
L_{total}=L_{grad}+\lambda_{tv}L_{tv}-\lambda_{dummy}L_{dummy}
(2)
The components of this loss function work together to guide the reconstruction. The primary term is the Gradient Matching Loss (
L
g
​
r
​
a
​
d
L_{grad}
), which forces the gradients from the dummy data to match the target gradients using a weighted combination of Mean Squared Error (MSE) and Cosine Similarity (CS).
L
grad
=
\displaystyle L_{\text{grad}}={}
α
⋅
MSE
​
(
∇
ℒ
d
​
u
​
m
​
m
​
y
,
∇
ℒ
t
​
a
​
r
​
g
​
e
​
t
)
\displaystyle\alpha\cdot\text{MSE}(\nabla\mathcal{L}_{dummy},\nabla\mathcal{L}_{target})
+
(
1
−
α
)
⋅
CS
(
∇
ℒ
d
​
u
​
m
​
m
​
y
,
∇
ℒ
t
​
a
​
r
​
g
​
e
​
t
)
\displaystyle+(1-\alpha)\cdot\text{CS}(\nabla\mathcal{L}_{dummy},\nabla\mathcal{L}_{target})
(3)
MSE enforces high pixel-level fidelity, crucial for capturing fine patterns, while CS preserves the global structure and overall shape. The hyperparameter
α
\alpha
controls this trade-off: a higher
α
\alpha
prioritizes pixel-wise accuracy (MSE), while a lower
α
\alpha
emphasizes global structure (CS). Two additional terms complete the loss function. The Total Variation Loss (
L
t
​
v
L_{tv}
) is added as a regularizer, encouraging the reconstructed image to be smooth by reducing noise and artifacts. Finally, the Forward Pass (FP) Loss (
L
d
​
u
​
m
​
m
​
y
L_{dummy}
) is the standard forward-pass loss (e.g., MSE) between the model’s prediction on the dummy image (
x
′
x^{\prime}
) and the fixed dummy label (
y
′
y^{\prime}
). By subtracting this term, the optimizer is incentivized to find a non-trivial solution that relies heavily on matching the gradients rather than simply fitting the fixed label. For our GIA, we set
α
=
0.5
\alpha=0.5
,
λ
t
​
v
=
0.001
\lambda_{tv}=0.001
, and the learning rate to 0.01. This dual-run process yields two distinct reconstructed images (
x
m
​
e
​
t
​
a
​
l
′
x^{\prime}_{metal}
and
x
d
​
i
​
f
​
f
​
u
​
s
​
i
​
o
​
n
′
x^{\prime}_{diffusion}
), which are passed to the next phase for analysis.
III-E
Phase 3: Membership Inference via Mean Threshold Attack
The first step is post-processing to quantify the quality of each reconstruction to generate similarity scores. Both reconstructed images from the dual-GIA phase (
x
m
​
e
​
t
​
a
​
l
′
x^{\prime}_{metal}
and
x
d
​
i
​
f
​
f
​
u
​
s
​
i
​
o
​
n
′
x^{\prime}_{diffusion}
) are converted into clean, binary masks. This involves a pipeline of a 5x5 Gaussian blur for denoising, followed by Otsu’s automatic thresholding, and finally morphological opening and closing operations to remove noise. Next, a similarity metric, such as the Dice coefficient (Dice), is calculated for each resulting binary mask by comparing it to its corresponding initial SCLL. This process yields two distinct sets of similarity scores: one for the reconstructions guided by the metal SCLL (
S
m
​
e
​
t
​
a
​
l
S_{metal}
) and another for those guided by the diffusion SCLL (
S
d
​
i
​
f
​
f
​
u
​
s
​
i
​
o
​
n
S_{diffusion}
).
To perform the membership inference, these two sets of scores are then used in a global threshold attack as follows:
1.
Score Pooling:
All individual similarity scores from both
S
m
​
e
​
t
​
a
​
l
S_{metal}
and
S
d
​
i
​
f
​
f
​
u
​
s
​
i
​
o
​
n
S_{diffusion}
are combined into a single, comprehensive pool representing all reconstruction quality outcomes.
2.
Threshold Calculation:
A global classification threshold, T, is established by calculating the statistical mean of this entire pool of scores.
3.
Classification:
Each individual reconstruction score, regardless of which SCLL was used to guide it, is then compared against this global threshold T. A score higher than T is classified as indicating membership, while a score below T is classified as indicating non-membership.
4.
Evaluation:
The performance of the MIA is quantified by measuring the success of the final classification step. The evaluation relies on standard metrics, namely Accuracy, Precision, Recall, and the Area Under the Receiver Operating Characteristic Curve (AUC).
