# LeakBoost: Perceptual-Loss-Based Membership Inference Attack

paper_id: semanticscholar:dd36e7e0da7ac682f52939f9744666ecff8392f1
tier: T2
source_used: html_arxiv
warning: none

## Intro

As machine learning systems are increasingly deployed in practice, concerns have grown regarding the privacy of the training data on which they rely. A central threat in this context is the
Membership Inference Attack (MIA)
, in which an adversary seeks to determine whether a given input was included in the training set of a target model.
This risk is amplified for
image data
, where confirming membership in datasets of faces, medical scans, or personal photographs can directly compromise individual privacy. For example, knowing that a patient’s scan appears in a medical dataset could reveal sensitive health details, or confirming the inclusion of an employee’s identification photo may expose workplace-related attributes.
Beyond their real-world impact, image classifiers are also widely used as benchmarks for privacy research, making them a critical domain for evaluating membership leakage and stress-testing defenses.
Prior work distinguishes between black-box and white-box threat models based on the adversary’s level of access to a trained model.
Among those threat models, the
white-box
setting is especially relevant as it reflects both a powerful adversary and a practical privacy assessment tool. Full access to a model’s internal mechanisms defines an upper bound on achievable membership leakage and provides deeper insight into how memorization manifests within trained models, making this setting particularly well-suited for stress-testing privacy beyond black-box scenarios. Moreover, white-box analysis captures real-world situations in which organizations train models using data that is not fully under their ownership—such as third-party datasets or user-generated content—and seek to ensure that the trained model does not inadvertently disclose the inclusion of specific records. In such cases, understanding the extent to which internal model signals leak membership information becomes crucial for assessing both compliance and potential misuse risks.
While existing MIAs have achieved strong results in both settings
(
Shokri et al., 2017
;
Nasr et al., 2019
;
Carlini et al., 2022
;
Yeom et al., 2018
)
, most rely on
static
indicators such as per-sample loss, or confidence scores. White-box access has enabled the use of richer internal signals, including gradients, influence measures
(
Cohen and Giryes, 2024
)
, and input activations
(
Cretu et al., 2024
)
. More recent efforts move toward
active probing
, where the target model is deliberately probed to reveal membership cues through adversarial perturbations
(
Del Grosso et al., 2022
)
, gradient inversion
(
Zhu et al., 2019
)
, or generative strategies
(
Hitaj et al., 2017
)
.
Others show that
input transformations
alone can amplify leakage without altering the detector
(
Wen et al., 2022
;
Chen et al., 2022
)
. Yet these methods rarely optimize inputs with respect to the model’s
internal feature space
. Perceptual losses—activation-space distances widely used in image synthesis and style transfer—provide a natural measure of representational similarity, but remain underexplored as a probing objective for membership inference.
In this paper, we propose
LeakBoost
, a perceptual-loss-based membership inference framework that proceeds in two phases. First, in the
interrogation phase
, we synthesize an
interrogation image
by optimizing random noise to match the internal activations of a candidate input under the target model. This optimization serves as a questioning process that amplifies subtle representational differences between members and non-members—effectively pushing the model to “confess” whether the input was in its training set. Second, in the
detection phase
, the interrogation image is passed to a membership
detector
such as GLiR
(
Leemann et al., 2023
)
, which applies its standard decision rule but now operates on inputs with stronger membership signals.
This paper makes the following contributions:
(i) We introduce
LeakBoost
, a white-box membership inference framework that actively interrogates a target model by optimizing a perceptual (activation-space) loss prior to detection;
(ii) We evaluate the framework with multiple detectors and show that GLiR forms the most effective pairing, likely due to its gradient-based design;
(iii) We demonstrate that LeakBoost consistently outperforms established white-box baselines on the CIFAR-10 and CIFAR-100 datasets
(
Krizhevsky et al., 2009
)
, with particularly large gains on ViT-4 and AlexNet architectures;
(iv) We conduct a detailed hyperparameter sensitivity analysis, revealing how learning rate, optimization steps, clipping, and layer depth interact with model architecture to shape membership leakage.

## Method

This paper considers a
white-box
membership inference setting in which the attacker has full access to a trained target model
T
θ
T_{\theta}
. The attacker is given a candidate input
x
x
and aims to determine whether
x
x
was included in the model’s training set
D
train
D_{\text{train}}
. We assume that the attacker has complete knowledge of the model architecture and parameters
θ
\theta
, and can perform arbitrary forward and backward passes. In particular, the attacker can extract intermediate activations
e
ℓ
​
(
x
)
e_{\ell}(x)
from any layer, compute gradients with respect to the input or internal representations, and evaluate loss and gradient statistics on chosen inputs.
The attacker may submit both naturally occurring samples and synthetically generated queries to the target model, and is assumed to have access to auxiliary data drawn from the same input distribution
𝔻
X
\mathbb{D}_{X}
, in order to approximate non-member behavior. However, the attacker does not observe the actual training set and has no direct access to individual training examples. The attack operates solely through analysis of the trained model and its responses to submitted inputs.
This white-box setting captures a strong but realistic adversarial scenario, corresponding to cases such as insider access, debugging or evaluation interfaces, or third-party auditing of models trained on sensitive or partially proprietary data. While powerful, this threat model does not guarantee successful inference in all cases: membership leakage may be reduced by strong generalization, privacy-preserving training mechanisms, or distributional mismatch between candidate inputs and the training data.
