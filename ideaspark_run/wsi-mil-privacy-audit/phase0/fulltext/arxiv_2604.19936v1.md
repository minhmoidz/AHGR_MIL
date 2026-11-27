# Generalization and Membership Inference Attack a Practical Perspective

paper_id: arxiv:2604.19936v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

As machine learning models become more common in different applications, there is growing attention to their security. One notable security concern is the susceptibility of ML models to membership inference attacks (MIA).
MIA exploits information leaks from models to infer if the specific data points were part of the training dataset, posing a threat to individuals’ privacy.
Despite their simplicity, MIAs play a fundamental role in more severe security breaches, like training data extraction
[
1
,
2
]
.
In most research on membership inference attacks, the categorization is based on the varying degrees of attackers’ access and capabilities.
Attacks are categorized based on the type of attacker access level
[
3
,
4
,
5
,
6
]
(black-box vs white-box), the nature of the attack
[
3
,
7
,
8
]
(passive or active), and the timing of the attack
[
9
,
10
]
(online or offline).
However, we provided a novel classification based on the attack approach considering the latest attacks introduced recently. These approaches might be applicable to different access levels and timings.
Lira
[
9
]
, one of the most recent studies in this field, introduced a new metric for assessing MIA, emphasizing the privacy implications of attacks. With a focus on privacy, having minimal information about the entire population is generally not considered a threat. However, obtaining specific details about a small segment of society is a privacy violation. Therefore, as commonly done in other machine learning studies, relying on attack accuracy may not be the optimal choice, given that balanced accuracy is an average-case metric with symmetrical characteristics
[
9
]
. Lira further introduced a new metric for evaluating attacks, focusing on confident attack results where the false positive rate is notably low.
They also introduced a new attack that integrates established attack methods with the concept of per-sample hardness, delivering a robust attack surpassing all current methods. Despite its simplicity, according to our assessments, this black-box attack can outperform all current white-box MI attacks.
With this new metric, we should reexamine all our earlier assumptions and findings. As per Lira’s review, specific attacks previously thought to be weak turn out to be stronger than we expected.
This paper empirically investigates the well-known debate about the correlation between generalization and the MIA success rate.
Utilizing the state-of-the-art Lira attack as the MIA approach, we assess the attack’s effectiveness using the newly introduced metric TPR @ 0.1% FPR.
Our focus in this study is on the impact of augmentation techniques and early stopping as methods to enhance model generalization. Finally, we explore the relationship between generalization and MIA success rates by attacking over 1K models trained with different methods (while controlling other contributing factors, such as model architecture and training samples).
In the following sections, we first review existing MIA approaches, categorizing them based on their attack perspective. We then survey evaluation metrics and their significance in assessing the MIA. Next, we revisit the ongoing debate in past studies regarding the connection between MIA and model generalization. The following section summarizes our experimental findings in three key steps. Initially, we investigate how augmentation and early stopping impact attack performance. Subsequently, we explore the influence of complex augmentation techniques on the overall attack efficacy. Lastly, we examine the correlation between attack success rate, generalization, and test accuracy.

## Method

TABLE I:
Comparison of Attack Categories
Category
Key Idea
Advantage
Limitations
NN-Based
Using the power of ML models against them, training a ML attack model
Easily utilizing multiple sources for inferring membership
High computational and time cost
Threshold-Based
Identifiable patterns in some simple metrics and defining fixed threshold based on them
Simplicity, ease of application
Challenge in threshold selection and adaptation
Adaptive Threshold-Based
Threshold adjusted based on inference difficulty
Improved performance by considering data complexities
More complex to implement, hardness estimation required
LRT-Based
Compare likelihood under membership and non-membership hypotheses
Considering samples hardness based on attacker information
High computational cost for training multiple shadow models
Vulnerability-Based
Targeting most vulnerable data points by estimating the hardness
Prioritize vulnerable points, resource conservation
Varying attack accuracy, incomplete assessment
Membership Inference Attacks are a group of attacks aimed at determining whether a specific data point belongs to the training dataset of an ML model. These attacks can be categorized into several subtypes, each with its own approach and characteristics. We categorize MIAs into five categories based on their attack approach.
II-
1
NN-based Attacks
Neural network-based attacks involve training an attack model using data from the shadow model. The attacker trains shadow models to mimic the target model’s behavior.
The first NN-based attack, introduced by Shokri et al.
[
11
]
, is based on training a set of shadow models and then comparing their behavior on members and non-members.
This attack primarily relies on the difference in confidence of the model’s predictions. It expects the shadow models to behave similarly to the target model.
Salem et al.
[
12
]
showed that it is possible to achieve similar accuracy to
[
11
]
using only a shadow model.
Nasr et al.
[
3
]
designed a white-box membership inference attack that utilizes target model parameters for inference, with separate components for each layer outputs and activations.
However, despite its broad access to target model parameters, they could not significantly improve the attack performance.
II-
2
Threshold-Based Attacks
In these attacks, a threshold is set using a specific criterion for the target model. When the data score exceeds this threshold, the data is predicted to be a member. Various scores can be employed for this purpose including correctness
[
13
]
, confidence
[
14
,
5
,
15
,
16
]
, entropy
[
11
,
5
]
, and modified entropy
[
5
]
. Correctness is based on the model’s output label, confidence measures the likelihood of the correct label, entropy quantifies prediction uncertainty, and modified entropy combines prediction entropy and true labels.
The choice of threshold for each criterion significantly impacts the attack’s success. Therefore, various methods are employed to select thresholds more effectively, including using multiple shadow models, applying different perturbations to the data
[
17
]
, or optimizing thresholds independently for each class
[
5
]
.
In general, this attack can be summarized in this simple term:
I
(
x
,
y
)
=
𝟙
[
𝒜
(
x
,
y
)
>
τ
]
I(x,y)=\mathds{1}[\mathcal{A}(x,y)>\tau]
(1)
The symbol
𝒜
\mathcal{A}
stands for any of the criteria mentioned, and
τ
\tau
represents the calculated threshold value based on that criterion.
II-
3
Adaptive Threshold-Based Attacks
A fixed threshold was selected for all the data points examined in threshold-based attacks. However, it is essential to note that determining membership for specific points may be more challenging than others. Since some data points are harder to learn and classify, adjusting our approach to consider the difficulty of each sample can significantly enhance attack performance.
The idea of an attack relying on per-sample hardness was initially presented by Sablayrolles et al.
[
4
]
They proposed an online attack strategy employing a calibrated score, where
γ
⁡
(
⋅
)
\gamma(\cdot)
computed for each point modifies to adjust the attack based on the sample’s hardness.
𝒜
c
​
a
​
l
​
(
x
,
y
)
=
𝒜
⁡
(
x
,
y
)
+
γ
⁡
(
x
,
y
)
\mathcal{A}_{cal}(x,y)=\mathcal{A}(x,y)+\gamma(x,y)
(2)
Furthermore, Watson et al.
[
16
]
introduced an offline attack considering the per-sample hardness. They assess how hard it is to attack a data point by estimating its expected score on shadow models.
II-
4
LRT-Based Attacks
The central idea of these attacks is to create a test that distinguishes between two hypotheses: that a data point was sampled from the training dataset (H0) and the hypothesis that it was not (H1).
Ye et al.
[
10
]
converts the Likelihood Ratio Test into a threshold-based attack, where the threshold varies based on different information available to the attacker. This approach can guarantee a TPR at a fixed FPR. The threshold calculation involves training a specific number of shadow models to target a desired FPR.
In another method proposed by Lira
[
9
]
, they define distributions representing models that either have or have not been trained on the particular data of interest. These distributions help to convert the attack into a Likelihood Ratio Test. However, the defined test is unsolvable, and they simplified the test with new distributions based on the loss of models trained with and without the specific data.
II-
5
Vulnerability-Based Attacks
In privacy-preserving scenarios, it is crucial to accurately infer the membership of data points, even when the number of such data points is limited. Long et al.
[
18
]
introduced an approach to attack by identifying data points that are more vulnerable and focusing the attack on these specific points. To detect data points with higher vulnerability, they construct a graph for target data points by cosine similarity of their features.
The method calculates the probability of membership of vulnerable data points with high confidence but refrains from making strong assumptions about the remaining data points. This approach may result in a lower average attack accuracy, but it is a strong attack with newer metrics.
II-A
MIA Evaluation Metrics
Various research studies have introduced different strategies for assessing the success of membership inference attacks. It is essential to note that in MIA, the goal is to identify members of the training dataset, while identifying non-members is irrelevant. Several evaluation strategies are commonly employed:
•
Accuracy:
[
3
,
4
,
5
,
16
,
19
]
The simplest method for evaluating the effectiveness of a membership inference attack is accuracy, which measures the number of correct membership predictions in a balanced dataset of members and non-members. Since accuracy is a symmetric metric and assigns equal importance to FN and TN, it may not be the most appropriate metric for detecting members.
•
Precision and Recall:
[
11
,
12
,
20
,
15
,
17
,
18
]
Another method for evaluating the attack is based on two parameters: precision and recall. Precision indicates what percentage of the member-predicted data are members, while recall assesses how many members have been identified. Per the definitions, precision is a suitable metric for evaluating MIA, while recall is not relevant. In membership inference attacks, high precision achieved even with low recall indicates that privacy can be compromised on a small subset of the data.
•
ROC Curve:
[
10
,
16
]
Analyzing the ROC curve, which plots the TPR against the FPR for different thresholds on the attack score, provides valuable insights into evaluating membership inference attacks. Since predicting FP is of greater concern in these attacks, we are expected to evaluate the attack where the FPR is low enough to trust the attack results. A log-scaled ROC curve can be utilized to emphasize the low range of FPR.
The Area under the ROC curve (AUC) provides a numerical measure for attack comparison. However, since the AUC is an average of all FPRs, it does not specifically focus on cases with low FPRs.
•
TPR at Low FPR:
Carlini et al.
[
9
]
have proposed a metric that examines the TPR at very low FPRs, such as
0.1
%
0.1\%
. This metric uses exact points on the ROC curve with low FPR to assess the performance of attacks more rigorously.
In conclusion, the best method for analyzing attack performance is to examine the ROC curve on a logarithmic scale. For numerical comparisons of attacks, precision with a fixed recall and the TPR at low fixed FPR, as introduced by Carlini et al.
[
9
]
, represent the most effective evaluation approaches. However, it is essential to note that, in most cases, finding the precision of a model on a fixed recall is not feasible; thus, assessing the TPR at low FPR is the most suitable numerical metric for comparing attacks. Following the Lira, TPR @0.1% FPR will be utilized for evaluating attacks in subsequent sections.
