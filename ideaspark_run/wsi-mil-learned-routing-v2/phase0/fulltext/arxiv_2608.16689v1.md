# Hide&Seek: Learning to Explain in an End-to-End Differentiable Network

paper_id: arxiv:2608.16689v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Feature selection (FS) techniques help identify informative variables in input-output systems. They are used widely to interpret labeled datasets and explain the predictions of black-box models. For example, in genomics, FS has been used to analyze high-dimensional gene expression data and identify genes relevant to cancer diagnosis
(
Unger & Kather, 2024
)
. Black-box models are now being used across domains from medical research
(
Kogan et al., 2020
)
to finance
(
Rudin & Shaposhnik, 2023
)
to the education sector
(
Levy et al., 2021
)
. As public understanding of model risk rises, decision makers increasingly require reasons behind model predictions. By identifying the important input variables, FS helps peer inside a black box and present a reason for a prediction, which can be sense-checked against a policy-maker’s expertise. Beyond interpretability, it can simplify models and reduce overfitting by removing unnecessary features. Thus, FS is a key driver of scientific discovery, increased transparency and improved model performance.
There is an established literature on FS, which spans traditional
(
Liu & Setiono, 1996
;
Kohavi & John, 1997
;
Guyon & Elisseeff, 2003
)
and deep-learning
(
Covert et al., 2021
;
Xu & Yang, 2025
)
methods. Historically, techniques focused on global importance, identifying features with high predictive contribution across a whole dataset
(
Tibshirani, 1996
;
Louppe et al., 2013
)
.
However, there are limitations in such an approach. For example, diagnostic pathways can differ between patients and educational policies might be more or less effective for different student subpopulations. Recent years have given rise to algorithms for instance-wise feature selection (IWFS), which ascribe feature importance for each instance (e.g. patient or student) in a dataset.
A common approach of IWFS algorithms is to remove features from a prediction model and thereby quantify their importance
(
Covert et al., 2021
)
. A pioneering method is LIME
(
Ribeiro et al., 2016
)
, which perturbs features in the neighborhood of the input and fits a linear surrogate model to explain the prediction. SHAP
(
Lundberg & Lee, 2017
)
uses a game-theoretic framework to estimate the average marginal contribution of a feature across all feature permutations. These are both
additive feature attribution methods
, where predictions are decomposed into contributions from individual features.
A range of approaches exist and their classifications are not always mutually exclusive. Saliency methods include Integrated Gradients and DeepLIFT, which measure change in the output relative to a baseline for each input feature
(
Sundararajan et al., 2017
;
Shrikumar et al., 2017
)
. Masking techniques include
Dabkowski & Gal (2017)
for image classification and
Crabbé & Van Der Schaar (2021)
for time-series analysis. Other work leverages attention mechanisms
(
Arik & Pfister, 2021
;
Choi et al., 2016
)
and causal framings
(
Schwab & Karlen, 2019
)
. See
Covert et al. (2021)
for a useful taxonomy.
Related Work.
The class of algorithms most closely related to our work train a
selector
, which identifies important features, and a
predictor
, which uses the chosen features to make predictions. These methods include L2X
(
Chen et al., 2018
)
, INVASE
(
Yoon et al., 2018
)
and REAL-x
(
Jethani et al., 2021
)
.
1
1
1
Referred to as amortized explanation methods (AEMs) in
Jethani et al. (2021)
.
Let
(
𝐗
,
Y
)
({\boldsymbol{\mathbf{X}}},Y)
denote the input features and corresponding output labels. L2X aims to maximize the mutual information between
𝐗
S
{\boldsymbol{\mathbf{X}}}_{S}
, a subset of important features, and
Y
Y
. Conversely, INVASE and REAL-x seek to minimize the KL divergence between the distributions
p
⁡
(
Y
∣
𝐗
)
p(Y\mid{\boldsymbol{\mathbf{X}}})
and
p
⁡
(
Y
∣
𝐗
S
)
p(Y\mid{\boldsymbol{\mathbf{X}}}_{S})
. In practice, these methods approximate conditioning on
𝐗
S
{\boldsymbol{\mathbf{X}}}_{S}
by using an ablated version of the full input vector.
In all three methods, the selector learns probabilities for feature inclusion, which are used to sample features sent to the predictor. This discrete sampling is a non-differentiable operation and presents a challenge that each technique handles separately. L2X uses a Gumbel–Softmax relaxation for subset sampling
(
Maddison et al., 2016
;
Jang et al., 2017
)
. This makes their architecture end-to-end differentiable but introduces a key limitation: the number of important features must be decided in advance and must be the same for all instances. INVASE uses an actor–critic methodology from reinforcement learning
(
Peters & Schaal, 2008
)
to bypass the need for differentiability. This produces good results but makes the model slow to train. REAL-x employs REBAR gradients to approximate the discrete distribution with its continuous relaxation
(
Tucker et al., 2017
)
.
Table 1:
Comparison of similar instance-wise feature selection models. All four models use a selector–predictor framework.
Hide&Seek
REAL-x
INVASE
L2X
Adaptive number of important features
✓
✓
✓
×
End-to-end differentiable
✓
×
×
✓
Avoids information leakage
✓
✓
×
×
Information Leakage.
A challenge faced by many ablation-based explanation methods, including L2X
(
Chen et al., 2018
)
and INVASE
(
Yoon et al., 2018
)
, is information leakage
(
Jethani et al., 2021
)
. In jointly trained selector–predictor models, this issue can arise when unselected features are replaced with an ablated value, typically zero
(
Chen et al., 2018
;
Yoon et al., 2018
;
Jethani et al., 2021
)
, or with a mean feature value
(
Imrie et al., 2022
)
. The predictor may learn to exploit the resulting ablation pattern, rather than relying only on the values of the selected features. In this paper, we study this failure mode in the presence of
switch features
. A feature is a switch feature when its induced partition, rather than its exact value, determines the response. This can occur directly, or indirectly by governing the importance of other features.
As an example, consider a switch feature
X
1
X_{1}
,
temperature
, which influences
Y
Y
,
cafe profit
, through the other features. When
X
1
<
20
∘
​
C
X_{1}<20^{\circ}\mathrm{C}
, let
Y
Y
be a function of
coffee sales
and
hot chocolate sales
. When
X
1
≥
20
∘
​
C
X_{1}\geq 20^{\circ}\mathrm{C}
, let
Y
Y
be a function of
coffee sales
,
iced coffee sales
and
iced tea sales
. In all instances,
X
1
X_{1}
is important. However, a jointly trained selector and predictor network whose goal is to minimize the number of important features can encode
X
1
=
0
X_{1}=0
as a signal for the partition
X
1
≥
20
∘
​
C
X_{1}\geq 20^{\circ}\mathrm{C}
. This allows the joint system to ablate
X
1
X_{1}
to
0
0
for all instances of warm (or cold) weather, while preserving prediction accuracy. The end result is that
X
1
X_{1}
is not identified as important in a significant number of instances.
Leakage can also occur when a switch feature impacts
Y
Y
directly. Consider an alternative scenario where a switch feature
X
1
X_{1}
,
temperature
, directly determines
Y
Y
,
ice cream sales
. Say that when
X
1
≥
25
∘
​
C
X_{1}\geq 25^{\circ}\mathrm{C}
, sales are made and when
X
1
<
25
∘
​
C
X_{1}<25^{\circ}\mathrm{C}
, they are not. As above, information leakage can occur by ablating
X
1
X_{1}
to 0 for all instances of warm (or cold) weather.
Jethani et al. (2021)
were the first to identify some cases of information leakage arising from the joint training of selector–predictor networks.
They address it with REAL-x by decoupling training: the predictor is first trained independently to predict
Y
Y
from
randomly
ablated feature vectors. The selector network is then optimized to provide a minimal subset of important features that preserves prediction accuracy. Because of this, REAL-x avoids information leakage. However, the disjoint training of the predictor network creates two challenges: training the full model is not end-to-end differentiable and the predictor must be sufficiently expressive to predict optimally under arbitrary subsets of features. This is difficult as the number of possible selected features grows exponentially with the dimensionality of the data. The challenges faced by these related methods are summarized in
Table
1
and motivate our model.
We prove information leakage in Appendix
A
and derive a lower bound on the achievable misidentification rate in Corollary
A.2
. Appendix
A.1
compares our treatment of information leakage to that in
Jethani et al. (2021)
.
𝐱
{\boldsymbol{\mathbf{x}}}
𝐱
^
\boldsymbol{\mathbf{\hat{x}}}
𝐦
{\boldsymbol{\mathbf{m}}}
𝐳
{\boldsymbol{\mathbf{z}}}
𝐲
^
\hat{{\boldsymbol{\mathbf{y}}}}
Hide
Seek
Figure 1
:
Hide&Seek architecture.
Contributions.
In this paper, we make four contributions:
(1) We introduce Hide&Seek, a novel method for instance-wise feature selection. The selector and predictor are jointly trained in an end-to-end differentiable framework. We achieve differentiability by replacing a proportion of each feature, instead of discretely removing a feature subset. The model is fast to train and performs strongly in a range of experiments.
(2) We provide a mechanism for preventing information leakage while preserving joint training. Instead of replacing unselected features with a fixed ablation value, Hide&Seek uses random draws from the feature distribution. This prevents the predictor from exploiting the ablation as an extra source of information.
(3) We stabilize the joint training of the selector and predictor modules with a parsimony-weight annealing schedule, which markedly improves performance. The schedule allows the model to focus on predictive performance early in training and increase parsimony in the later stages.
(4) We study information leakage in a setting more general than that previously formalized
(
Jethani et al., 2021
)
. We show that the typical loss function can be an ill-posed proxy for the intended loss and can favour omitting genuinely important features
(Appendix
A
). We derive a lower bound on the achievable feature-importance misidentification rate
(Corollary
A.2
), and our empirical results show that the observed misidentification rate is often close to this bound in practice.
This paper has the following structure. In
Section
2
, we formalize the mathematical foundation of our method. In
Section
3
, we describe the structure of our model. In
Section
4
, we evaluate Hide&Seek by comparing it against several benchmarks.

## Method

Consider a
d
d
-dimensional feature space
𝒳
=
𝒳
1
×
⋯
×
𝒳
d
\mathcal{X}=\mathcal{X}_{1}\times\dots\times\mathcal{X}_{d}
paired with an output space
𝒴
\mathcal{Y}
.
Let
𝐱
:=
(
x
1
,
…
,
x
d
)
\mathbf{x}:=(x_{1},\ldots,x_{d})
and
y
y
be realizations of the random vector
𝐗
:=
(
X
1
,
…
,
X
d
)
∈
𝒳
\mathbf{X}:=(X_{1},\ldots,X_{d})\in\mathcal{X}
and random variable
Y
∈
𝒴
Y\in\mathcal{Y}
, respectively. Let
D
:=
{
1
,
…
,
d
}
D:=\{1,\ldots,d\}
.
In instance-wise feature selection, the aim is to find a minimal subset
S
⊆
D
S\subseteq D
per realization
𝐱
\mathbf{x}
that indexes the important features for predicting the label
y
y
. Let the reduced vector containing selected features be
𝐱
S
\mathbf{x}_{S}
. We seek a minimum
|
S
|
|S|
satisfying:
p
⁡
(
y
∣
𝐱
S
)
=
p
⁡
(
y
∣
𝐱
)
.
p(y\mid\mathbf{x}_{S})=p(y\mid\mathbf{x}).
(1)
However, modeling
p
⁡
(
y
∣
𝐱
S
)
p(y\mid\mathbf{x}_{S})
is non-trivial as the dimensionality of the reduced vector
𝐱
S
\mathbf{x}_{S}
changes between instances.
A common strategy is to approximate
𝐱
S
\mathbf{x}_{S}
by a fixed-size vector
𝐳
:=
(
z
1
,
…
,
z
d
)
\mathbf{z}:=(z_{1},\ldots,z_{d})
in which
z
j
=
{
x
j
,
if
​
j
∈
S
,
x
^
j
,
if
​
j
∉
S
.
\displaystyle z_{j}=\begin{cases}x_{j},&\text{if }j\in S,\\
\hat{x}_{j},&\text{if }j\notin S.\end{cases}
(2)
where
j
∈
{
1
,
…
,
d
}
j\in\{1,\dots,d\}
and
𝐱
^
:=
(
x
^
1
,
…
,
x
^
d
)
∈
ℝ
d
\hat{\mathbf{x}}:=(\hat{x}_{1},\ldots,\hat{x}_{d})\in\mathbb{R}^{d}
represents uninformative replacement values such as
𝟎
\mathbf{0}
(
Chen et al., 2018
;
Yoon et al., 2018
;
Tagaris & Stafylopatis, 2020
;
Jethani et al., 2021
)
or a vector of feature means
(
Imrie et al., 2022
)
.
This approach introduces two problems that were discussed earlier. Specifically, removing features with
eq.
2
requires discrete feature selection, which is non-differentiable, and ablation to fixed values,
x
^
j
\hat{x}_{j}
, can be exploited by a jointly trained selector and predictor network to produce information leakage. To address these limitations, we reformulate both the selection mechanism and the replacement strategy.
Selection Mechanism.
To enable differentiable feature selection, we propose constructing
𝐳
\mathbf{z}
with a linear combination of the original signal,
x
j
x_{j}
, and a stochastic replacement value,
x
^
j
\hat{x}_{j}
:
z
j
=
m
j
​
x
j
+
(
1
−
m
j
)
​
x
^
j
z_{j}=m_{j}x_{j}+(1-m_{j})\hat{x}_{j}
(3)
where
m
j
∈
[
0
,
1
]
m_{j}\in[0,1]
and a higher
m
j
m_{j}
represents a higher likelihood that
j
∈
S
j\in S
. In other words, instead of replacing a proportion of features, we replace a proportion of each feature.
Under this setting, the instance-wise feature selection task is equivalent to finding the most parsimonious real-valued mask vector
𝐦
∈
[
0
,
1
]
d
\mathbf{m}\in[0,1]^{d}
such that
𝐳
=
𝐦
⊙
𝐱
+
(
1
−
𝐦
)
⊙
𝐱
^
,
and
\displaystyle\mathbf{z}=\mathbf{m}\odot\mathbf{x}+(1-\mathbf{m})\odot\hat{\mathbf{x}},\text{ and}
(4)
p
⁡
(
y
∣
𝐳
)
=
p
⁡
(
y
∣
𝐱
)
\displaystyle p(y\mid\mathbf{z})=p(y\mid\mathbf{x})
(5)
Replacement Strategy.
If the modified signal,
𝐳
{\boldsymbol{\mathbf{z}}}
, is distributed according to the original feature distribution, i.e.,
p
⁡
(
𝐙
)
=
p
⁡
(
𝐗
)
p({\boldsymbol{\mathbf{Z}}})=p({\boldsymbol{\mathbf{X}}})
, then the predictor cannot distinguish between the original and replaced features and information leakage becomes impossible. Consider the case where
𝐦
∈
{
0
,
1
}
d
\mathbf{m}\in\{0,1\}^{d}
is binary. In this context,
𝐱
^
=
(
𝐱
S
,
𝐱
^
S
¯
)
\hat{{\boldsymbol{\mathbf{x}}}}=({\boldsymbol{\mathbf{x}}}_{S},\hat{{\boldsymbol{\mathbf{x}}}}_{\bar{S}})
, where
S
¯
:=
D
\
S
\bar{S}:=D\backslash S
. No leakage is guaranteed when replacement values are drawn from the conditional distribution:
2
2
2
See Appendix
A.3
for full details.
𝐱
^
S
¯
∼
p
⁡
(
𝐗
S
¯
∣
𝐱
S
)
\hat{{\boldsymbol{\mathbf{x}}}}_{\bar{S}}\sim p(\mathbf{X}_{\bar{S}}\mid\mathbf{x}_{S})
(6)
However, accurately modeling and sampling from this conditional distribution is non-trivial. In practice, we sample replacement values from the product of the marginal distributions, akin to unary Quantitative Input Influence
(
Datta et al., 2016
)
:
𝐱
^
∼
∏
i
∈
D
p
⁡
(
X
i
)
\hat{\mathbf{x}}\sim\prod_{i\in D}{p}(X_{i})
(7)
Note that we write
𝐱
^
\hat{\mathbf{x}}
rather than
𝐱
^
S
¯
\hat{{\boldsymbol{\mathbf{x}}}}_{\bar{S}}
because with our continuous relaxation, all features have a proportion selected (and unselected) via the continuous masks
𝐦
∈
[
0
,
1
]
d
\mathbf{m}\in[0,1]^{d}
.
Marginal sampling is efficient to implement and is significantly harder to exploit than fixed-value ablation. For leakage to occur in fixed-value ablation, the predictor network simply needs to learn the significance of a single ablated value. For leakage to occur under marginal sampling, the predictor network must first learn the true joint distribution of the data, and then recognize when stochastic replacement values are out-of-distribution. Our experiments show the absence of leakage under marginal replacement, including in highly correlated settings. In Appendix
A.2
, we also explore an alternative method to approximate the conditional distribution.
2.1
Optimization
As in
Yoon et al. (2018)
, we relax (
1
) using the KL (Kullback-Leibler) divergence.
Let
𝒮
:
𝒳
→
2
{
1
,
…
,
d
}
\mathcal{S}:\mathcal{X}\to 2^{\{1,\ldots,d\}}
be a selector function that maps each input instance
𝐱
{\boldsymbol{\mathbf{x}}}
to an instance-specific subset of selected feature indices. For notational convenience, we write
𝐗
S
:=
{
X
i
}
i
∈
𝒮
⁡
(
𝐱
)
{\boldsymbol{\mathbf{X}}}_{S}:=\{X_{i}\}_{i\in{\mathcal{S}}({\boldsymbol{\mathbf{x}}})}
.
Minimizing the KL divergence between
p
⁡
(
Y
∣
𝐗
)
p(Y\mid{\boldsymbol{\mathbf{X}}})
and
p
⁡
(
Y
∣
𝐗
S
)
p(Y\mid{\boldsymbol{\mathbf{X}}}_{S})
is equivalent to minimizing the cross-entropy with respect to the selector function
𝒮
\mathcal{S}
:
min
𝒮
𝔼
𝐗
[
KL
(
p
(
Y
∣
𝐗
)
∥
p
(
Y
∣
𝐗
S
)
)
]
\displaystyle\min_{\mathcal{S}}\mathbb{E}_{{\boldsymbol{\mathbf{X}}}}\left[\mathrm{KL}\left(p(Y\mid{\boldsymbol{\mathbf{X}}})\,\|\,p(Y\mid{\boldsymbol{\mathbf{X}}}_{S})\right)\right]
=
min
𝒮
⁡
𝔼
𝐗
​
𝔼
Y
|
𝐗
​
[
log
⁡
p
⁡
(
Y
∣
𝐗
)
p
⁡
(
Y
∣
𝐗
S
)
]
\displaystyle=\min_{\mathcal{S}}\mathbb{E}_{{\boldsymbol{\mathbf{X}}}}\mathbb{E}_{Y\mid{\boldsymbol{\mathbf{X}}}}\left[\log\frac{p(Y\mid{\boldsymbol{\mathbf{X}}})}{p(Y\mid{\boldsymbol{\mathbf{X}}}_{S})}\right]
=
min
𝒮
⁡
𝔼
𝐗
​
𝔼
Y
|
𝐗
​
[
log
⁡
p
⁡
(
Y
∣
𝐗
)
−
log
⁡
p
⁡
(
Y
∣
𝐗
S
)
]
\displaystyle=\min_{\mathcal{S}}\mathbb{E}_{{\boldsymbol{\mathbf{X}}}}\mathbb{E}_{Y\mid{\boldsymbol{\mathbf{X}}}}\left[\log p(Y\mid{\boldsymbol{\mathbf{X}}})-\log p(Y\mid{\boldsymbol{\mathbf{X}}}_{S})\right]
=
min
𝒮
⁡
𝔼
𝐗
​
𝔼
Y
|
𝐗
​
[
log
⁡
p
⁡
(
Y
∣
𝐗
)
]
⏟
constant w.r.t.
​
𝒮
\displaystyle=\min_{\mathcal{S}}\underbrace{\mathbb{E}_{{\boldsymbol{\mathbf{X}}}}\mathbb{E}_{Y\mid{\boldsymbol{\mathbf{X}}}}[\log p(Y\mid{\boldsymbol{\mathbf{X}}})]}_{\text{constant w.r.t. }\mathcal{S}}
+
min
𝒮
⁡
𝔼
𝐗
​
𝔼
Y
|
𝐗
​
[
−
log
⁡
p
⁡
(
Y
∣
𝐗
S
)
]
\displaystyle\quad+\min_{\mathcal{S}}\mathbb{E}_{{\boldsymbol{\mathbf{X}}}}\mathbb{E}_{Y\mid{\boldsymbol{\mathbf{X}}}}[-\log p(Y\mid{\boldsymbol{\mathbf{X}}}_{S})]
≡
min
𝒮
⁡
𝔼
𝐗
​
𝔼
Y
|
𝐗
​
[
−
log
⁡
p
⁡
(
Y
∣
𝐗
S
)
]
.
\displaystyle\equiv\min_{\mathcal{S}}\mathbb{E}_{{\boldsymbol{\mathbf{X}}}}\mathbb{E}_{Y\mid{\boldsymbol{\mathbf{X}}}}[-\log p(Y\mid{\boldsymbol{\mathbf{X}}}_{S})].
(8)
In practice, the true conditional distribution of
p
⁡
(
Y
∣
𝐗
S
)
p(Y\mid{\boldsymbol{\mathbf{X}}}_{S})
is unknown and is approximated by the model induced distribution
p
θ
​
(
Y
∣
𝐗
S
)
p_{\theta}(Y\mid{\boldsymbol{\mathbf{X}}}_{S})
. This allows us to define the following loss:
ℒ
⁡
(
𝒮
,
θ
)
\displaystyle\mathcal{L}(\mathcal{S},\theta)
=
𝔼
(
𝐗
,
Y
)
∼
p
​
[
−
log
⁡
p
θ
​
(
Y
∣
𝐗
S
)
]
\displaystyle=\mathbb{E}_{({\boldsymbol{\mathbf{X}}},Y)\sim p}\left[-\log p_{\theta}\!\left(Y\mid{\boldsymbol{\mathbf{X}}}_{S}\right)\right]
+
λ
​
𝔼
𝐗
∼
p
X
​
[
‖
𝒮
⁡
(
𝐗
)
‖
]
\displaystyle\quad\;+\;\lambda\,\mathbb{E}_{{\boldsymbol{\mathbf{X}}}\sim p_{X}}\!\left[\|\mathcal{S}({\boldsymbol{\mathbf{X}}})\|\right]
(9)
where
∥
⋅
∥
\|\cdot\|
represents the
l
1
l_{1}
norm, encouraging sparse outputs from
𝒮
\mathcal{S}
.
λ
\lambda
is a regularization hyperparameter that balances minimizing the KL divergence against sparsity. For classification, the negative log-likelihood reduces to the standard cross-entropy loss.
