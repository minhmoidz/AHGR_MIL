# Detecting Breast Carcinoma Metastasis on Whole-Slide Images by Partially Subsampled Multiple Instance Learning

paper_id: arxiv:2604.17254v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Breast cancer is one of the most commonly diagnosed cancers in women globally.
As reported by
Bray et al. (2024)
, the year of 2022 has witnessed around 2.3 million novel cases and 666,000 fatalities resulting from this disease.
This high mortality rate underscores the urgency and importance of improving early detection and diagnosis.
In clinical practice, pathological needle biopsy is regarded as the gold standard for diagnosis
(
Waks and Winer, 2019
)
. Specifically, breast carcinoma is routinely identified by well-trained pathologists through checking of tissue slide stained with hematoxylin and eosin (H&E) under high-power microscopy
(
Wang et al., 2019
)
. Therefore, it is of great interest to automatically detect breast carcinoma in H&E tissues. To this end, various disease pattern detection methods are needed.
Disease pattern detection refers to the identification of specific patterns or characteristics of disease development by analyzing various data and signals
(
Rangayyan and Krishnan, 2024
)
.
In this regard, different types of disease pattern detection methods have been developed.
Particularly, various modern medical imaging techniques have been found useful
(
Mohammed et al., 2021
;
Houssein et al., 2021
)
.
For example,
Patz et al. (2014)
used a convolution model for low-dose computed tomography (CT) and chest X-ray to explore the effect of various screening scenarios on cancer overdiagnosis.
Liu et al. (2024)
proposed a robust high-dimensional regression with coefficient thresholding for detecting disorders with functional magnetic resonance imaging (fMRI) data.
A novel statistical disease-mapping framework was developed by
Liu et al. (2021)
to address the phenotypic and genetic heterogeneity across subjects and subpopulations.
However, the existing techniques for disease pattern detection are mainly used to detect abnormal anatomy and physiology of the body
(
Withers et al., 2021
)
.
They cannot observe details at the cellular level and thus cannot serve as the gold standard for cancer diagnosis.
To solve the problem, a new type of imaging technique, known as whole-slide image (WSI), has been developed and becomes increasingly popular for pathological diagnosis
(
Ghaznavi et al., 2013
)
.
Compared with traditional imaging techniques, WSI converts pathological slices containing tissue samples into digital images with ultrahigh resolution
(
Bejnordi et al., 2017
)
.
The most distinct feature of WSI is its capacity to produce images with remarkably high resolution, often exceeding billions of pixels on one single slide
(
Zhu et al., 2017
)
.
This capability enables a meticulous examination of cellular architecture and tissue morphology, which is essential for precision in medical diagnostics.
To deal with the WSI data, many practitioners advocate the idea of multiple instance learning
(
Hou et al., 2016
, MIL,)
.
Specifically, we treat each WSI sample as a bag, and label it by metastasis cell presence
(
Wang et al., 2022
)
.
Next, assume that each bag contains multiple randomly cropped sub-images (i.e., instances), which are labeled by metastasis cell presence.
Here, the goal is to train a model using instance features and bag-level responses for accurate metastasis prediction.
Many methods have been developed for detecting breast cancer metastasis under an MIL framework.
Carbonneau et al. (2018)
classified those methods into two groups.
The first group contains methods which rely on fully observed instance-level labels.
As reported by
Bejnordi et al. (2017)
,
those methods could be highly accurate in predicting at the instance level, but suffer from high labeling costs.
The second group focuses on bag-level labels only, resulting in highly accurate bag-level predictions
Chen et al. (2024)
.
For example,
Campanella et al. (2019)
proposed a deep learning framework that combines convolutional neural networks with recurrent neural networks under an MIL approach.
Lee et al. (2022)
introduced tumor-microenvironment-associated context learning using graph deep learning, which preserves the spatial relationships of each local feature.
However, their instance-level prediction performance is often considerably worse.
Meanwhile, detecting tumors at the instance level is of great clinical importance for patient diagnosis and monitoring
(
Ibrahim et al., 2020
)
.
Recently, the TransMIL method of
Shao et al. (2021)
encoded the spatial information of WSIs by the attention mechanism. They focused more on bag-level classification by aggregating the attention score.
Wu et al. (2024)
proposed a deep logistic regression model at the patch level with total variation regularization. Then, how to achieve highly accurate prediction results at both bag and instance levels simultaneously becomes a problem of great importance.
To solve the problem, we develop here a Gaussian mixture based MIL framework.
Specifically, we represent each instance by a feature vector, which is extracted by a pre-trained deep learning model.
We next impose on those feature vectors a multivariate Gaussian mixture model (GMM).
Similar methods utilizing Gaussian mixture models to describe instance-level features were developed by
Song et al. (2024)
, which takes a two-step procedure. In the first step, they convert a large amount of instance-level feature vectors into one single bag-level feature vector in a fully unsupervised way. In the second step, a downstream classification model based on this bag-level feature vector and bag-level labels is trained. In contrast, our method is a one-step and end-to-end learning method, which learns the probabilistic relationship between the bag-level label and a large amount of instance-level features directly in a weakly or supervised way. As a consequence, we develop a novel maximum likelihood estimator and refer to it as a bag-based maximum likelihood estimator (BMLE).
The BMLE can be computed by an appropriately designed EM algorithm.
The key merit of the BMLE is that only bag-level labels are needed
(
Li et al., 2018
)
.
However, the price paid for this convenience is that the statistical efficiency of the BMLE could be sacrificed to a large extent.
To make better use of the rich information contained in all instances, we further propose a subsampling-based maximum likelihood estimator (SMLE).
The SMLE combines the information from both the bag-level labels and the partially labeled instances
(
Deng et al., 2024
)
, which are selected by a carefully designed subsampling strategy.
Asymptotic theories are developed for the theoretical understanding of various estimators (i.e., the IMLE, BMLE, and SMLE).
Simulation studies are conducted to demonstrate the finite sample performance of the proposed methods. The robustness of our methods against various plausible model assumption violations is evaluated both theoretically and numerically.
The real data analysis on the CAMELYON16 dataset suggests that the SMLE performs better than the state-of-the-art (SOTA) result at both bag and instance levels.
The rest of the article is organized as follows. In Section
2
, we provide an overview and the applied motivation of the CAMELYON16 dataset for the analysis. The main methodology is developed in Section
3
.
Section
4
presents the simulation studies to demonstrate finite sample performance of the proposed estimators.
Section
5
studies the robustness of our methods against the plausible violation of the model assumptions both theoretically and numerically.
Section
6
presents the real data analysis on the CAMELYON16 dataset.
Finally, the article is concluded with a brief discussion by Section
7
and a short significance statement by Section
8
. All technical details and additional numerical studies are provided in the Appendices.

## Method

3.1
Instance-based Maximum Likelihood Estimator
Consider a collection of
N
N
independent bags (i.e., the WSI samples in our study) indexed by
1
≤
i
≤
N
1\leq i\leq N
.
Let
Y
i
∈
{
0
,
1
}
Y_{i}\in\{0,1\}
be the bag-level binary response of the
i
i
-th bag with
P
⁡
(
Y
i
=
1
)
=
α
∈
(
0
,
1
)
P(Y_{i}=1)=\alpha\in(0,1)
.
Here
Y
i
=
1
Y_{i}=1
if metastatic cells are detected in the
i
i
-th WSI sample, and
Y
i
=
0
Y_{i}=0
otherwise
(
Wang et al., 2022
)
.
Next, we assume a number of instances for each bag.
Here, an instance refers to a randomly cropped sub-image of the WSI sample with pre-specified sizes.
For notation simplicity, we assume that the number of instances in each bag
i
i
is the same and is given by
M
M
.
Define
A
i
​
m
∈
{
0
,
1
}
A_{im}\in\{0,1\}
to be the binary label associated with the
m
m
-th instance in the
i
i
-th bag.
Specifically,
A
i
​
m
=
1
A_{im}=1
if metastatic cells are detected in the
m
m
-th sub-image, and
A
i
​
m
=
0
A_{im}=0
otherwise.
If
Y
i
=
0
Y_{i}=0
, we should have
A
i
​
m
=
0
A_{im}=0
for every
1
≤
m
≤
M
1\leq m\leq M
.
In contrast, if
Y
i
=
1
Y_{i}=1
, we should have
A
i
​
m
A_{im}
s for different
1
≤
m
≤
M
1\leq m\leq M
independently generated with
P
⁡
(
A
i
​
m
=
1
|
Y
i
=
1
)
=
π
P(A_{im}=1|Y_{i}=1)=\pi
, where
π
\pi
is an unknown parameter to be estimated.
We next consider how to generate features.
Given
A
i
​
m
A_{im}
, we generate a
p
p
-dimensional feature vector
X
i
​
m
=
(
X
i
​
m
​
j
)
∈
ℝ
p
X_{im}=(X_{imj})\in\mathbb{R}^{p}
for each instance.
This is a feature vector extracted from sub-images by some well developed deep learning methods. Next, assume that the conditional distribution of
X
i
​
m
X_{im}
with both
Y
i
Y_{i}
and
A
i
=
{
A
i
​
m
:
1
≤
m
≤
M
}
A_{i}=\{A_{im}:1\leq m\leq M\}
given should depend on
A
i
​
m
A_{im}
only.
Given
Y
i
Y_{i}
and
A
i
​
m
A_{im}
, we assume that
X
i
​
m
X_{im}
s are independently generated without spatial dependence. More specifically, we assume for
X
i
​
m
X_{im}
with
A
i
​
m
=
k
A_{im}=k
given a multivariate Gaussian distribution with mean
μ
k
=
(
μ
k
​
j
:
1
≤
j
≤
p
)
∈
ℝ
p
\mu_{k}=(\mu_{kj}:1\leq j\leq p)\in\mathbb{R}^{p}
and covariance
Σ
=
(
σ
j
1
​
j
2
:
1
≤
j
1
,
j
2
≤
p
)
∈
ℝ
p
×
p
\Sigma=(\sigma_{j_{1}j_{2}}:1\leq j_{1},j_{2}\leq p)\in\mathbb{R}^{p\times p}
.
Define
ϕ
μ
,
Σ
(
x
)
=
(
2
π
)
−
p
/
2
|
Σ
|
−
1
/
2
exp
{
−
(
x
−
μ
)
⊤
Σ
−
1
(
x
−
μ
)
/
2
}
\phi_{\mu,\Sigma}(x)=(2\pi)^{-p/2}|\Sigma|^{-1/2}\exp\big\{-(x-\mu)^{\top}\Sigma^{-1}(x-\mu)\big/2\big\}
as the probability density function of the multivariate Gaussian distribution with mean
μ
∈
ℝ
p
\mu\in\mathbb{R}^{p}
and covariance
Σ
=
(
σ
j
1
​
j
2
)
∈
ℝ
p
×
p
\Sigma=\big(\sigma_{j_{1}j_{2}}\big)\in\mathbb{R}^{p\times p}
.
For an arbitrary square matrix
B
=
(
b
i
​
j
)
∈
ℝ
p
×
p
B=(b_{ij})\in\mathbb{R}^{p\times p}
, define a vectorization operator as
vec
(
B
)
=
(
b
i
​
j
:
1
≤
i
,
j
≤
p
)
∈
ℝ
p
2
\mbox{vec}(B)=(b_{ij}:1\leq i,j\leq p)\in\mathbb{R}^{p^{2}}
.
Moreover, if
B
B
is a symmetric matrix, define a half-vectorization operator as
vech
(
B
)
=
(
b
i
​
j
:
1
≤
i
≤
j
≤
p
)
∈
ℝ
p
⁡
(
p
+
1
)
/
2
\mbox{vech}(B)=(b_{ij}:1\leq i\leq j\leq p)\in\mathbb{R}^{p(p+1)/2}
. Then, there should exist a unique constant matrix
D
∈
ℝ
p
2
×
p
⁡
(
p
+
1
)
/
2
D\in\mathbb{R}^{p^{2}\times p(p+1)/2}
such that
vec
​
(
B
)
=
D
​
vech
​
(
B
)
\mbox{vec}(B)=D\mbox{vech}(B)
. Explicitly, we have
D
=
∑
i
≥
j
vec
​
(
T
i
​
j
)
​
u
i
​
j
⊤
D=\sum_{i\geq j}\mbox{vec}(T_{ij})u_{ij}^{\top}
, where
u
i
​
j
∈
ℝ
p
⁡
(
p
+
1
)
/
2
u_{ij}\in\mathbb{R}^{p(p+1)/2}
with the value
1
1
in the position
(
j
−
1
)
​
p
+
i
−
j
⁡
(
j
−
1
)
/
2
(j-1)p+i-j(j-1)/2
and
0
0
elsewhere, and
T
i
​
j
∈
ℝ
p
×
p
T_{ij}\in\mathbb{R}^{p\times p}
with
1
1
in positions
(
i
,
j
)
(i,j)
and
(
j
,
i
)
(j,i)
and zeros elsewhere. See
Magnus and Neudecker (2019)
for more technical details.
For better modeling flexibility, we can modify our model slightly, so that the heterogeneous covariance structure can be used.
This modification causes little difficulty to our subsequent algorithm development; see Appendix A.4 for the details.
However, it unfortunately leads to degraded predictive performance on the CAMELYON16 dataset.
This is because a large number of extra parameters are inevitably involved.
Therefore, we should keep this homogeneity assumption of variances in the following sections for better predictive performance on the CAMELYON16 dataset.
Note that
α
\alpha
can be easily estimated by
α
^
=
N
−
1
​
∑
i
=
1
N
Y
i
\widehat{\alpha}=N^{-1}\sum_{i=1}^{N}Y_{i}
.
Therefore, we should subsequently focus on the estimation of parameters
π
\pi
,
μ
1
\mu_{1}
,
μ
0
\mu_{0}
, and
Σ
\Sigma
.
Write
Ω
=
Σ
−
1
∈
ℝ
p
×
p
\Omega=\Sigma^{-1}\in\mathbb{R}^{p\times p}
as the precision matrix.
Define
Θ
=
(
π
,
μ
1
⊤
,
μ
0
⊤
,
vech
​
(
Ω
)
⊤
)
⊤
∈
ℝ
q
\Theta=\big(\pi,\mu_{1}^{\top},\mu_{0}^{\top},\mbox{vech}(\Omega)^{\top}\big)^{\top}\in\mathbb{R}^{q}
, where
q
=
p
2
/
2
+
5
​
p
/
2
+
1
q=p^{2}/2+5p/2+1
is the total number of parameters contained in
Θ
\Theta
. We start with the most ideal scenario, where the instance-level indicator
A
i
​
m
A_{im}
s are actually observed.
Then, the instance-level log-likelihood can be analytically spelled out as
ℒ
ins
​
(
Θ
)
=
∑
i
=
1
N
∑
m
=
1
M
Y
i
​
{
A
i
​
m
​
log
⁡
π
+
(
1
−
A
i
​
m
)
​
log
⁡
(
1
−
π
)
}
\displaystyle\mathcal{L}^{\mbox{ins}}(\Theta)=\sum_{i=1}^{N}\sum_{m=1}^{M}Y_{i}\Big\{A_{im}\log\pi+(1-A_{im})\log(1-\pi)\Big\}
+
∑
i
=
1
N
∑
m
=
1
M
(
1
−
A
i
​
m
)
log
ϕ
μ
0
,
Σ
(
X
i
​
m
)
+
∑
i
=
1
N
∑
m
=
1
M
A
i
​
m
log
ϕ
μ
1
,
Σ
(
X
i
​
m
)
.
\displaystyle+\sum_{i=1}^{N}\sum_{m=1}^{M}\Big(1-A_{im}\Big)\log\phi_{\mu_{0},\Sigma}\Big(X_{im}\Big)+\sum_{i=1}^{N}\sum_{m=1}^{M}A_{im}\log\phi_{\mu_{1},\Sigma}\Big(X_{im}\Big).
(1)
The instance-based maximum likelihood estimator (IMLE) can be then obtained by
π
^
ins
=
(
M
​
∑
i
=
1
N
Y
i
)
−
1
​
∑
i
=
1
N
∑
m
=
1
M
A
i
​
m
,
μ
^
1
ins
=
(
∑
i
=
1
N
∑
m
=
1
M
A
i
​
m
)
−
1
​
(
∑
i
=
1
N
∑
m
=
1
M
A
i
​
m
​
X
i
​
m
)
,
\displaystyle\widehat{\pi}^{\mbox{ins}}=\Big(M\sum\limits_{i=1}^{N}Y_{i}\Big)^{-1}\sum\limits_{i=1}^{N}\sum\limits_{m=1}^{M}A_{im},\quad\widehat{\mu}_{1}^{\mbox{ins}}=\Big(\sum\limits_{i=1}^{N}\sum\limits_{m=1}^{M}A_{im}\Big)^{-1}\Big(\sum\limits_{i=1}^{N}\sum\limits_{m=1}^{M}A_{im}X_{im}\Big),
μ
^
0
ins
=
{
∑
i
=
1
N
∑
m
=
1
M
(
1
−
A
i
​
m
)
}
−
1
​
{
∑
i
=
1
N
∑
m
=
1
M
(
1
−
A
i
​
m
)
​
X
i
​
m
}
,
\displaystyle\widehat{\mu}_{0}^{\mbox{ins}}=\Big\{\sum\limits_{i=1}^{N}\sum\limits_{m=1}^{M}\big(1-A_{im}\big)\Big\}^{-1}\Big\{\sum\limits_{i=1}^{N}\sum\limits_{m=1}^{M}\big(1-A_{im}\big)X_{im}\Big\},
Σ
^
ins
=
(
N
M
)
−
1
∑
i
=
1
N
∑
m
=
1
M
{
A
i
​
m
(
X
i
​
m
−
μ
^
1
ins
)
(
X
i
​
m
−
μ
^
1
ins
)
⊤
\displaystyle\widehat{\Sigma}^{\mbox{ins}}=(NM)^{-1}\sum\limits_{i=1}^{N}\sum\limits_{m=1}^{M}\Big\{A_{im}\big(X_{im}-\widehat{\mu}_{1}^{\mbox{ins}}\big)\big(X_{im}-\widehat{\mu}_{1}^{\mbox{ins}}\big)^{\top}
+
(
1
−
A
i
​
m
)
(
X
i
​
m
−
μ
^
0
ins
)
(
X
i
​
m
−
μ
^
0
ins
)
⊤
}
.
\displaystyle+\big(1-A_{im}\big)\big(X_{im}-\widehat{\mu}_{0}^{\mbox{ins}}\big)\big(X_{im}-\widehat{\mu}_{0}^{\mbox{ins}}\big)^{\top}\Big\}.
Define
Θ
^
ins
=
(
π
^
ins
,
μ
^
1
ins
⊤
,
μ
^
0
ins
⊤
,
vech
​
(
Ω
^
ins
)
⊤
)
⊤
∈
ℝ
q
\widehat{\Theta}^{\mbox{ins}}=\big(\widehat{\pi}^{\mbox{ins}},\widehat{\mu}_{1}^{\mbox{ins}\top},\widehat{\mu}_{0}^{\mbox{ins}\top},\mbox{vech}(\widehat{\Omega}^{\mbox{ins}})^{\top}\big)^{\top}\in\mathbb{R}^{q}
as the IMLE, where
Ω
^
ins
=
(
Σ
^
ins
)
−
1
\widehat{\Omega}^{\mbox{ins}}=\big(\widehat{\Sigma}^{\mbox{ins}}\big)^{-1}
.
Then,
Θ
^
ins
\widehat{\Theta}^{\mbox{ins}}
serves as an important benchmark for subsequent theoretical comparison.
Write
𝒜
=
∪
i
=
1
N
A
i
=
{
a
i
​
m
:
1
≤
i
≤
N
,
1
≤
m
≤
M
}
\mathcal{A}=\cup_{i=1}^{N}A_{i}=\{a_{im}:1\leq i\leq N,1\leq m\leq M\}
. Then, conditional on
𝒜
\mathcal{A}
, we have
π
^
ins
\widehat{\pi}^{\mbox{ins}}
,
μ
^
1
ins
\widehat{\mu}_{1}^{\mbox{ins}}
,
μ
^
0
ins
\widehat{\mu}_{0}^{\mbox{ins}}
, and
Σ
^
ins
\widehat{\Sigma}^{\mbox{ins}}
to be mutually independent with each other
(
Anderson, 2003
)
. However, these quantities (i.e.,
π
^
ins
\widehat{\pi}^{\mbox{ins}}
,
μ
^
1
ins
\widehat{\mu}_{1}^{\mbox{ins}}
,
μ
^
0
ins
\widehat{\mu}_{0}^{\mbox{ins}}
, and
Σ
^
ins
\widehat{\Sigma}^{\mbox{ins}}
) are all dependent on
𝒜
\mathcal{A}
marginally. Therefore, they are not strictly independent of each other in terms of finite sample distribution. Nevertheless, whether they are mutually independent of each other asymptotically is not immediately clear.
Define
⊗
\otimes
to represent the Kronecker product.
For arbitrary matrices
A
=
(
A
i
,
j
)
∈
ℝ
m
1
×
n
1
A=(A_{i,j})\in\mathbb{R}^{m_{1}\times n_{1}}
and
B
=
(
B
k
,
l
)
∈
ℝ
m
2
×
n
2
B=(B_{k,l})\in\mathbb{R}^{m_{2}\times n_{2}}
, their Kronecker product
C
=
A
⊗
B
∈
ℝ
m
1
​
n
1
×
m
2
​
n
2
C=A\otimes B\in\mathbb{R}^{m_{1}n_{1}\times m_{2}n_{2}}
is defined entry-wise as
C
(
i
−
1
)
​
p
+
k
,
(
j
−
1
)
​
q
+
l
=
A
i
,
j
×
B
k
,
l
C_{(i-1)p+k,(j-1)q+l}=A_{i,j}\times B_{k,l}
. We therefore develop the following theorem to describe the asymptotic behavior of
Θ
^
ins
\widehat{\Theta}^{\mbox{ins}}
.
Theorem 1
.
We have
N
​
M
(
Θ
^
ins
−
Θ
)
→
d
N
{
0
,
(
Ω
ins
)
−
1
}
\sqrt{NM}\big(\widehat{\Theta}^{\mbox{ins}}-\Theta\big)\rightarrow_{d}N\big\{0,(\Omega^{\mbox{ins}})^{-1}\big\}
as
min
⁡
(
N
,
M
)
→
∞
\min(N,M)\rightarrow\infty
, where
Ω
ins
=
diag
​
{
α
​
π
−
1
​
(
1
−
π
)
−
1
,
α
​
π
​
Ω
,
(
1
−
α
​
π
)
​
Ω
,
2
−
1
​
D
⊤
​
(
Σ
⊗
Σ
)
​
D
}
∈
ℝ
q
×
q
\Omega^{\mbox{ins}}=\mbox{diag}\big\{\alpha\pi^{-1}(1-\pi)^{-1},\alpha\pi\Omega,(1-\alpha\pi)\Omega,2^{-1}D^{\top}(\Sigma\otimes\Sigma)D\big\}\in\mathbb{R}^{q\times q}
, and “
→
d
\rightarrow_{d}
" stands for converging in distribution.
The detailed proof of Theorem
1
is provided in Appendix C.1.
Note that
Σ
\Sigma
can be practically estimated by
Σ
^
ins
\widehat{\Sigma}^{\mbox{ins}}
,
Ω
\Omega
by
(
Σ
^
ins
)
−
1
\big(\widehat{\Sigma}^{\mbox{ins}}\big)^{-1}
,
α
\alpha
by
α
^
\widehat{\alpha}
, and
π
\pi
by
π
^
ins
\widehat{\pi}^{\mbox{ins}}
. This leads to an estimated precision matrix
Ω
^
ins
=
diag
​
{
α
^
​
(
π
^
ins
)
−
1
​
(
1
−
π
^
ins
)
−
1
,
α
^
​
π
^
ins
​
(
Σ
^
ins
)
−
1
,
(
1
−
α
^
​
π
^
ins
)
​
(
Σ
^
ins
)
−
1
,
2
−
1
​
D
⊤
​
(
Σ
^
ins
⊗
Σ
^
ins
)
​
D
}
∈
ℝ
q
×
q
\widehat{\Omega}^{\mbox{ins}}=\mbox{diag}\big\{\widehat{\alpha}(\widehat{\pi}^{\mbox{ins}})^{-1}(1-\widehat{\pi}^{\mbox{ins}})^{-1},\widehat{\alpha}\widehat{\pi}^{\mbox{ins}}(\widehat{\Sigma}^{\mbox{ins}})^{-1},(1-\widehat{\alpha}\widehat{\pi}^{\mbox{ins}})(\widehat{\Sigma}^{\mbox{ins}})^{-1},2^{-1}D^{\top}(\widehat{\Sigma}^{\mbox{ins}}\otimes\widehat{\Sigma}^{\mbox{ins}})D\big\}\in\mathbb{R}^{q\times q}
for the asymptotic precision matrix
Ω
ins
\Omega^{\mbox{ins}}
. Therefore, by Slutsky’s Theorem and the Continuous-Mapping Theorem
(
Van der Vaart, 2000
)
, Theorem
1
can be re-write as
(
Ω
^
ins
)
1
/
2
N
​
M
(
Θ
^
ins
−
Θ
)
→
d
N
(
0
,
I
q
)
(\widehat{\Omega}^{\mbox{ins}})^{1/2}\sqrt{NM}\big(\widehat{\Theta}^{\mbox{ins}}-\Theta\big)\rightarrow_{d}N(0,I_{q})
. We then obtain a studentized asymptotic distribution with a variance
I
q
I_{q}
that does not depend on the parameters being estimated.
From Theorem
1
, we find that different components of
Θ
^
ins
\widehat{\Theta}^{\mbox{ins}}
(i.e.,
π
^
ins
\widehat{\pi}^{\mbox{ins}}
,
μ
^
1
ins
\widehat{\mu}_{1}^{\mbox{ins}}
,
μ
^
0
ins
\widehat{\mu}_{0}^{\mbox{ins}}
and
Ω
^
ins
\widehat{\Omega}^{\mbox{ins}}
) are independent with each other asymptotically.
Consider two special cases. The first special case is
α
=
1
\alpha=1
. In this case, all the bags are positive.
Therefore, the problem reduces to a standard GMM with observed labels at the instance level.
In this case, the asymptotic distribution of
Θ
^
ins
\widehat{\Theta}^{\mbox{ins}}
has been given in
Anderson (2003)
.
The second special case is
α
=
0
\alpha=0
. In this case, all bags and thus the instances are negative.
Therefore, neither
π
\pi
nor
μ
1
\mu_{1}
can be estimated consistently.
However, both the parameters
μ
0
\mu_{0}
and
Σ
\Sigma
are not much affected.
3.2
Bag-based Maximum Likelihood Estimator
The IMLE discussed in Section
3.1
is easy to compute and enjoys nice theoretical properties.
Unfortunately, in real practice, the binary instance-level indicator
A
i
​
m
A_{im}
s are often too expensive to be fully observed.
Instead, we often observe the bag-level response
Y
i
Y_{i}
s only.
Accordingly, we can only obtain the bag-level log-likelihood function as
ℒ
bag
​
(
Θ
)
=
∑
i
=
1
N
(
1
−
Y
i
)
​
∑
m
=
1
M
log
⁡
ϕ
μ
0
,
Σ
​
(
X
i
​
m
)
\displaystyle\mathcal{L}^{\mbox{bag}}(\Theta)=\sum\limits_{i=1}^{N}\Big(1-Y_{i}\Big)\sum\limits_{m=1}^{M}\log\phi_{\mu_{0},\Sigma}\Big(X_{im}\Big)
+
∑
i
=
1
N
Y
i
∑
m
=
1
M
log
{
π
ϕ
μ
1
,
Σ
(
X
i
​
m
)
+
(
1
−
π
)
ϕ
μ
0
,
Σ
(
X
i
​
m
)
}
.
\displaystyle+\sum\limits_{i=1}^{N}Y_{i}\sum\limits_{m=1}^{M}\log\bigg\{\pi\phi_{\mu_{1},\Sigma}\Big(X_{im}\Big)+\Big(1-\pi\Big)\phi_{\mu_{0},\Sigma}\Big(X_{im}\Big)\bigg\}.
(2)
Subsequently, a bag-based maximum likelihood estimator (BMLE) can be defined as
Θ
^
bag
=
arg
⁡
max
Θ
​
ℒ
bag
​
(
Θ
)
=
(
π
^
bag
,
μ
^
1
bag
⊤
,
μ
^
0
bag
⊤
,
vech
​
(
Ω
^
bag
)
⊤
)
⊤
∈
ℝ
q
\widehat{\Theta}^{\mbox{bag}}=\arg\max_{\Theta}\mathcal{L}^{\mbox{bag}}(\Theta)=\big(\widehat{\pi}^{\mbox{bag}},\widehat{\mu}_{1}^{\mbox{bag}\top},\widehat{\mu}_{0}^{\mbox{bag}\top},\mbox{vech}(\widehat{\Omega}^{\mbox{bag}})^{\top}\big)^{\top}\in\mathbb{R}^{q}
, where
Ω
^
bag
=
(
Σ
^
bag
)
−
1
\widehat{\Omega}^{\mbox{bag}}=\big(\widehat{\Sigma}^{\mbox{bag}}\big)^{-1}
is the estimated precision matrix. To numerically compute
Θ
^
bag
\widehat{\Theta}^{\mbox{bag}}
, an Expectation-Maximization (EM) algorithm can be developed with the details given in Appendix A.1.
We next study the asymptotic properties of the BMLE
Θ
^
bag
\widehat{\Theta}^{\mbox{bag}}
by the following theorem.
Theorem 2
.
We have
N
​
M
(
Θ
^
bag
−
Θ
)
→
d
N
{
0
,
(
Ω
bag
)
−
1
}
\sqrt{NM}\big(\widehat{\Theta}^{\mbox{bag}}-\Theta\big)\rightarrow_{d}N\big\{0,\big(\Omega^{\mbox{bag}}\big)^{-1}\big\}
as
min
⁡
(
N
,
M
)
→
∞
\min(N,M)\rightarrow\infty
.
The analytical details of
Ω
bag
\Omega^{\mbox{bag}}
and the detailed proof of Theorem
2
are provided in Appendix C.2.
By Theorem 2, we know that the BMLE
Θ
^
bag
\widehat{\Theta}^{\mbox{bag}}
is
N
​
M
\sqrt{NM}
-consistent and asymptotically normal.
However, it has a different asymptotic covariance matrix as compared with that of the IMLE
Θ
^
ins
\widehat{\Theta}^{\mbox{ins}}
. Therefore, it is of great interest to compare their relative efficiency. Intuitively, we should expect that
Θ
^
ins
\widehat{\Theta}^{\mbox{ins}}
to be statistically more efficient than
Θ
^
bag
\widehat{\Theta}^{\mbox{bag}}
, since
Θ
^
ins
\widehat{\Theta}^{\mbox{ins}}
enjoys more information provided by the instance-level labels as compared with
Θ
^
bag
\widehat{\Theta}^{\mbox{bag}}
.
However, the theoretical difference between
Θ
^
ins
\widehat{\Theta}^{\mbox{ins}}
and
Θ
^
bag
\widehat{\Theta}^{\mbox{bag}}
in terms of the asymptotic efficiency is not immediately clear.
To gain some understanding, we can analyze their difference in terms of their asymptotic precision matrices (instead of the asymptotic variance matrices) due to their analytical simplicity. More specifically, define this difference as
Δ
bag
ins
=
Ω
ins
−
Ω
bag
\Delta_{\mbox{bag}}^{\mbox{ins}}=\Omega^{\mbox{ins}}-\Omega^{\mbox{bag}}
and
π
~
i
​
m
=
P
⁡
(
A
i
​
m
=
1
|
X
i
​
m
,
Y
i
)
\widetilde{\pi}_{im}=P(A_{im}=1|X_{im},Y_{i})
to be the posterior probability of
A
i
​
m
A_{im}
given both
X
i
​
m
X_{im}
and
Y
i
Y_{i}
.
It can then be verified that
Δ
bag
ins
=
E
⁡
{
π
~
i
​
m
​
(
1
−
π
~
i
​
m
)
​
δ
1
​
δ
1
⊤
}
\Delta_{\mbox{bag}}^{\mbox{ins}}=E\big\{\widetilde{\pi}_{im}(1-\widetilde{\pi}_{im})\delta_{1}\delta_{1}^{\top}\big\}
, where
δ
1
=
{
π
−
1
​
(
1
−
π
)
−
1
,
(
X
i
​
m
−
μ
1
)
⊤
​
Ω
,
−
(
X
i
​
m
−
μ
0
)
⊤
​
Ω
,
−
2
−
1
​
D
⊤
​
vec
​
(
(
X
i
​
m
−
μ
1
)
​
(
X
i
​
m
−
μ
1
)
⊤
−
(
X
i
​
m
−
μ
0
)
​
(
X
i
​
m
−
μ
0
)
⊤
)
⊤
}
⊤
∈
ℝ
q
\delta_{1}=\big\{\pi^{-1}(1-\pi)^{-1},(X_{im}-\mu_{1})^{\top}\Omega,-(X_{im}-\mu_{0})^{\top}\Omega,-2^{-1}D^{\top}\mbox{vec}((X_{im}-\mu_{1})(X_{im}-\mu_{1})^{\top}-(X_{im}-\mu_{0})(X_{im}-\mu_{0})^{\top})^{\top}\big\}^{\top}\in\mathbb{R}^{q}
.
The verification details are given in Appendix C.3.
Note that
Δ
bag
ins
\Delta_{\mbox{bag}}^{\mbox{ins}}
is a positive semi-definite matrix.
Therefore, as one might expect,
Θ
^
ins
\widehat{\Theta}^{\mbox{ins}}
is statistically more efficient than
Θ
^
bag
\widehat{\Theta}^{\mbox{bag}}
. However, it seems that the difference should vanish if
π
~
i
​
m
​
(
1
−
π
~
i
​
m
)
→
0
\widetilde{\pi}_{im}\big(1-\widetilde{\pi}_{im}\big)\rightarrow 0
. Interestingly, this happens to be the case, where positive and negative instances can be differentiated from each other easily. This is because
π
~
i
​
m
​
(
1
−
π
~
i
​
m
)
→
0
\widetilde{\pi}_{im}\big(1-\widetilde{\pi}_{im}\big)\rightarrow 0
implies that either
π
~
i
​
m
→
0
\widetilde{\pi}_{im}\rightarrow 0
or
π
~
i
​
m
→
1
\widetilde{\pi}_{im}\rightarrow 1
. This implies that the positive and negative cases can be differentiated from each other easily.
3.3
Subsampling-based Maximum Likelihood Estimator
The merit of the bag-level learning mentioned above is that only bag-level labels are needed for instance-level prediction
(
Li et al., 2018
)
.
Note that the labeling cost needed for each bag is considerably lower than that of the instance-level labels
(
Liu et al., 2012
)
.
This is mainly due to the following reasons.
Firstly, to claim
Y
i
=
0
Y_{i}=0
for a given whole image, pathologists have to examine every
A
i
​
m
A_{im}
and make sure that
A
i
​
m
=
0
A_{im}=0
for every instance
1
≤
m
≤
M
1\leq m\leq M
.
This makes the effort to claim a bag-level label
Y
i
=
0
Y_{i}=0
and all instance-level labels
A
i
​
m
=
0
A_{im}=0
for every instance
1
≤
m
≤
M
1\leq m\leq M
nearly identical.
Nevertheless, the story changes dramatically if the pathologists wish to claim a positive case with
Y
i
=
1
Y_{i}=1
.
In this case, as long as one positive instance (i.e., a metastatic sub-region) is detected, the pathologists can stop the examination process immediately.
This leads to a significant reduction in labeling cost, since the size of WSI is often huge and thus the total number of
A
i
​
m
A_{im}
s is often large.
This makes detecting the
A
i
​
m
A_{im}
s for every
1
≤
m
≤
M
1\leq m\leq M
much harder than
Y
i
Y_{i}
s for the case with
Y
i
=
1
Y_{i}=1
.
However, there is no free lunch.
The price paid for this convenience is that the statistical efficiency of
Θ
^
bag
\widehat{\Theta}^{\mbox{bag}}
could be sacrificed to some extent.
If the desired estimation accuracy is high, the total number of bags must be relatively large.
This might be a practically appealing solution, if the bag sample size can be easily increased.
Unfortunately, this is often not the case in real practice.
Instead, the bag samples are often very difficult or costly to obtain
(
Zhou et al., 2023a
)
.
As we mentioned in Section
2
, in the CAMELYON16 dataset, each bag sample corresponds to a WSI sample, which corresponds to one patient who has undergone surgery treatment in one of the two hospitals in the Netherlands
(
Bejnordi et al., 2017
)
.
Since the number of patients cannot be easily increased, the bag sample size cannot be arbitrarily enlarged.
Since arbitrarily enlarging the bag sample size is often practically infeasible, how to make better use of the rich information contained in instances (without enlarging the bag sample size) becomes a promising direction.
To this end, we develop here a subsampling-based method.
Note that the negative bags contain negative instances only.
Comparatively, the positive instances are much more scarce and thus valuable. Therefore, we are motivated to provide more labels for those instances contained in positive bags with particular interest in positive instances. Specifically, define for the
m
m
-th instance in the
i
i
-th bag a binary subsampling indicator
S
i
​
m
∈
{
0
,
1
}
S_{im}\in\{0,1\}
. Note that we are more interested in subsampling those positive instances, since a large number of negative instances have been provided by the negative bags already. Since we only subsample the instances from a positive bag, we should have
S
i
​
m
=
0
S_{im}=0
for every
Y
i
=
0
Y_{i}=0
.
Then, how to design the subsampling probability
P
⁡
(
S
i
​
m
|
X
i
​
m
,
Y
i
=
1
)
P(S_{im}|X_{im},Y_{i}=1)
for positive bags becomes the critical issue.
Ideally, the subsampling probability should be monotonically related to the positive instance probability
π
i
​
m
=
P
⁡
(
A
i
​
m
=
1
|
X
i
​
m
,
Y
i
=
1
)
\pi_{im}=P(A_{im}=1|X_{im},Y_{i}=1)
. In other words, the more likely an instance is to be positive, the more possible it should be sampled. Under our model assumption, it can be easily verified that
π
i
​
m
=
π
​
ϕ
μ
1
,
Σ
​
(
X
i
​
m
)
π
​
ϕ
μ
1
,
Σ
​
(
X
i
​
m
)
+
(
1
−
π
)
​
ϕ
μ
0
,
Σ
​
(
X
i
​
m
)
=
exp
⁡
(
α
0
+
X
i
​
m
⊤
​
β
)
1
+
exp
⁡
(
α
0
+
X
i
​
m
⊤
​
β
)
,
\displaystyle\pi_{im}=\frac{\pi\phi_{\mu_{1},\Sigma}(X_{im})}{\pi\phi_{\mu_{1},\Sigma}(X_{im})+(1-\pi)\phi_{\mu_{0},\Sigma}(X_{im})}=\frac{\exp\big(\alpha_{0}+X_{im}^{\top}\beta\big)}{1+\exp\big(\alpha_{0}+X_{im}^{\top}\beta\big)},
(3)
where
α
0
=
(
μ
0
⊤
​
Ω
​
μ
0
−
μ
1
⊤
​
Ω
​
μ
1
)
/
2
+
log
⁡
{
(
1
−
π
)
−
1
​
π
}
\alpha_{0}=\big(\mu_{0}^{\top}\Omega\mu_{0}-\mu_{1}^{\top}\Omega\mu_{1}\big)\big/2+\log\big\{(1-\pi)^{-1}\pi\big\}
and
β
=
Ω
⁡
(
μ
1
−
μ
0
)
\beta=\Omega(\mu_{1}-\mu_{0})
. In other words, the instance-level positive probability
π
i
​
m
\pi_{im}
is a monotonically increasing function in
X
i
​
m
⊤
​
β
X_{im}^{\top}\beta
. Therefore, we are motivated to design a subsampling strategy for
S
i
​
m
S_{im}
as
P
⁡
(
S
i
​
m
=
1
|
X
i
​
m
,
Y
i
=
1
)
=
exp
⁡
(
α
n
+
X
i
​
m
⊤
​
β
)
1
+
exp
⁡
(
α
n
+
X
i
​
m
⊤
​
β
)
=
γ
i
​
m
.
\displaystyle P\Big(S_{im}=1\Big|X_{im},Y_{i}=1\Big)=\frac{\exp\big(\alpha_{n}+X_{im}^{\top}\beta\big)}{1+\exp\big(\alpha_{n}+X_{im}^{\top}\beta\big)}=\gamma_{im}.
(4)
Compared with
π
i
​
m
\pi_{im}
, the only difference about
γ
i
​
m
\gamma_{im}
is that the model parameter
α
0
\alpha_{0}
in (
3
) is replaced by the hyperparameter
α
n
\alpha_{n}
in (
4
). The former is initially determined by the population distribution about
X
i
​
m
X_{im}
and therefore cannot be artificially modified. In contrast, the latter is a human-specified hyperparameter, which is used for controlling the overall subsampling fraction
γ
=
E
⁡
(
∑
i
=
1
N
∑
m
=
1
M
S
i
​
m
|
X
i
​
m
,
Y
i
)
​
(
M
​
∑
i
=
1
N
Y
i
)
−
1
=
(
M
​
∑
i
=
1
N
Y
i
)
−
1
​
(
∑
i
=
1
N
∑
m
=
1
M
Y
i
​
γ
i
​
m
)
\gamma=E\big(\sum_{i=1}^{N}\sum_{m=1}^{M}S_{im}\big|X_{im},Y_{i}\big)\big(M\sum_{i=1}^{N}Y_{i}\big)^{-1}=\big(M\sum_{i=1}^{N}Y_{i}\big)^{-1}\big(\sum_{i=1}^{N}\sum_{m=1}^{M}Y_{i}\gamma_{im}\big)
. Ideally, the optimal value of
α
n
\alpha_{n}
should be as large as possible, since a larger
α
n
\alpha_{n}
leads to a larger portion of annotated samples and then better statistical efficiency.
Therefore, one should set
α
n
\alpha_{n}
as large as possible in real practice, as long as one can afford the associated time and financial cost.
To practically implement this strategy, the unknown parameter
β
\beta
in (
4
) needs to be estimated.
Note that it can be easily estimated by
β
^
=
Ω
^
bag
​
(
μ
^
1
bag
−
μ
^
0
bag
)
\widehat{\beta}=\widehat{\Omega}^{\mbox{bag}}\big(\widehat{\mu}_{1}^{\mbox{bag}}-\widehat{\mu}_{0}^{\mbox{bag}}\big)
.
That leads to the plug-in subsampling probability
γ
^
i
​
m
=
exp
⁡
(
α
n
+
X
i
​
m
⊤
​
β
^
)
/
{
1
+
exp
⁡
(
α
n
+
X
i
​
m
⊤
​
β
^
)
}
\widehat{\gamma}_{im}=\exp\big(\alpha_{n}+X_{im}^{\top}\widehat{\beta}\big)\big/\big\{1+\exp(\alpha_{n}+X_{im}^{\top}\widehat{\beta})\big\}
.
We then generate
S
i
​
m
S_{im}
s according to
P
⁡
(
S
i
​
m
|
X
i
​
m
,
Y
i
=
1
,
β
^
)
=
γ
^
i
​
m
P(S_{im}|X_{im},Y_{i}=1,\widehat{\beta})=\widehat{\gamma}_{im}
.
Given the instance-level labels obtained by the above subsampling strategy, we should be able to estimate the parameters of interest more accurately than the BMLE
Θ
^
bag
\widehat{\Theta}^{\mbox{bag}}
.
Accordingly, we develop below an estimator based on the following likelihood function.
The idea is to combine the information from both the bag-level labels and the partially labeled instances to form a more accurate estimator. The subsample-based log-likelihood function is given as
ℒ
sub
(
Θ
)
=
∑
i
=
1
N
Y
i
∑
m
=
1
M
[
log
{
π
ϕ
μ
1
,
Σ
(
X
i
​
m
)
+
(
1
−
π
)
ϕ
μ
0
​
Σ
(
X
i
​
m
)
}
+
S
i
​
m
{
A
i
​
m
log
π
i
​
m
\displaystyle\mathcal{L}^{\mbox{sub}}(\Theta)=\sum_{i=1}^{N}Y_{i}\sum_{m=1}^{M}\bigg[\log\Big\{\pi\phi_{\mu_{1},\Sigma}\big(X_{im}\big)+\big(1-\pi\big)\phi_{\mu_{0}\Sigma}\big(X_{im}\big)\Big\}+S_{im}\Big\{A_{im}\log\pi_{im}
+
(
1
−
A
i
​
m
)
log
(
1
−
π
i
​
m
)
}
]
+
∑
i
=
1
N
(
1
−
Y
i
)
∑
m
=
1
M
log
ϕ
μ
0
,
Σ
(
X
i
​
m
)
.
\displaystyle+\big(1-A_{im}\big)\log\big(1-\pi_{im}\big)\Big\}\bigg]+\sum_{i=1}^{N}\Big(1-Y_{i}\Big)\sum_{m=1}^{M}\log\phi_{\mu_{0},\Sigma}\big(X_{im}\big).
(5)
Note that the log-likelihood function (
5
) contains the information from both the subsampled instances and the bag-level labels, which is analytically derived in Appendix A.2.
This leads to a subsample-based maximum likelihood estimator (SMLE) as
Θ
^
sub
=
arg
⁡
max
Θ
​
ℒ
sub
​
(
Θ
)
\widehat{\Theta}^{\mbox{sub}}=\arg\max_{\Theta}\mathcal{L}^{\mbox{sub}}(\Theta)
. To numerically compute
Θ
^
sub
\widehat{\Theta}^{\mbox{sub}}
, another EM algorithm can be developed with the details given in Appendix A.3.
Subsequently, the theoretical properties of
Θ
^
sub
\widehat{\Theta}^{\mbox{sub}}
are given by the following theorem.
Theorem 3
.
We have
N
​
M
(
Θ
^
sub
−
Θ
)
→
d
N
{
0
,
(
Ω
sub
)
−
1
}
\sqrt{NM}\big(\widehat{\Theta}^{\mbox{sub}}-\Theta\big)\rightarrow_{d}N\big\{0,(\Omega^{\mbox{sub}})^{-1}\big\}
as
min
⁡
(
N
,
M
)
→
∞
\min(N,M)\rightarrow\infty
.
The analytical details of
Ω
sub
\Omega^{\mbox{sub}}
and the detailed proof of Theorem
3
are provided in Appendix C.4.
Theorem
3
leads to a number of interesting findings. First, we find that
Θ
^
sub
\widehat{\Theta}^{\mbox{sub}}
remains
N
​
M
\sqrt{NM}
-consistent and asymptotically normal, even though those annotated instances included in (
5
) are not selected in a completely random manner. This is mainly because our subsampling indicator
S
i
​
m
S_{im}
is a random variable depending on
X
i
​
m
X_{im}
s and
Y
i
Y_{i}
s only. It is remarkable that, conditional on
X
i
​
m
X_{im}
s and
Y
i
Y_{i}
s,
S
i
​
m
S_{im}
and
A
i
​
m
A_{im}
are mutually independent. Meanwhile, the only component related to the subsampling instances in (
5
) is those observed log-likelihood
{
A
i
​
m
​
log
⁡
π
i
​
m
+
(
1
−
A
i
​
m
)
​
log
⁡
(
1
−
π
i
​
m
)
}
\big\{A_{im}\log\pi_{im}+(1-A_{im})\log(1-\pi_{im})\big\}
for every
(
i
,
m
)
(i,m)
with
S
i
​
m
=
1
S_{im}=1
. As one can see, this is a conditional log-likelihood function with
A
i
​
m
A_{im}
playing the role of response and
(
X
i
​
m
,
Y
i
)
(X_{im},Y_{i})
s playing the role of covariates. This makes our subsampling mechanism (as represented by
S
i
​
m
S_{im}
) missing at random, instead of nonignorable missing
(
Rubin, 1976
;
Little and Rubin, 2019
)
.
Second, from the proof in Appendix C.4, we find that the conclusion of Theorem
3
remains valid, as long as
β
^
\widehat{\beta}
is consistent.
Therefore, it is not necessary to use the full sample size to estimate
β
\beta
.
Instead, we can consider a reduced sample size for estimating
β
^
\widehat{\beta}
so that the initial computational cost can be greatly reduced.
The resulting final estimator
Θ
^
sub
\widehat{\Theta}^{\mbox{sub}}
should maintain the same asymptotic efficiency, which should be numerically validated in subsequent simulation studies.
Last, we compare the relative efficiency of the SMLE
Θ
^
sub
\widehat{\Theta}^{\mbox{sub}}
with that of the BMLE
Θ
^
bag
\widehat{\Theta}^{\mbox{bag}}
obtained in Section
3.2
.
To this end, define
Δ
bag
sub
=
Ω
sub
−
Ω
bag
\Delta_{\mbox{bag}}^{\mbox{sub}}=\Omega^{\mbox{sub}}-\Omega^{\mbox{bag}}
.
Similar to Appendix C.3, it can be verified that
Δ
bag
sub
=
E
⁡
{
γ
i
​
m
​
π
~
i
​
m
​
(
1
−
π
~
i
​
m
)
​
δ
1
​
δ
1
⊤
}
\Delta_{\mbox{bag}}^{\mbox{sub}}=E\big\{\gamma_{im}\widetilde{\pi}_{im}(1-\widetilde{\pi}_{im})\delta_{1}\delta_{1}^{\top}\big\}
.
This is a positive semi-definite matrix, which implies that the SMLE
Θ
^
sub
\widehat{\Theta}^{\mbox{sub}}
is statistically more efficient than the BMLE
Θ
^
bag
\widehat{\Theta}^{\mbox{bag}}
uniformly.
This is not surprising, since
Θ
^
bag
\widehat{\Theta}^{\mbox{bag}}
utilizes the information provided by bag-level labels only. In contrast,
Θ
^
sub
\widehat{\Theta}^{\mbox{sub}}
also benefits from the sub-sampled instances. The relative difference in terms of
Δ
bag
sub
\Delta_{\mbox{bag}}^{\mbox{sub}}
vanishes as the subsampling fraction
γ
\gamma
goes to
0
0
. In this case, the SMLE becomes the BMLE. On the other hand, if the subsampling fraction
γ
\gamma
approaches
1
1
, then the SMLE
Θ
^
sub
\widehat{\Theta}^{\mbox{sub}}
becomes the IMLE. This interesting theoretical finding is to be numerically verified in
Study 4
of the subsequent section.
Fig 2:
The illustration of the pipeline.
Finally, to comprehensively illustrate the application of our methods, we present a detailed pipeline in Figure
2
. This pipeline provides a clear and sequential overview of the entire process.
First, each WSI is considered as a bag containing multiple instances.
Each instance corresponds to a randomly cropped sub-image from the WSI.
These instances are then converted into feature vectors extracted by a pre-trained deep learning model.
Second, we generate the corresponding instance-level and bag-level labels.
Specifically, a bag-level label can be defined based on whether metastasis cells exist in the WSI.
An instance-level label can be defined based on whether metastasis cells exist in the sub-image.
Third, we implement our three proposed algorithms depending on different levels of labels. Lastly, we obtain the prediction results.
