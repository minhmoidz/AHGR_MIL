# Cluster-Level Sparse Multi-Instance Learning for Whole-Slide Images

paper_id: dblp:journals/corr/abs-2509-11034
tier: H
source_used: html_arxiv
warning: none

## Intro

The paradigm of multi-instance learning (MIL) has become indispensable in analyzing complex, weakly labeled datasets where data objects (e.g., histopathology slides, satellite images) are represented as unordered collections of instances. The standard MIL assumption posits that a bag is positive if at least one instance is positive, and negative if all instances are negative.
In medical imaging, for example, a whole-slide image (bag) may contain thousands of tissue patches (instances), yet only a sparse subset correlates with diagnostic labels such as tumor malignancy. MIL has become a cornerstone in medical imaging, especially for whole-slide image (WSI) analysis
[
1
,
2
,
3
,
4
]
.
Early MIL methods relied on geometric and statistical approaches. For instance, Maron and Lozano-Pérez (1998)
[
5
]
proposed Diverse Density, a probabilistic framework to identify regions in feature space with high positive instance density. Andrews et al. (2002) introduced mi-SVM and MI-SVM
[
6
]
, adapting support vector machines to MIL by treating instance labels as latent variables or optimizing bag-level margins, respectively.
Toward the decade’s end, neural networks began influencing MIL. Sun et al. (2016) explored convolutional neural networks for MIL in image classification, setting the stage for a deep MIL revolution
[
7
]
. The integration of deep learning transformed MIL, making it a cornerstone of modern weakly supervised learning. Ilse et al. (2018)
[
8
]
introduced Attention-based Multiple Instance Learning (ABMIL), a landmark work that used attention to weigh instance contributions, improving both performance and interpretability. This approach became a standard, with refinements like gated attention enhancing focus on critical instances. Shi et al
[
9
]
pointed out that the correlation between attention scores and bag label predictions in ABMIL is not strong. Consequently, they proposed to learn the attention scores based on label prediction loss.
While these attention-based MIL methods
[
8
,
9
,
10
]
have advanced the field by adaptively weighting instances, their limitations persist: Firstly, instance redundancy—noisy or irrelevant instances often dilute attention weights, hindering robust classification; (2) Global sparsity—soft attention mechanisms lack explicit mechanisms to discard entire cohorts of non-informative instances.
Compared to approaches utilizing soft weights, many studies prefer to select important instances
[
11
,
12
,
13
,
14
]
, thereby eliminating the influence of unimportant ones.
The earliest instance selection method is indeed MILES
[
11
]
. It use
ℓ
1
\ell_{1}
constraint to select instances with non-zero classification hyperplane parameters, which optimizes the objective function of SVM while considering the
ℓ
1
\ell_{1}
norm constraint, thus selecting instances that have a significant impact on the classification hyperplane. Similarly, Zhang et al.
[
14
]
proposed a sparse MIL to select import instances to detect elderly people falling.
However, these methods prefer to select instances within a bag one by one
[
11
,
14
]
, which is instance-level sparsity. For WSI, the number of instances in a bag is very large, the instance-level sparsity fails to consider the local clustering structure of instances. Therefore, it can be inefficient in such a high-dimensional situations.
Subsequently, Li et al.
[
13
]
perform instance selection via Gumbel softmax and then predict bag label by only use the selected high-scored instances. In their approach, the highest-scoring instances can directly determine the bag’s label. However, in many medical scenarios, this process is influenced by multiple instances of different types collectively determining the bag’s label. For instance, when distinguishing between metastatic and primary mucinous ovarian cancer, it is necessary to identify multiple distinct ROI features corresponding to each type before making a classification decision
[
15
,
16
]
. Moreover, in these existing instance selection frameworks, accurately obtaining the instance-level scores requires iterative computations, leading to relatively high computational costs.
Zhang et al.
[
17
]
propose another attempt for instance selection, wherein instances from a slide are randomly partitioned to form a subset. These subsets are treated as pseudo-bags, which automatically inherit the labels of their parent bags. Subsequently, traditional ABMIL is applied to distill these augmented pseudo-bags, yielding more deterministic pseudo-bag features. These features then proceed to the second stage of ABMIL to obtain improved representations of negative bags. However, directly assigning the parent bag’s label to the pseudo-bags in this process introduces additional noise, which can negatively impact the distillation process.
In this work, we introduce a surprisingly simple yet effective method, Cluster-level Sparse MIL (csMIL), a novel framework that hierarchically integrates global-local instance clustering, within-cluster attention, and cluster-level sparsity induction. Specifically, our approach involves first conducting global clustering on the instances within all the bags to obtain
K
K
global cluster centers. Note that the
K
K
centers are applicable to all bags. That is why we call them “global centers”. The number of clusters,
K
K
, is a hyperparameter that will be selected based on the final classification performance of the bags. Subsequently, using these
K
K
global centers as anchors, we perform local clustering within each bag, assigning global
K
K
-cluster labels to the instances within the bag; this process is referred to as global-local clustering. In the second step, attention scores are calculated for all instances within each cluster in a bag, thereby implementing cluster-level ABMIL. Finally, we assign a corresponding
K
K
-dimensional cluster weight to each of the
K
K
clusters and apply sparse regularization to the cluster weights within the classification loss, which is known as cluster-level sparsification. This cluster sparsification indicates the intention to discard all instances in the bag whose cluster weights are zero, while retaining instances with non-zero weights, thus achieving instance selection at the cluster level.
Our proposed approach offers a systematic framework for cluster-level instance selection without relying on label supervision, which is particularly valuable in computational pathology, where the costs of annotation can be prohibitively high.
It rests on two pillars:
1) Cluster-Attentive Embedding: For each bag, instances are partitioned into
K
K
clusters via geometric or semantic similarity. Within each cluster, a local attention mechanism aggregates instances into cluster-specific prototypes, decoupling intra-cluster relevance from inter-cluster importance.
2) Sparse Cluster Selection: A learnable sparse weight vector, regularized by
ℓ
1
\ell_{1}
-norm, selectively emphasizes or discards entire clusters during bag-level aggregation. This induces global sparsity over clusters rather than instances, enhancing robustness to noisy subgroups.
Our contributions are as following:
•
Methodological: A unified clustering-attention-sparsity framework that extends classical MIL pooling operators (e.g., max/mean) and attention-based MIL
[
8
]
.
•
Clinical Utility: Cluster-level sparsity maps pinpoint diagnostically critical regions (validated by pathologists), bridging MIL and interpretable biomarker discovery.
•
Theoretical: Recovery bounds showing that
O
⁡
(
s
​
log
⁡
K
)
O(s\log K)
bags suffice to identify
s
s
relevant clusters, aligning MIL with compressed sensing principles.
•
Empirical: State-of-the-art performance on two histopathology benchmarks CAMELYON16 and TCGA-NSCLC.
By unifying sparse learning and structured attention, csMIL advances MIL beyond instance-level heuristics, offering a rigorous, scalable, and interpretable solution for high-stakes applications in computational pathology and beyond.

## Method

III-A
Attention-based Multiple Instance Learning
Suppose that we have a whole-slide image dataset
{
(
X
i
,
y
i
)
}
i
=
1
M
\left\{\left(X_{i},y_{i}\right)\right\}_{i=1}^{M}
, for each slide
X
i
=
{
𝐱
i
}
i
=
1
N
i
X_{i}=\{\mathbf{x}_{i}\}_{i=1}^{N_{i}}
contains
N
i
N_{i}
patches (or instances). we consider neural networks
g
θ
​
(
⋅
)
g_{\theta}(\cdot)
with parameters
θ
\theta
that extracts the
j
j
-th instance’s feature as a low-dimensional embedding
𝐡
j
\mathbf{h}_{j}
. Then we get the low-dimensional representation
H
i
=
{
𝐡
i
}
i
=
1
N
i
H_{i}=\{\mathbf{h}_{i}\}_{i=1}^{N_{i}}
for slide
X
i
X_{i}
. Traditional MIL works as follows,
𝐳
=
∑
n
=
1
N
i
α
n
​
𝐡
n
\mathbf{z}=\sum_{n=1}^{N_{i}}\alpha_{n}\mathbf{h}_{n}
(1)
that is, we aggregate all instances in bag
X
i
X_{i}
with a weight of
α
n
\alpha_{n}
to obtain a bag representation
𝐳
\mathbf{z}
. The weight
α
n
\alpha_{n}
could be a function of
H
i
H_{i}
,
α
n
=
f
⁡
(
H
i
)
.
\alpha_{n}=f(H_{i}).
(2)
There are numerous choices for the function
f
f
. It could be a constant, such as
f
=
1
N
f=\frac{1}{N}
, or it might take the form of
f
=
max
⁡
(
⋅
)
f=\max(\cdot)
. Additionally,
f
f
can be learned using methods like
L
1
L_{1}
graph
[
49
]
,
ϵ
\epsilon
-graph
[
50
]
, and attention mechanisms
[
8
]
.
Among these, the attention-based multiple-instance learning (MIL) method
[
8
]
is particularly popular. In this approach,
f
f
is defined as follows:
α
n
=
exp
⁡
(
𝐰
⊤
​
tanh
​
(
𝐕𝐡
n
⊤
)
)
∑
j
exp
⁡
(
𝐰
⊤
​
tanh
​
(
𝐕𝐡
j
⊤
)
)
.
\alpha_{n}=\frac{\exp(\mathbf{w}^{\top}\text{tanh}({\mathbf{V}\mathbf{h}_{n}}^{\top}))}{\sum_{j}\exp(\mathbf{w}^{\top}\text{tanh}({\mathbf{V}\mathbf{h}_{j}}^{\top}))}.
(3)
III-B
Kick negative instances out
Fig. 1:
Under the framework of ABMIL, all samples are sliced to obtain instances, and these instances are clustered into five groups. Finally, a performance comparison is conducted by attempting to remove the instances of one cluster at a time from the five clusters.
As discussed previously, early studies in instance learning tend to construct bag representations by averaging all instances. However, in multi-instance learning scenarios, not all instances contribute positively to the performance of bag classification, making simple average pooling suboptimal. We define instances that positively influence bag classification as positive instances, while others are considered negative instances. Existing research has primarily focused on attention-based mechanisms designed to suppress negative instances while enhancing the significance of critical positive ones. This leads us to our hypothesis:
Could the complete elimination of negative instances from the pooling process fundamentally mitigate their adverse effects?
Unfortunately, the core challenge lies in the lack of prior knowledge regarding instance labels.
We propose a clustering-driven solution based on the assumption that positive and negative instances reside in distinct clusters. Our approach involves systematically evaluating classification performance following the exclusion of each cluster. For instance, given
K
K
clusters of instances, we iteratively remove one cluster at a time and monitor changes in classification performance. For example, if the exclusion of cluster
c
i
c_{i}
results in a performance drop, it is likely that to claim that
c
i
c_{i}
is a positive cluster. Conversely, an improvement in performance suggests that
c
i
c_{i}
predominantly consists of negative instances.
In fact, the above conjecture can be easily verified. Figure
1
illustrates this workflow and provides experimental validation on a whole-slide image dataset. We first clustered all instances into 5 clusters. Then, we selected ABMIL
[
8
]
as the baseline model for multiple experiments. We removed one of the 5 clusters at a time, measured the performance of the slide classification, and ensured that all other settings remained identical across the experiments. The final results are presented in the bar plot in Figure
1
. The black bar represents the classification accuracy of ABMIL when no instances are discarded, while the subsequent five bars represent the classification accuracy of the ABMIL model after removing clusters 1 through 5, respectively. We observed that removing cluster 4 led to a significant decline in classification performance, whereas removing clusters 1, 2, and 5 actually improved the performance.
It is noteworthy that while we categorize all instances into positive and negative instances, the number of clusters
K
K
in clustering does not necessarily have to equal 2; in many scenarios, it is necessary to set
K
>
2
K>2
. For instance, when diagnosing mucinous ovarian cancer using whole slide imaging (WSI) data, although the aim is to classify metastatic ovarian cancer and primary ovarian cancer, the features supporting these classifications are diverse. For example, features indicative of primary ovarian cancer may include smooth capsule, evenly distributed cystic and solid areas, and areas of mucinous cystadenoma, among others. In contrast, features supporting metastatic ovarian cancer may consist of signet ring cells, involvement of surface and superficial cortex, and infiltrative (destructive) invasion
[
16
]
. Thus, each category is determined by a variety of slide features rather than solely by clustering characteristics, suggesting that
K
K
should be set to a value related to the total number of slide features.
The results in Figure
1
indicate that the classification outcomes either improve or decline when one of the five clusters is removed, thereby validating our hypothesis. Furthermore, if two clusters are eliminated from the five, what impact would this have on the classification results? In this scenario, we would need to conduct
(
5
2
)
=
10
\tbinom{5}{2}=10
experiments to ascertain the outcome. Similarly, to verify the removal of three clusters,
(
5
3
)
=
10
\tbinom{5}{3}=10
experiments would be necessary. If the number of clusters is set larger, identifying the corresponding clusters for positive and negative instances would require even more experiments. Is there a more efficient method that could allow us to determine all results in a single attempt? This is precisely what we will introduce in the next section.
III-C
The proposed method:Cluster-level sparse multi-instance learning
As previously discussed, we have
M
M
slides (bags), with each slide containing
N
i
N_{i}
patches (instances). Consequently, the total number of instances is given by
∑
i
=
1
M
N
i
=
N
\sum_{i=1}^{M}N_{i}=N
.
The proposed cluster-level sparse multi-instance learning method operates as follows.
First, we group all the
N
N
training patches into
K
K
clusters using
K
K
-means,
{
𝐡
i
}
i
=
1
C
1
\left\{\mathbf{h}_{i}\right\}_{i=1}^{C_{1}}
, …,
{
𝐡
i
}
i
=
1
C
k
\left\{\mathbf{h}_{i}\right\}_{i=1}^{C_{k}}
, …,
{
𝐡
i
}
i
=
1
C
K
\left\{\mathbf{h}_{i}\right\}_{i=1}^{C_{K}}
, that is
C
1
+
⋯
+
C
K
=
N
C_{1}+\cdots+C_{K}=N
, then we can obtain
K
K
global cluster centers
{
𝐡
¯
1
,
…
,
𝐡
¯
K
}
\{\bar{\mathbf{h}}_{1},\ldots,\bar{\mathbf{h}}_{K}\}
and a low-dimensional representation
H
i
=
{
𝐡
1
,
…
,
𝐡
N
i
}
H_{i}=\{\mathbf{h}_{1},\ldots,\mathbf{h}_{N_{i}}\}
for slide
X
i
X_{i}
. We call this process global clustering.
Due to the variations between bags, inconsistencies may arise in the global clustering results on individual bags. Directly clustering each slide separately, even with the same number of clusters, can lead to misalignment of the cluster centers across different slides.
Therefore, we employ the aforementioned global-local combined clustering approach for data preprocessing.
That is, we perform local clustering within each slide
H
i
=
{
𝐡
j
}
j
=
1
N
i
H_{i}=\{\mathbf{h}_{j}\}_{j=1}^{N_{i}}
by assigning
K
K
fixed centers
{
𝐡
¯
1
,
…
,
𝐡
¯
K
}
\{\bar{\mathbf{h}}_{1},\ldots,\bar{\mathbf{h}}_{K}\}
, and obtain at most
K
K
clusters
{
𝐡
j
}
j
=
1
C
1
i
\left\{\mathbf{h}_{j}\right\}_{j=1}^{C^{i}_{1}}
, …,
{
𝐡
j
}
j
=
1
C
k
i
\left\{\mathbf{h}_{j}\right\}_{j=1}^{C^{i}_{k}}
, …,
{
𝐡
j
}
j
=
1
C
K
i
\left\{\mathbf{h}_{j}\right\}_{j=1}^{C^{i}_{K}}
in slide
X
i
X_{i}
, where
C
k
i
C^{i}_{k}
is the number of instances belonging to cluster
k
k
in bag
i
i
; that is
C
1
i
+
⋯
+
C
K
i
=
N
i
C^{i}_{1}+\cdots+C^{i}_{K}=N_{i}
.
Following these two rounds of global-local clustering, all instances within each slide (bag) can be assigned to
K
K
cluster labels based on
K
K
specified global-shared cluster centers. It is important to note that the final number of clusters obtained may be less than
K
K
, as some slides may not contain instances that exist globally. For example, during global clustering, a certain cluster may represent blood vessels, but other slides may not necessarily contain any blood vessels.
With the global cluster labels for all the instances, we propose to run a traditional attention-based MIL on each cluster
{
𝐡
j
}
j
=
1
C
k
i
\left\{\mathbf{h}_{j}\right\}_{j=1}^{C^{i}_{k}}
,
𝐳
k
i
=
∑
i
=
1
C
k
i
α
i
k
​
𝐡
i
.
\mathbf{z}_{k}^{i}=\sum_{i=1}^{C^{i}_{k}}\alpha_{i}^{k}\mathbf{h}_{i}.
For the
i
i
-th bag, we obtain representations
Z
i
:=
{
𝐳
1
i
,
…
,
𝐳
k
i
,
…
,
𝐳
K
i
}
Z_{i}:=\{\mathbf{z}_{1}^{i},\ldots,\mathbf{z}_{k}^{i},\ldots,\mathbf{z}_{K}^{i}\}
,
i
=
1
,
…
,
M
i=1,\ldots,M
. For each of its clusters, we aggregate bag representation
𝐳
i
\mathbf{z}^{i}
for slide
X
i
X_{i}
as
𝐳
i
=
∑
k
=
1
K
β
k
​
𝐳
k
i
,
\mathbf{z}^{i}=\sum_{k=1}^{K}\beta_{k}\mathbf{z}_{k}^{i},
where
β
k
\beta_{k}
represents the corresponding weight of cluster
k
k
in slide
i
i
.
It is important to note that
𝜷
=
(
β
1
,
⋯
,
β
K
)
\bm{\beta}=(\beta_{1},\cdots,\beta_{K})
is learnable parameters, and its significance differs from that of the previously mentioned
𝜶
=
(
α
1
,
…
,
α
C
k
i
)
\bm{\alpha}=(\alpha^{1},\ldots,\alpha^{C_{k}^{i}})
.
With the bag’s representation
𝐳
i
\mathbf{z}^{i}
, we can calculate the classification loss over all the bags as
L
​
o
​
s
​
s
=
∑
i
=
1
M
C
​
E
​
(
g
⁡
(
𝐳
i
)
,
Y
i
)
+
γ
​
‖
𝜷
‖
1
Loss=\sum_{i=1}^{M}CE(g(\mathbf{z}^{i}),Y^{i})+\gamma\|\bm{\beta}\|_{1}
(4)
where
M
M
is the number of bags,
g
⁡
(
⋅
)
g(\cdot)
is a linear function that link
𝐳
i
\mathbf{z}^{i}
to a probability simplex, and
C
​
E
CE
represents the prediction cross-entropy loss for the slide. The second term in the loss function imposes a
ℓ
1
\ell_{1}
norm constraint on the parameter
𝜷
\bm{\beta}
, requiring a sparse structure. Therefore, if the
k
k
-th component of the estimated
𝜷
\bm{\beta}
vector is close to 0 or equal to 0, this indicates that the
k
k
-th cluster has zero importance in the aggregation process illustrated in Equation (
4
),
implying that our model discards cluster
k
k
. Similarly, if multiple components of
𝜷
\bm{\beta}
are equal to 0, it indicates that there are multiple clusters corresponding to instances that should also be discarded, as they contribute nothing to the final classification task.
