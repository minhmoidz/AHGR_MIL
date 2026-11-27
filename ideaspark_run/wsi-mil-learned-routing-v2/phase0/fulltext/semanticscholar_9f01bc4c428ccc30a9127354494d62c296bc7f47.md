# Differentiable Fast Top-K Selection for Large-Scale Recommendation

paper_id: semanticscholar:9f01bc4c428ccc30a9127354494d62c296bc7f47
tier: T2
source_used: html_arxiv
warning: none

## Intro

Cascade ranking
[
8
;
18
;
22
;
31
;
15
;
25
]
is the standard architecture in large-scale recommendation and advertising, supporting the core operations of major industrial platforms. This multistage funnel skillfully balances computational cost with the quality of personalized selections. It works by progressively filtering billions of items through stages like Matching, Pre-ranking, and Ranking to yield a small set of optimal results.
As illustrated in Figure
1
, the objective is to select ground truth items (referred to as the red points in Figure
1
) as the final outputs.
Central to each stage is the recurring task of Top-K selection. This operation is fundamental to the entire workflow, from retrieving the initial Top-K candidates to presenting the final user-facing recommendations. Although Top
-
K selection is widely used, it is inherently non
-
differentiable due to its discrete and piecewise
-
constant nature, making direct end
-
to
-
end optimization in deep learning challenging.
To bridge the gap left by non-differentiable operators, traditional Learning-to-Rank (LTR) methods
[
4
;
6
;
11
;
13
;
21
;
23
;
27
;
30
;
32
]
employ pairwise and listwise losses for indirect optimization. For example, RankNet
[
5
]
focuses on the relative ordering of item pairs, while listwise approaches such as LambdaLoss
[
23
]
are designed to optimize full-list ranking metrics like NDCG. However, these methods suffer from objective misalignment with the Top-K problem, as their primary goal is to learn the relative order of items, whereas the core requirement of Top-K selection is simply to identify the correct set of top items.
To address this, methods based on differentiable permutation matrices
[
10
;
17
;
16
]
have emerged, such as ARF
[
24
]
and LCRON
[
26
]
, which model the probability of the top-
k
k
set via soft permutation matrices.
This enables the direct E2E optimization of metrics like Set Recall, offering a tighter alignment with the Top-K objective than traditional LTR methods.
However, using differentiable permutation matrices for Top-K modeling, which involves aggregating the Top-K rows, presents two critical issues: 1) The sum-to-one constraint on each rank’s probability distribution inevitably causes gradient conflicts among ground-truth items, as illustrated in Figure
2
. In other words, these methods would like the probability of ground-truth items being ranked in the top-k to increase simultaneously, but clearly, a single item cannot be ranked both at position
k
k
,
k
−
1
k-1
,
k
−
2
k-2
,
...
, and
1
1
at the same time. 2) The method’s
O
⁡
(
n
2
)
O(n^{2})
time complexity is a major practical bottleneck, as it often necessitates reducing the training sample size, thereby limiting model performance.
Figure 2.
Gradient conflict in soft permutation matrix. In NeuralSort, the sum-to-one constraint in each row inevitably induces zero-sum competition among ground-truth items, causing gradient conflict in every row.
To address these issues, a more intuitive approach is to directly model the Top-K selection process itself. Recently, LapSum
[
20
]
implements soft top-k selection through threshold comparison, while Sparse Top-K
[
19
]
combines polytope sorting with isotonic optimization to maintain sparsity and differentiability.
By bypassing the use of differentiable permutation matrices, these methods inherently avoid the gradient conflicts caused by the sum-to-one constraints at each rank position.
Although these operators effectively reduce gradient conflicts and improve training efficiency, their computational complexity remains a bottleneck for large-scale tasks. Their reliance on sorting or iterative solvers limits their best-case time complexity to
O
⁡
(
n
​
log
⁡
n
)
O(n\log n)
, which is algorithmically suboptimal.
Moreover, as discussed in LapSum
[
20
]
, there also exist some other strategies for modeling Top-K selection, such as smooth approximations
[
2
;
9
]
and optimization-based approaches
[
29
]
. However, these methods suffer from either introducing large approximation errors or incurring high computational costs.
To sum up, no existing method adequately addresses all of the aforementioned challenges, highlighting the need for a more efficient and comprehensive Top-K operator for recommendation systems.
To address these challenges, we introduce DFTopK, a novel operator that reformulates the Top-K selection problem. The core innovation of our approach lies in relaxing the strict normalization constraints typically imposed by strict Top-K methods. By formulating a controllable approximation to the sum-to-K probability distribution for each item, DFTopK weakens the coupling among items in the optimization process.
This reformulation not only reduces the computational complexity of the operator to linear
O
⁡
(
n
)
O(n)
but also substantially mitigates the gradient conflicts that arise from the competitive nature of full ranking.
Additionally, a systematic theoretical analysis of the DFTopK operator, supported by a rigorous derivation of its gradient formulation, validates its inherent advantages.
To validate the effectiveness of our proposed method, we conduct comprehensive experiments on the RecFlow
[
14
]
benchmark under the LCRON training framework
[
26
]
. Within this benchmark, we replace the original NeuralSort
[
10
]
operator in LCRON with our proposed DFTopK operator, alongside several baselines based on permutation matrices and other Top-K operators. Experimental results under a streaming evaluation protocol simulating continuous online learning demonstrate that our method achieves highly competitive performance. We further compare the per-step forward and backward computation time on both GPU and CPU, where our method consistently achieves optimal efficiency. This demonstrates its effectiveness and efficiency.
Furthermore, we perform an online A/B test in a real-world advertising system. DFTopK, under the same training sample conditions, achieves a 0.57% increase in advertising revenue and a 0.9% improvement in advertising conversions compared to the baseline, while reducing the average rungraph time per impression by 15.3%. When the training data scale is increased, the advantages of DFTopK become even more pronounced, with a 1.77% increase in advertising revenue and a 1.5% improvement in advertising conversions, demonstrating significant practical value.
To the best of our knowledge, our main contributions are threefold: 1) We make the first attempt to introduce a differentiable Top-K operator into industrial recommendation systems, validating the feasibility and potential of this technical direction. 2) We propose the first closed-form differentiable Top-K operator with linear complexity, which replaces sorting operations through a controlled approximation. This approach not only improves computational efficiency but also effectively mitigates the inherent gradient conflicts in differentiable sorting methods, thereby ensuring training stability and enhancing model performance. 3) We have demonstrated the superior effectiveness and efficiency of DFTopK through extensive offline experiments. Furthermore, the method has been deployed in a real-world advertising system to investigate its practical impact in real-world applications.

## Method

We begin by formulating the Top-K set selection problem, which is central to our work.
The core objective in many recommendation and ranking scenarios can be formalized as a Top-K set selection problem. Let
ℐ
=
{
i
1
,
i
2
,
⋯
,
i
N
}
\mathcal{I}=\{i_{1},i_{2},\cdots,i_{N}\}
be the set of all candidate items. Given an input context (e.g., a user profile), a model produces a score vector
x
∈
ℝ
N
x\in\mathbb{R}^{N}
, where
x
i
x_{i}
is the predicted score for item
i
i
. Let
𝔾
⊂
𝕀
\mathbb{G}\subset\mathbb{I}
be the set of ground truth items, with a cardinality of
|
𝔾
|
=
K
|\mathbb{G}|=K
, where
K
⩾
1
K\geqslant 1
.
The model’s task is to generate a ranked list of items. We denote the set of indices of the
T
​
o
​
p
−
M
Top-M
items predicted by the model as
X
M
​
(
x
)
X_{M}(x)
, where
M
⩾
K
M\geqslant K
. The ideal outcome is to have all ground truth items appear in this predicted
T
​
o
​
p
−
M
Top-M
. Formally, the optimization goal is to maximize the overlap between the ground truth set and the predicted set:
m
​
a
​
x
​
i
​
m
​
i
​
z
​
e
|
𝔾
∩
X
M
​
(
x
)
|
maximize\quad|\mathbb{G}\cap X_{M}(x)|
This objective is equivalent to maximizing the
R
​
e
​
c
​
a
​
l
​
l
​
@
​
K
​
@
​
M
Recall@K@M
for the
K
K
ground truth items. In the subsequent sections, we will discuss how to construct a differentiable surrogate for this discrete, set-based objective.
