# AHGR Forward Semantics & Mathematics Specification

## Module Rationale & Parameters
`AHGRModule` (`Meta_Ours/models/AHGR_module.py`) performs Adaptive Hard Group Reweighting.

### Parameters:
- $\alpha = 0.5$ (hard-group upweight parameter)
- $\beta = 0.3$ (easy-group downweight parameter)
- $w_{\min} = 0.5, \quad w_{\max} = 2.0$ (clamping bounds)
- $\tau = 1.0$ (entropy head temperature)

## Mathematical Pipeline
Given input group tensor $H \in \mathbb{R}^{1 \times G \times 512}$ (where $G=10$):

1. **Class Logits & Probabilities**:
   $$z_g = \text{Linear}(h_g) \in \mathbb{R}^2, \quad p_g = \text{softmax}(z_g / \tau)$$
2. **Normalized Shannon Entropy**:
   $$H_{\text{norm}, g} = - \frac{\sum_{c=1}^C p_{g,c} \ln(p_{g,c} + \epsilon)}{\ln C} \in [0, 1]$$
3. **Linear Ramp Weight Mapping**:
   $$w_{\text{raw}, g} = \text{clamp}\left(1 + (\alpha + \beta) H_{\text{norm}, g} - \beta, \, w_{\min}, \, w_{\max}\right)$$
4. **Mean Weight Normalization (CRITICAL CRITERION)**:
   $$w_{\text{norm}, g} = \frac{w_{\text{raw}, g}}{\frac{1}{G} \sum_{i=1}^G w_{\text{raw}, i}}$$
   *Note: Mean normalization guarantees $\mathbb{E}[w_{\text{norm}}] = 1.0$. True identity corresponds to $w_g \equiv 1.0$.*
5. **Output Group Feature Representation**:
   $$h'_g = w_{\text{eff}, g} \cdot h_g$$
   where $w_{\text{eff}, g} = 1.0$ if `identity_mode=True`, else $w_{\text{norm}, g}$.

## Source Line Registry
- `AHGRModule.__init__`: [AHGR_module.py:52-80](file:///home/minhtt/Gmmamba_ours/Meta_Ours/models/AHGR_module.py#L52-L80)
- `MultiClassEntropyHead.forward`: [entropy_routing.py:59-74](file:///home/minhtt/Gmmamba_ours/Meta_Ours/models/entropy_routing.py#L59-L74)
- Mean normalization: [AHGR_module.py:141-142](file:///home/minhtt/Gmmamba_ours/Meta_Ours/models/AHGR_module.py#L141-L142)
- Identity mode override: [AHGR_module.py:147-150](file:///home/minhtt/Gmmamba_ours/Meta_Ours/models/AHGR_module.py#L147-L150)
