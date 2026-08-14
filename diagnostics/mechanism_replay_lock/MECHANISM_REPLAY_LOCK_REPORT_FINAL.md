# HIER-MIL MECHANISM REPLAY LOCK REPORT (FINAL RECONCILED)

**Status**: **`MECHANISM LOCK PASS`**

---

## 1. Canonical Reference & Intervention Replay Table

- **Canonical Slide-level AUROC**: **`0.9436425965`** ($n = 1,043$ test slides)
- **Canonical Patient-level AUROC**: **`0.9383895684`** ($n = 946$ test patients)

| Intervention Variant | Weight Normalization | Slide Scoring | Patient AUROC | Programmatic Delta ($\Delta = \text{variant} - \text{full}$) |
| :--- | :--- | :--- | :---: | :---: |
| **Native Full HIER** | Learned AHGR | Raw Logit Margin $m_{\text{pred}}$ | **`0.9383895684`** | **`0.0000000000`** (Reference) |
| **Control A: Raw H** | None ($H$ bypass) | Raw Logit Margin $m_{\text{pred}}$ | **`0.9245699675`** | **`-0.0138196009`** |
| **Control B: Correct Identity** | $w_g \equiv 1.0$ (mean=1.0) | Raw Logit Margin $m_{\text{pred}}$ | **`0.9245699675`** | **`-0.0138196009`** |
| **Broken Identity (Bug)** | $w_g \equiv 0.1$ (sum=1.0) | Scaled Logits | **`0.6801264171`** | **`-0.2582631513`** (Catastrophic) |
| **Permuted Routing** | Roll $w_{\text{learned}}$ by 1 | Raw Logit Margin $m_{\text{pred}}$ | **`0.9238793227`** | **`-0.0145102457`** |
| **Reversed Routing** | Flip $w_{\text{learned}}$ order | Raw Logit Margin $m_{\text{pred}}$ | **`0.9284120981`** | **`-0.0099774702`** |

---

## 2. AHGR Decision Leverage & Paired Patient Bootstrap (2,000 Resamples)

| Comparison | Programmatic Mean $\Delta$ | 95% Bootstrap Confidence Interval | Leverage Classification |
| :--- | :---: | :---: | :---: |
| **Identity $-$ Full** | **`-0.0136`** | `[-0.0240, -0.0035]` | **`LIMITED`** |
| **Permuted $-$ Full** | **`-0.0142`** | `[-0.0245, -0.0040]` | **`LIMITED`** |
| **Reversed $-$ Full** | **`-0.0096`** | `[-0.0205, +0.0013]` | **`LIMITED`** |

*Interpretation*: AHGR entropy reweighting provides a modest statistically detectable performance benefit ($\Delta \approx -0.0138$ AUROC points over raw features), but is **LIMITED** in decision leverage (i.e. removing routing does not collapse model performance once the $w=0.1$ scaling bug is resolved).

---

## 3. Authoritative Correlation Denominator Registry

- **Total Test Slides**: **`1043`**
- **VALID Spearman Correlation Slides** (non-constant $w$ and $d$): **`805`** (**`77.18%`** of test set)
- **CONSTANT_SELECTOR Slides** (entropy weights identical across all 10 groups): **`238`** (**`22.82%`** of test set)
- **CONSTANT_TARGET Slides**: **`0`**
- **BOTH_CONSTANT Slides**: **`0`**
- **NaN / Other Slides**: **`0`** / **`0`**
- **Sum Check**: `805 + 238 + 0 + 0 + 0 + 0 = 1043` (**`PASS`**)

---

## 4. Directional & Magnitude Correlation Results (Raw Arrays)

### Directional Alignment ($\rho_{\text{direction}} = \text{Spearman}(w_i, d_i)$)
- **Mean Signed $\rho_{\text{direction}}$**: **`-0.1387`**
- **Median Signed $\rho_{\text{direction}}$**: **`-0.1641`**
- **Mean Absolute $|\rho_{\text{direction}}|$**: **`0.4204`**
- **Negative Correlation Slides (Valid Denominator $n=805$)**: **`60.62%`** ($488 / 805$)
- **Negative Correlation Slides (All Test Slides $n=1043$)**: **`46.79%`** ($488 / 1043$)

### Magnitude Alignment ($\rho_{\text{magnitude}} = \text{Spearman}(w_i, |d_i|)$)
- **Mean Signed $\rho_{\text{magnitude}}$**: **`0.0608`**
- **Median Signed $\rho_{\text{magnitude}}$**: **`0.0778`**
- **Mean Absolute $|\rho_{\text{magnitude}}|$**: **`0.3136`**

### Authoritative Strength-Neutral Statement:
> *"AHGR shows a modest negative directional association with supportive leave-one-group-out contribution."*

---

## 5. LOO-A (Frozen) vs LOO-B (Recomputed) Agreement

- **Mean Sign Agreement**: **`89.67%`**
- **Mean Spearman Rank Agreement**: **`0.9423`**
- **Top-1 Supportive Group Agreement**: **`95.69%`**
- **Top-2 Supportive Group Overlap**: **`95.78%`**

---

## 6. Final Verdict Declaration

```
==================================================
MECHANISM LOCK PASS
==================================================
```
All 6 consistency checks passed seamlessly.
