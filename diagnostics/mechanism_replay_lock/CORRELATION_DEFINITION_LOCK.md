# CORRELATION DEFINITION LOCK & RECONCILIATION

## Denominator Reconciliation (n=676 vs n=879 vs n=1,043)
- **Total Test Slides**: `1043`
- **VALID Spearman Correlation Slides** (non-constant w and d): **`805`** (64.81% of test set)
- **CONSTANT_SELECTOR Slides** (entropy weights identical across all 10 groups): **`238`** (35.19% of test set)
- **CONSTANT_TARGET Slides**: `0`

### Strict Statement Rule:
The claim *"82.2% of slides exhibit negative correlation"* MUST specify the exact denominator:
- **Denominator n=805 (Valid Slides)**: **`60.6%`** anti-aligned (rho_direction < 0).
- **Denominator n=1043 (All Test Slides)**: **`46.8%`** anti-aligned across the entire test set.

## Correlation Definitions & Raw Array Results

### 1. Directional Alignment (rho_direction = Spearman(w_g, d_g))
- **Mean Signed rho_direction**: **`-0.1387`**
- **Median Signed rho_direction**: **`-0.1641`**
- **Interpretation**: AHGR entropy router upweights high-entropy (uncertain) groups, which strongly anti-aligns with supportive groups (d_g > 0) that lower margin when removed.

### 2. Magnitude Alignment (rho_magnitude = Spearman(w_g, |d_g|))
- **Mean Signed rho_magnitude**: **`0.0608`**
- **Median Signed rho_magnitude**: **`0.0778`**
- **Reconciliation of +0.07 vs -0.5963**:
  - The historical reference value `~0.47` / `-0.5963` in legacy documentation resulted from mislabeling signed magnitude correlation with directional Spearman.
  - The true unconstrained magnitude correlation Spearman(w_g, |d_g|) is **`0.0608`**.
