# GRACE-MIL Research Direction v1.0

Date: 2026-07-08
Status: Direction locked for next experimental sprint

---

## 1. Decision

We will not continue the paper as a simple claim that HIER-MIL improves GMMamba across WSI classification tasks. The current evidence is mixed: HIER-MIL improves TCGA-RCC and TCGA-ESCA, but degrades TCGA-Lung. This contradicts a broad performance-improvement claim.

The new direction is:

> **GRACE-MIL: Group Reliability-Aware Calibration and Evidence Learning for Weakly Supervised Computational Pathology.**

Core thesis:

> In WSI MIL, slide labels are too coarse and patch-level pseudo-labels are noisy. Morphology groups provide a safer intermediate unit for learning reliability, uncertainty, calibration, and auditable evidence under weak slide supervision.

---

## 2. Central scientific hypothesis

### H1 — Supervised-entropy double bind

Patch-level auxiliary CE using slide labels makes entropy/reweighting heads learnable, but it injects instance-label noise because many patches in a labeled slide are benign, stromal, necrotic, artifact, or otherwise non-diagnostic.

Removing auxiliary CE avoids direct noisy patch supervision, but the entropy/reweighting head can become undertrained or uninformative.

### H2 — Group-level reliability is safer

Group-level reliability learning after grouping/CSS is a safer intermediate supervision mechanism than hard patch-level CE, because groups aggregate local morphology and can be trained using bag-consistent objectives such as disagreement, influence, and consistency.

### H3 — Top-tier paper thesis

A MedIA/TMI-level story should emphasize calibration, stability, reliability, and failure-mode analysis, not only raw AUC/accuracy.

---

## 3. Working model: GRACE-MIL

### Inputs

- Frozen UNI-style WSI patch features, currently 1536-dimensional.
- Patch coordinates where available.
- Slide-level labels only.

### Model units

1. Patch features are grouped into morphology/CSS groups.
2. Each group predicts class evidence.
3. Each group receives a learned reliability/uncertainty score.
4. Slide prediction is a reliability-weighted aggregation of group evidence.

### Initial objective to implement

Let each slide contain group embeddings `G_k`.

```python
group_logits = group_head(group_emb)        # [K, C]
group_probs  = softmax(group_logits)

group_unc = unc_head(group_emb)             # [K]
alpha = softmax(-group_unc / tau)

slide_logits = sum(alpha_k * group_logits_k)
slide_probs  = softmax(slide_logits)

loss_slide = CE(slide_logits, y_slide)
```

Group-disagreement target:

```python
with torch.no_grad():
    disagreement_k = KL(group_probs_k || slide_probs)

loss_unc = MSE(group_unc, disagreement_k.detach())
loss = loss_slide + lambda_unc * loss_unc
```

Optional v2:

```python
loss = loss_slide + lambda_unc * loss_unc + lambda_cons * group_consistency_loss
```

---

## 4. Claims allowed and forbidden

### Allowed after evidence

- Patch-level auxiliary CE from slide labels can amplify instance-level noise in WSI MIL.
- Removing auxiliary CE can leave entropy heads undertrained.
- Group-level reliability learning is a safer intermediate supervision mechanism.
- GRACE-MIL improves calibration/stability while maintaining non-inferior discrimination, if confirmed.
- Reliability/entropy signals can identify audit-worthy slides/regions, if validated.

### Forbidden unless later proven

- HIER-MIL/GRACE-MIL is state-of-the-art.
- Entropy-guided MIL universally improves WSI classification.
- Patch-level label noise is a completely novel discovery.
- Entropy directly identifies diagnostic patches.
- The model localizes tumor without annotation or audit.
- The model is clinically deployable.
- The method is robust across cancer types before Lung is rescued.
- This is the first hierarchical or entropy-guided MIL method.

---

## 5. Minimum experiment matrix

### Core datasets

1. TCGA-RCC — multi-class, current positive setting.
2. TCGA-ESCA — small binary, current positive setting.
3. TCGA-Lung — binary large/stress-test setting, current negative setting.
4. Camelyon16 — optional only if UNI features and clean splits are ready.

### Core baselines/backbones

Minimum:

1. GMMamba or current Mamba backbone.
2. MambaMIL or TransMIL.
3. ABMIL or DSMIL/ACMIL.

### Required variants

| Variant | Purpose |
|---|---|
| Baseline GMMamba | Direct comparison |
| Old HIER-MIL | Current method snapshot |
| Patch CE | Failure-mode baseline |
| No CE | Entropy-head collapse baseline |
| AHGR-only | Group-level stability baseline |
| GRACE GroupDisagree | New primary candidate |
| GRACE GroupDisagree + Consistency | New stronger candidate |
| Random uncertainty control | Checks whether reliability head is meaningful |
| Reversed uncertainty control | Checks weighting direction |

### Metrics

Discrimination:

- AUROC
- AUPRC
- Accuracy
- Balanced accuracy
- Macro-F1

Calibration/reliability:

- ECE
- Brier score
- NLL if available
- Reliability diagrams
- Risk-coverage curves

Stability:

- Fold-wise mean and population std
- Worst-fold performance
- Cross-seed std for selected headline runs

Audit/diagnostics:

- Group entropy distribution
- Group weight concentration
- Entropy-error correlation
- High-confidence wrong cases
- Model-disagreement cases

---

## 6. Fourteen-day execution checklist

### Day 1 — Freeze current evidence

- [ ] Verify TCGA-RCC, TCGA-ESCA, and TCGA-Lung current results.
- [ ] Record per-fold results for GMMamba, current HIER-MIL, IER-only, AHGR-only, no-CE, and any current diagnostics.
- [ ] Confirm all methods use identical patient-level splits.
- [ ] Confirm feature paths and preprocessing are identical.
- [ ] Confirm all metrics are recomputed from `predictions.csv`, not copied from stdout.

### Day 2 — Export diagnostic signals

- [ ] Export group logits/probs/entropy/weights.
- [ ] Export patch logits/probs/entropy/weights for selected slides.
- [ ] Export group centroid coordinates and group sizes.
- [ ] Create per-slide audit tables for Lung failure cases.

### Day 3 — Reproduce the double bind

- [ ] Compare Patch CE vs No CE vs AHGR-only vs Old HIER.
- [ ] Plot entropy histograms.
- [ ] Plot group/patch weight distributions.
- [ ] Check whether No CE entropy head is flat/random.
- [ ] Check whether Patch CE hurts Lung consistently or only in specific folds.

### Day 4–5 — Implement GRACE v1

- [ ] Add group prediction head if needed.
- [ ] Add group disagreement target.
- [ ] Add uncertainty/reliability head loss.
- [ ] Add random/reversed uncertainty controls.
- [ ] Add config flags so old HIER remains reproducible.

### Day 6–7 — Proxy GRACE v1

Run proxy on:

- [ ] TCGA-Lung worst/diagnostic fold.
- [ ] TCGA-RCC fold 0.
- [ ] TCGA-ESCA fold 0.

Compare:

- [ ] Baseline GMMamba.
- [ ] Old HIER.
- [ ] No CE.
- [ ] GRACE v1.
- [ ] Random/reversed uncertainty controls.

Kill GRACE v1 if:

- [ ] Lung remains worse than baseline by >2 pp.
- [ ] ECE/Brier do not improve anywhere.
- [ ] Reliability weights are flat or random.
- [ ] Random uncertainty performs similarly to learned uncertainty.

### Day 8–9 — Add consistency or confidence gating

If GRACE v1 has signal:

- [ ] Add group consistency loss.
- [ ] Test feature dropout/group dropout views.

If GRACE v1 fails:

- [ ] Test confidence-gated group CE as fallback.
- [ ] Do not expand to full benchmark yet.

### Day 10 — Calibration and selective prediction

- [ ] Compute ECE/Brier/NLL.
- [ ] Generate reliability diagrams.
- [ ] Apply validation-only temperature scaling.
- [ ] Generate risk-coverage curves.
- [ ] Compare uncertainty scores: max probability, margin, slide entropy, group entropy, group disagreement.

### Day 11 — Full 5-fold winner

If proxy passes:

- [ ] Run full 5-fold for GMMamba.
- [ ] Run full 5-fold for old HIER.
- [ ] Run full 5-fold for GRACE winner.
- [ ] Run IER-only if unresolved.

### Day 12 — Backbone transfer proxy

- [ ] Port GRACE objective to MambaMIL, TransMIL, or ABMIL.
- [ ] Run Lung + RCC proxy.
- [ ] Confirm whether effect is not GMMamba-specific.

### Day 13 — Heatmaps and audit cases

- [ ] Select high-confidence wrong slides.
- [ ] Select low-confidence correct slides.
- [ ] Select old-HIER-wrong / GRACE-correct slides.
- [ ] Select random control regions.
- [ ] Generate group heatmaps and entropy maps.

### Day 14 — Decision gate

Choose one:

- [ ] **Go GRACE-MIL method paper** if Lung is rescued and calibration/stability improves.
- [ ] **Go failure-mode analysis paper** if double bind is strong but rescue is weak.
- [ ] **No-go Top 1%** if mechanism and method are both ambiguous.

---

## 7. Go / No-Go criteria

### Go for MedIA/TMI-style GRACE-MIL paper if

- [ ] Lung is non-inferior to GMMamba, ideally within -0.5 pp or positive.
- [ ] ECE or Brier improves on at least 2 of 3 core datasets.
- [ ] AUROC/AUPRC remains non-inferior on all 3 core datasets.
- [ ] Patch CE / No CE double bind is clearly demonstrated.
- [ ] GRACE beats random/reversed uncertainty controls.
- [ ] Effect transfers to at least one additional backbone.
- [ ] Failure/audit visualizations are coherent.

### Pivot to failure-mode paper if

- [ ] GRACE does not strongly improve performance.
- [ ] Patch CE failure is robust.
- [ ] No CE collapse is robust.
- [ ] The phenomenon repeats across at least 2 datasets or 2 backbones.

Possible title:

> When Entropy Hurts: A Failure-Mode Study of Patch-Level Auxiliary Supervision in WSI MIL

### No-go for Top 1% if

- [ ] Lung remains strongly negative.
- [ ] Calibration does not improve.
- [ ] Reliability head is flat/random.
- [ ] Effect appears only on near-ceiling RCC/ESCA.
- [ ] Effect does not transfer beyond one backbone.
- [ ] No mechanism evidence survives ablation.

---

## 8. Prior-art threats to handle

Before drafting final prose, verify and position against:

- CLAM — instance-level clustering/attention MIL.
- LNPL-MIL — noisy pseudo-label MIL.
- Label Cleaning MIL.
- AEM — attention entropy maximization for WSI MIL.
- H2-MIL / HIPT / DTFD-MIL / Cluster-to-Conquer — hierarchical/group MIL.
- TransMIL / DSMIL / ACMIL / ABMIL — standard baselines.
- MambaMIL / MamMIL / GMMamba-like methods — Mamba/SSM WSI MIL.
- UNI / CONCH / Virchow / GigaPath — pathology foundation features.
- Calibration literature — ECE, Brier, NLL, temperature scaling.

---

## 9. Immediate implementation target

First implementation target:

> **GRACE v1 = Group Disagreement Reliability Loss.**

Do not add EM, survival prediction, multimodal fusion, or new large architecture until GRACE v1/v2 pass the 14-day gate.

---

## 10. Current result snapshot policy

Before modifying code for GRACE, preserve the current result state. Since the project was not a git repository at session start and `results/` is ignored, preserve current lightweight result artifacts in a dated snapshot archive and commit the current source plus this research direction.

Heavy checkpoints and raw data should not be committed directly unless using a dedicated artifact store or Git LFS.
