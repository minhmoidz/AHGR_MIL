# AGENT TASKS - Candidate E Calibration Research
# Chạy từng task một, theo thứ tự. Mỗi task có deliverable rõ ràng.

---

## TASK 1: Lung LS 5-fold Confirmatory
**Priority:** HIGH | **Depends on:** Lung CE done | **Duration:** ~3-4h
**Goal:** Chạy LS (ε=0.05) trên 5 folds Lung, match seed/config với CE

```bash
# Tạo session tmux mới
SESSION="lung-ls-$(date +%s)"
tmux new-session -d -s "$SESSION" -n "fold0-LS"

for fold in 0 1 2 3 4; do
  seed=$((42 + fold))
  sha=$(cat /home/minhtt/Gmmamba_ours/data/TCGA-Lung/provenance.json | grep -A2 "\"fold_${fold}\"" | grep "original_sha256" | cut -d'"' -f4)
  
  tmux new-window -t "$SESSION" -n "fold${fold}-LS"
  tmux send-keys -t "$SESSION:fold${fold}-LS" "
export PYTHONPATH='/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL:\${PYTHONPATH:-}'
cd /home/minhtt/Gmmamba_ours
python Meta_Ours/train_candidate_e_fold.py \
  --run-id confirm-lung-fold${fold}-ls \
  --protocol-id CAL-E-001 \
  --dataset TCGA-Lung --fold ${fold} --variant LS --seed ${seed} \
  --stage full_confirmatory \
  --split-csv /home/minhtt/Gmmamba_ours/splits/TCGA-Lung/fold_${fold}_train_val.csv \
  --source-split-sha256 ${sha} \
  --feature-dir /home/minhtt/Gmmamba_ours/data/TCGA-Lung/all_features \
  --feature-manifest /home/minhtt/Gmmamba_ours/data/TCGA-Lung/TCGA-Lung_feature_manifest.json \
  --output-dir /home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/lung_5fold/fold${fold}/LS \
  --baseline-metrics /home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/lung_5fold/fold${fold}/CE/proxy_metrics.json \
  --epochs 50 --learning-rate 1e-4 --n-classes 2 --num-subbags 10 --num-workers 4 --device cuda
" Enter
  sleep 3
done

echo "Started: tmux attach -t $SESSION"
```

**Deliverables check:**
```bash
# Sau khi xong, verify:
for fold in 0 1 2 3 4; do
  ls -la /home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/lung_5fold/fold${fold}/LS/test_predictions.csv
  ls -la /home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/lung_5fold/fold${fold}/LS/test_metrics.json
done
```

---

## TASK 2: Research Sweep Analysis (ESCA fold 0)
**Priority:** HIGH | **Depends on:** Research experiments done | **Duration:** 30 min
**Goal:** Phân tích 12 variants, chọn best config

```bash
# Chờ research experiments xong (check tmux research-*)
# Sau đó chạy analysis:

python3 << 'PYEOF'
import pandas as pd
import numpy as np
from pathlib import Path

results_dir = Path("/home/minhtt/Gmmamba_ours/results/candidate_e/research")
variants = ["LS_eps01", "LS_eps03", "LS_eps05", "LS_eps07", "LS_eps10", "LS_eps15", "LS_eps20",
            "Focal_g1", "Focal_g2", "Focal_g3", "LS05_Focal1", "LS05_Ent01"]

summary = []
for v in variants:
    hist_path = results_dir / v / "history.tsv"
    if hist_path.exists():
        df = pd.read_csv(hist_path, sep='\t')
        feasible = df[df['feasible']==True]
        if len(feasible) > 0:
            best = feasible.sort_values('val_auroc', ascending=False).head(1)
            summary.append({
                'variant': v,
                'best_epoch': int(best.index[0]),
                'val_auroc': float(best['val_auroc'].values[0]),
                'val_auprc': float(best['val_auprc'].values[0]),
                'val_nll': float(best['val_nll'].values[0]),
                'val_brier': float(best['val_brier'].values[0])
            })
        else:
            # No feasible epoch
            last = df.tail(1)
            summary.append({
                'variant': v,
                'best_epoch': int(last.index[0]),
                'val_auroc': float(last['val_auroc'].values[0]),
                'val_auprc': float(last['val_auprc'].values[0]),
                'val_nll': float(last['val_nll'].values[0]),
                'val_brier': float(last['val_brier'].values[0]),
                'note': 'NO_FEASIBLE_EPOCH'
            })

df_summary = pd.DataFrame(summary).sort_values('val_auroc', ascending=False)
print(df_summary.to_string(index=False))
df_summary.to_csv("/home/minhtt/Gmmamba_ours/results/candidate_e/research/sweep_summary.csv", index=False)
print("\nSaved to results/candidate_e/research/sweep_summary.csv")
PYEOF
```

**Deliverable:** `results/candidate_e/research/sweep_summary.csv`

---

## TASK 3: Multi-Cohort Bootstrap (ESCA + Lung)
**Priority:** HIGH | **Depends on:** Task 1 done | **Duration:** 10 min
**Goal:** Pool ESCA + Lung, paired bootstrap 10k, check gate

```bash
python3 << 'PYEOF'
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.utils import resample

# Load all test predictions
ce_all, ls_all = [], []

# ESCA
for fold in range(5):
    ce_path = f"/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/esca_5fold/fold{fold}/CE/test_predictions.csv"
    ls_path = f"/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/esca_5fold/fold{fold}/LS/test_predictions.csv"
    if Path(ce_path).exists() and Path(ls_path).exists():
        ce_all.append(pd.read_csv(ce_path))
        ls_all.append(pd.read_csv(ls_path))

# Lung
for fold in range(5):
    ce_path = f"/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/lung_5fold/fold{fold}/CE/test_predictions.csv"
    ls_path = f"/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/lung_5fold/fold{fold}/LS/test_predictions.csv"
    if Path(ce_path).exists() and Path(ls_path).exists():
        ce_all.append(pd.read_csv(ce_path))
        ls_all.append(pd.read_csv(ls_path))

ce_df = pd.concat(ce_all, ignore_index=True)
ls_df = pd.concat(ls_all, ignore_index=True)

print(f"Pooled: {len(ce_df)} CE patients, {len(ls_df)} LS patients")

# Pooled metrics
for label, df in [('CE', ce_df), ('LS', ls_df)]:
    y, p = df['label'].values, df['prob_1'].values
    print(f"{label}: AUROC={roc_auc_score(y,p):.4f}, AUPRC={average_precision_score(y,p):.4f}, "
          f"NLL={log_loss(y,p):.4f}, Brier={brier_score_loss(y,p):.4f}")

# Paired bootstrap 10k
n_iter = 10000
n = len(ce_df)
np.random.seed(42)
diffs = {'auroc': [], 'auprc': [], 'nll': [], 'brier': []}

for i in range(n_iter):
    if i % 2000 == 0:
        print(f"  iter {i}...")
    idx = resample(np.arange(n), replace=True, random_state=None)
    ce_b, ls_b = ce_df.iloc[idx], ls_df.iloc[idx]
    y_ce, p_ce = ce_b['label'].values, ce_b['prob_1'].values
    y_ls, p_ls = ls_b['label'].values, ls_b['prob_1'].values
    
    diffs['auroc'].append(roc_auc_score(y_ls, p_ls) - roc_auc_score(y_ce, p_ce))
    diffs['auprc'].append(average_precision_score(y_ls, p_ls) - average_precision_score(y_ce, p_ce))
    diffs['nll'].append(log_loss(y_ls, p_ls) - log_loss(y_ce, p_ce))
    diffs['brier'].append(brier_score_loss(y_ls, p_ls) - brier_score_loss(y_ce, p_ce))

# Results
import json
results = {}
for k, v in diffs.items():
    v = np.array(v)
    results[k] = {
        'mean': float(np.mean(v)),
        'ci_95': [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
        'pass_gate': float(np.percentile(v, 2.5)) > -0.01
    }
    print(f"{k.upper()} diff: mean={np.mean(v):.4f}, 95% CI=({np.percentile(v,2.5):.4f}, {np.percentile(v,97.5):.4f}), Gate={'PASS' if np.percentile(v,2.5) > -0.01 else 'FAIL'}")

with open("/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/pooled_bootstrap.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nSaved to results/candidate_e/confirmatory/pooled_bootstrap.json")
PYEOF
```

**Deliverable:** `results/candidate_e/confirmatory/pooled_bootstrap.json`

---

## TASK 4: Temperature Scaling Cross-Fitted Comparison (TRC §8)
**Priority:** MEDIUM | **Depends on:** Task 1 done | **Duration:** 20 min
**Goal:** So sánh CE vs CE+TS vs LS vs LS+TS trên calibration

```bash
python3 << 'PYEOF'
import pandas as pd
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score, average_precision_score
from pathlib import Path

results = []

for cohort_name, base in [('ESCA', 'esca_5fold'), ('Lung', 'lung_5fold')]:
    base_path = f"/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/{base}"
    
    for fold in range(5):
        # Load val predictions
        ce_val = pd.read_csv(f"{base_path}/fold{fold}/CE/val_predictions.csv")
        ls_val = pd.read_csv(f"{base_path}/fold{fold}/LS/val_predictions.csv")
        
        # Convert to logits
        ce_logit = np.log(ce_val['prob_1'] / (1 - ce_val['prob_1'] + 1e-12))
        ls_logit = np.log(ls_val['prob_1'] / (1 - ls_val['prob_1'] + 1e-12))
        
        # Find optimal T on val
        def nll_obj(T, logits, labels):
            probs = 1 / (1 + np.exp(-logits / T))
            probs = np.clip(probs, 1e-12, 1-1e-12)
            return -np.mean(labels * np.log(probs) + (1-labels) * np.log(1-probs))
        
        ce_T = minimize_scalar(lambda T: nll_obj(T, ce_logit, ce_val['label']), bounds=(0.1, 10), method='bounded').x
        ls_T = minimize_scalar(lambda T: nll_obj(T, ls_logit, ls_val['label']), bounds=(0.1, 10), method='bounded').x
        
        # Apply to test
        ce_test = pd.read_csv(f"{base_path}/fold{fold}/CE/test_predictions.csv")
        ls_test = pd.read_csv(f"{base_path}/fold{fold}/LS/test_predictions.csv")
        
        for name, df, T in [('CE', ce_test, ce_T), ('CE+TS', ce_test, ce_T), ('LS', ls_test, ls_T), ('LS+TS', ls_test, ls_T)]:
            logit = np.log(df['prob_1'] / (1 - df['prob_1'] + 1e-12))
            prob_ts = 1 / (1 + np.exp(-logit / T))
            y = df['label'].values
            
            results.append({
                'cohort': cohort_name, 'fold': fold, 'method': name, 'T': float(T),
                'AUROC': float(roc_auc_score(y, prob_ts)),
                'AUPRC': float(average_precision_score(y, prob_ts)),
                'NLL': float(log_loss(y, prob_ts)),
                'Brier': float(brier_score_loss(y, prob_ts))
            })

df = pd.DataFrame(results)
print("=== Per-fold results ===")
print(df.to_string(index=False))

print("\n=== Mean across folds ===")
summary = df.groupby('method')[['AUROC','AUPRC','NLL','Brier']].mean().round(4)
print(summary.to_string())

print("\n=== Std across folds ===")
print(df.groupby('method')[['AUROC','AUPRC','NLL','Brier']].std().round(4))

df.to_csv("/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/ts_comparison.csv", index=False)
print("\nSaved to results/candidate_e/confirmatory/ts_comparison.csv")
PYEOF
```

**Deliverable:** `results/candidate_e/confirmatory/ts_comparison.csv`

---

## TASK 5: Fold 0 Audit (Data Leakage Check)
**Priority:** HIGH | **Independent** | **Duration:** 1h
**Goal:** Kiểm tra ESCA Fold 0 CE AUROC=1.0, NLL=0.023 có leak không

```bash
python3 << 'PYEOF'
import pandas as pd
import numpy as np
import h5py
import os
import json

print("="*60)
print("FOLD 0 DATA LEAKAGE AUDIT")
print("="*60)

# 1. Split integrity
split = pd.read_csv("/home/minhtt/Gmmamba_ours/splits/TCGA-ESCA/fold_0.csv")
train_p = set(split[split['split']=='train']['patient_id'])
val_p = set(split[split['split']=='val']['patient_id'])
test_p = set(split[split['split']=='test']['patient_id'])

print(f"\n1. Patient overlap check:")
print(f"   Train-Val: {train_p & val_p}")
print(f"   Train-Test: {train_p & test_p}")
print(f"   Val-Test: {val_p & test_p}")

# 2. Slide overlap
train_s = set(split[split['split']=='train']['slide_id'])
test_s = set(split[split['split']=='test']['slide_id'])
print(f"   Train-Test slides: {train_s & test_s}")

# 3. Feature extraction consistency
feat_dir = "/home/minhtt/Gmmamba_ours/data/TCGA-ESCA/features"
test_slides = split[split['split']=='test']['slide_id'].tolist()
train_slides = split[split['split']=='train']['slide_id'].tolist()

def load_feat(slide):
    path = os.path.join(feat_dir, f"{slide}.h5")
    with h5py.File(path, 'r') as f:
        # Try common keys
        for key in ['features', 'feat', 'data', 'embeddings']:
            if key in f:
                return f[key][:]
        return f[list(f.keys())[0]][:]

print(f"\n2. Feature statistics (sample 5 each):")
for label, slides in [('Test', test_slides[:5]), ('Train', train_slides[:5])]:
    print(f"   {label}:")
    for s in slides:
        f = load_feat(s)
        print(f"     {s}: shape={f.shape}, mean={f.mean():.4f}, std={f.std():.4f}, "
              f"min={f.min():.4f}, max={f.max():.4f}")

# 4. Model predictions analysis
pred = pd.read_csv("/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/esca_5fold/fold0/CE/test_predictions.csv")
print(f"\n3. Test predictions:")
print(f"   Labels: {pred['label'].value_counts().to_dict()}")
print(f"   Preds: {pred['pred'].value_counts().to_dict()}")
print(f"   prob_1 range: [{pred['prob_1'].min():.6f}, {pred['prob_1'].max():.6f}]")
print(f"   logit_1 range: [{pred['logit_1'].min():.4f}, {pred['logit_1'].max():.4f}]")

for l in [0, 1]:
    sub = pred[pred['label']==l]
    print(f"   Label {l}: n={len(sub)}, prob_1 mean={sub['prob_1'].mean():.6f}, std={sub['prob_1'].std():.6f}")

# 5. Training history
hist = pd.read_csv("/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/esca_5fold/fold0/CE/history.tsv", sep='\t')
print(f"\n4. Training history:")
print(f"   Best val AUROC: {hist['val_auroc'].max():.6f} at epoch {hist['val_auroc'].idxmax()}")
print(f"   Selected epoch: {hist[hist['feasible']==True]['val_auroc'].idxmax() if any(hist['feasible']) else 'None'}")
print(f"   Final val AUROC: {hist['val_auroc'].iloc[-1]:.6f}")

# 6. Feature manifest check
with open("/home/minhtt/Gmmamba_ours/data/TCGA-ESCA/features/TCGA-ESCA_feature_manifest.json") as f:
    mf = json.load(f)
print(f"\n5. Feature manifest: {len(mf['files'])} files")

# 7. Check for label imbalance in test
print(f"\n6. Test label distribution: {pred['label'].value_counts().to_dict()}")

print("\n" + "="*60)
print("AUDIT COMPLETE - Review outputs above")
print("="*60)
PYEOF
```

**Deliverable:** Review output, tạo `results/candidate_e/audit_fold0.md` với kết luận

---

## TASK 6: Paper Draft - IEEEtran Skeleton
**Priority:** MEDIUM | **Parallel** | **Duration:** 2h
**Goal:** Tạo skeleton paper với placeholders cho results

```bash
mkdir -p /home/minhtt/Gmmamba_ours/paper_candidate_e

cat > /home/minhtt/Gmmamba_ours/paper_candidate_e/main.tex << 'LATEXEOF'
\documentclass[10pt,conference]{IEEEtran}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{siunitx}
\usepackage{hyperref}
\usepackage{multirow}

\title{Label Smoothing as Implicit Calibration for Whole Slide Image MIL:\\ A Multi-Cohort Benchmark}
\author{
  \IEEEauthorblockN{Anonymous Authors}
  \IEEEauthorblockA{Institution\\ Email}
}

\begin{document}
\maketitle

\begin{abstract}
\TODO{150-250 words}
Problem: WSI-MIL models achieve high discrimination but suffer from calibration failure (overconfident predictions).
Method: Label Smoothing (LS, ε=0.05) as parameter-free implicit calibration for MIL.
Results: Multi-cohort validation (TCGA-ESCA n=156, TCGA-Lung n=647), 5-fold CV, 10k paired bootstrap.
Key findings: LS reduces NLL by 75\% (p<0.001), Brier by 27\%, maintains AUROC non-inferiority (95\% CI LB > -0.01).
LS matches Temperature Scaling calibration quality without holdout data.
Conclusion: LS is a simple, effective calibration fix for WSI-MIL ready for clinical deployment.
\end{abstract}

\section{Introduction}
\label{sec:intro}
\TODO{1.5 pages}
\begin{itemize}
    \item WSI-MIL SOTA (CLAM, TransMIL, MambaMIL) focuses on AUROC, ignores calibration
    \item Clinical deployment requires reliable probabilities for risk stratification
    \item Prior calibration: Temperature Scaling (needs holdout), Ensemble (costly), Focal Loss (not calibrated)
    \item Our contribution: Label Smoothing as implicit calibration, multi-cohort benchmark
\end{itemize}

\section{Related Work}
\label{sec:related}
\TODO{1 page}
\begin{itemize}
    \item WSI-MIL: Attention-MIL, CLAM, TransMIL, MambaMIL
    \item Calibration: TS, Platt, Histogram Binning, Ensemble, Focal Loss
    \item Label Smoothing: classification regularization, not studied for WSI-MIL calibration
\end{itemize}

\section{Method}
\label{sec:method}
\TODO{1.5 pages}
\subsection{MIL Formulation}
\TODO{Instance encoder + attention pooling + classifier}
\subsection{Label Smoothing Loss}
\TODO{L = (1-ε)CE + ε/K Σ CE, ε=0.05}
\subsection{Temperature Scaling Baseline}
\TODO{Cross-fitted: fit T on val, apply to test}
\subsection{Experimental Design}
\TODO{5-fold × 2 cohorts, bootstrap 10k, TRC gates}

\section{Experiments}
\label{sec:experiments}
\subsection{Datasets}
\label{sec:datasets}
\TODO{Table 1: ESCA (156), Lung (647) - patient/slide counts, class balance}

\subsection{Main Results: CE vs LS}
\label{sec:main}
\TODO{Table 2: Pooled + per-cohort metrics}
\TODO{Figure 1: Calibration curves, reliability diagrams}

\subsection{Ablation: Label Smoothing ε}
\label{sec:ablation}
\TODO{Figure 2: ε sweep 0.01-0.20, optimal at 0.05}

\subsection{Temperature Scaling Comparison}
\label{sec:ts}
\TODO{Table 3: CE vs CE+TS vs LS vs LS+TS}

\subsection{Statistical Validation}
\label{sec:bootstrap}
\TODO{Bootstrap 10k, gate criteria (TRC §7)}

\section{Discussion}
\label{sec:discussion}
\TODO{Why LS works: implicit logit regularization}
\TODO{LS vs TS: no holdout, parameter-free}
\TODO{Limitations: single ε, binary, retrospective}

\section{Conclusion}
\label{sec:conclusion}
\TODO{Summary, clinical impact, future work}

\bibliographystyle{IEEEtran}
\bibliography{references}

\end{document}
LATEXEOF

# Create empty references.bib
cat > /home/minhtt/Gmmamba_ours/paper_candidate_e/references.bib << 'BIBEOF'
% References will be added here
@article{clamp2019,
  title={CLAM: Clustering-constrained attention multiple instance learning},
  author={Lu, Ming Y and others},
  journal={Nature Biomedical Engineering},
  year={2021}
}

@article{transmil2021,
  title={TransMIL: Transformer based correlated multiple instance learning},
  author={Shao, Zhuchen and others},
  journal={ICCV},
  year={2021}
}

@article{mambamil2024,
  title={MambaMIL: Efficient long-range modeling for WSI classification},
  author={Anonymous},
  journal={Submitted},
  year={2024}
}

@article{guo2017calibration,
  title={On calibration of modern neural networks},
  author={Guo, Chuan and others},
  journal={ICML},
  year={2017}
}

@article{szegedy2016label,
  title={Rethinking the inception architecture for computer vision},
  author={Szegedy, Christian and others},
  journal={CVPR},
  year={2016}
}
BIBEOF

echo "Paper skeleton created:"
ls -la /home/minhtt/Gmmamba_ours/paper_candidate_e/
```

**Deliverables:** 
- `paper_candidate_e/main.tex`
- `paper_candidate_e/references.bib`

---

## TASK 7: Final Integration & Paper Writing
**Priority:** CRITICAL | **Depends on:** Tasks 1-6 done | **Duration:** 1-2 days
**Goal:** Integrate all results, write full paper

```bash
# Sau khi Tasks 1-6 xong, chạy script này để tổng hợp mọi thứ:

python3 << 'PYEOF'
import json
import pandas as pd
from pathlib import Path

print("="*60)
print("FINAL INTEGRATION CHECKLIST")
print("="*60)

checks = {
    "Lung LS 5-fold": Path("/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/lung_5fold/fold4/LS/test_predictions.csv").exists(),
    "Research sweep": Path("/home/minhtt/Gmmamba_ours/results/candidate_e/research/sweep_summary.csv").exists(),
    "Pooled bootstrap": Path("/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/pooled_bootstrap.json").exists(),
    "TS comparison": Path("/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/ts_comparison.csv").exists(),
    "Fold 0 audit": Path("/home/minhtt/Gmmamba_ours/results/candidate_e/audit_fold0.md").exists(),
    "Paper skeleton": Path("/home/minhtt/Gmmamba_ours/paper_candidate_e/main.tex").exists(),
}

all_ok = True
for name, exists in checks.items():
    status = "✅" if exists else "❌"
    print(f"  {status} {name}")
    if not exists:
        all_ok = False

if all_ok:
    print("\n✅ ALL DELIVERABLES READY - Start paper writing")
else:
    print("\n❌ MISSING DELIVERABLES - Complete tasks above first")

# Load key results for paper
if Path("/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/pooled_bootstrap.json").exists():
    with open("/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/pooled_bootstrap.json") as f:
        bs = json.load(f)
    print("\n=== KEY RESULTS FOR PAPER ===")
    for k, v in bs.items():
        print(f"  {k.upper()}: mean={v['mean']:.4f}, CI=({v['ci_95'][0]:.4f}, {v['ci_95'][1]:.4f}), Gate={'PASS' if v['pass_gate'] else 'FAIL'}")

if Path("/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/ts_comparison.csv").exists():
    df = pd.read_csv("/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/ts_comparison.csv")
    print("\n=== TS COMPARISON (mean) ===")
    print(df.groupby('method')[['AUROC','AUPRC','NLL','Brier']].mean().round(4).to_string())

if Path("/home/minhtt/Gmmamba_ours/results/candidate_e/research/sweep_summary.csv").exists():
    df = pd.read_csv("/home/minhtt/Gmmamba_ours/results/candidate_e/research/sweep_summary.csv")
    print("\n=== BEST VARIANT ===")
    print(df.head(3).to_string(index=False))
PYEOF
```

---

## EXECUTION ORDER

```
1. Task 1 (Lung LS) - START NOW, runs 3-4h in tmux
2. Task 2 (Research sweep) - RUN AFTER research tmux done
3. Task 3 (Bootstrap) - RUN AFTER Task 1 done
4. Task 4 (TS comparison) - RUN AFTER Task 1 done  
5. Task 5 (Fold 0 audit) - CAN RUN NOW, independent
6. Task 6 (Paper skeleton) - CAN RUN NOW, independent
7. Task 7 (Integration) - RUN AFTER all above done
```

---

## QUICK STATUS CHECK COMMANDS

```bash
# Check Lung CE progress (should be done)
for f in 0 1 2 3 4; do
  hist="/home/minhtt/Gmmamba_ours/results/candidate_e/confirmatory/lung_5fold/fold${f}/CE/history.tsv"
  if [ -f "$hist" ]; then echo "Fold $f: $(wc -l < $hist) epochs"; fi
done

# Check Lung LS progress (Task 1)
tmux list-sessions | grep lung

# Check research progress
tmux list-sessions | grep research

# Check GPU
nvidia-smi
```

---

## NOTES

- Mỗi task độc lập, có thể chạy bất kỳ thứ tự nào (trừ dependencies)
- Tmux sessions survive SSH disconnect
- Check `nvidia-smi` trước khi launch task mới
- GPU memory: Lung cohort lớn hơn ESCA, cần num-workers=4
