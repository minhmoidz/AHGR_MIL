import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
import os

results_dir = "g:/baseline/results/Ours-GMMamba/TCGA-ESCA"
folds = range(5)
accs, aucs, f1s = [], [], []

for f in folds:
    path = f"{results_dir}/fold_{f}/ours_v1_temp2/predictions.csv"
    if not os.path.exists(path):
        print(f"Missing {path}")
        continue
    df = pd.read_csv(path)
    y_true = df["label"]
    y_prob = df["prob"]
    y_pred = df["pred"]
    
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    f1 = f1_score(y_true, y_pred)
    
    accs.append(acc)
    aucs.append(auc)
    f1s.append(f1)
    print(f"Fold {f}: Acc={acc:.4f}, AUC={auc:.4f}, F1={f1:.4f}")

print("\nMean ± Std:")
print(f"Accuracy: {np.mean(accs)*100:.2f}% ± {np.std(accs)*100:.2f}")
print(f"AUC:      {np.mean(aucs)*100:.2f}% ± {np.std(aucs)*100:.2f}")
print(f"F1:       {np.mean(f1s)*100:.2f}% ± {np.std(f1s)*100:.2f}")
