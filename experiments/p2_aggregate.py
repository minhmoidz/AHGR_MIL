"""
P2 results aggregator.

Reads all experiment outputs and prints summary tables for:
  - P2-4: Hyperparameter sweep (T and lambda)
  - P2-2: Multi-seed variance (seeds 42, 123, 456)
  - P2-1: Norm analysis summary (from norm_stats.csv)
"""

import os
import json
import csv
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP  = os.path.join(ROOT, 'experiments')
RES  = os.path.join(ROOT, 'results', 'p2_experiments')


def read_auc(path):
    """Read AUC from metrics.json. Returns None if missing."""
    try:
        with open(path) as f:
            d = json.load(f)
        return float(d['auc']) * 100
    except Exception:
        return None


def fmt(v, best=False, second=False):
    if v is None:
        return '  —   '
    s = f'{v:.2f}'
    if best:
        return f'**{s}**'
    if second:
        return f'_{s}_'
    return s


def table_sweep():
    """P2-4: T and lambda sweep results (fold_0 only)."""
    print("\n" + "="*60)
    print("P2-4: HYPERPARAMETER SENSITIVITY (fold_0, TCGA-ESCA UNI2-h)")
    print("="*60)

    # Temperature sweep
    T_values = [1.0, 1.5, 2.0, 3.0, 4.0]
    print(f"\n{'T (temperature)':<18}", end='')
    aucs = []
    for T in T_values:
        p = os.path.join(RES, 'sweep_T', f'T_{T}', 'fold_0', 'metrics.json')
        v = read_auc(p)
        aucs.append(v)
        print(f"{'T='+str(T):>8}", end='')
    print()
    print(f"{'AUC (%)':<18}", end='')
    best_v = max((v for v in aucs if v), default=None)
    for v in aucs:
        tag = v == best_v
        print(f"{'**'+f'{v:.2f}**' if tag else (f'{v:.2f}' if v else '—'):>8}", end='')
    print()

    # Lambda sweep
    L_values = [0.001, 0.005, 0.01, 0.05, 0.1]
    print(f"\n{'λ (aux weight)':<18}", end='')
    aucs_l = []
    for lam in L_values:
        p = os.path.join(RES, 'sweep_lambda', f'L_{lam}', 'fold_0', 'metrics.json')
        v = read_auc(p)
        aucs_l.append(v)
        print(f"{'λ='+str(lam):>9}", end='')
    print()
    print(f"{'AUC (%)':<18}", end='')
    best_l = max((v for v in aucs_l if v), default=None)
    for v in aucs_l:
        tag = v == best_l
        print(f"{'**'+f'{v:.2f}**' if tag else (f'{v:.2f}' if v else '—'):>9}", end='')
    print()


def table_multiseed():
    """P2-2: Multi-seed variance."""
    print("\n" + "="*60)
    print("P2-2: MULTI-SEED VARIANCE (TCGA-ESCA UNI2-h)")
    print("="*60)

    seeds = [42, 123, 456]
    n_folds = 5

    print(f"\n{'':>10}", end='')
    for fold in range(n_folds):
        print(f"  fold_{fold}", end='')
    print(f"  {'mean':>6}  {'std':>5}")

    for seed in seeds:
        fold_aucs = []
        for fold in range(n_folds):
            if seed == 42:
                # Use existing results
                p = os.path.join(ROOT, 'results', 'Ours-GMMamba',
                                 'TCGA-ESCA', f'fold_{fold}', 'v_temp2_cga_ls_cls',
                                 'metrics.json')
            else:
                p = os.path.join(RES, 'multi_seed',
                                 f'seed_{seed}', f'fold_{fold}', 'metrics.json')
            fold_aucs.append(read_auc(p))

        valid = [v for v in fold_aucs if v is not None]
        mean_v = np.mean(valid) if valid else None
        std_v  = np.std(valid)  if len(valid) > 1 else None

        print(f"  seed={seed:>3}", end='')
        for v in fold_aucs:
            print(f"  {f'{v:.2f}' if v else '—':>6}", end='')
        m = f'{mean_v:.2f}' if mean_v else '—'
        s = f'{std_v:.2f}' if std_v else '—'
        print(f"  {m:>6}  {s:>5}")

    # Inter-seed std at mean level
    seed42_aucs = []
    for fold in range(n_folds):
        p = os.path.join(ROOT, 'results', 'Ours-GMMamba',
                         'TCGA-ESCA', f'fold_{fold}', 'v_temp2_cga_ls_cls',
                         'metrics.json')
        seed42_aucs.append(read_auc(p))
    means_per_seed = []
    for seed in seeds:
        fold_aucs = []
        for fold in range(n_folds):
            if seed == 42:
                p = os.path.join(ROOT, 'results', 'Ours-GMMamba',
                                 'TCGA-ESCA', f'fold_{fold}', 'v_temp2_cga_ls_cls',
                                 'metrics.json')
            else:
                p = os.path.join(RES, 'multi_seed',
                                 f'seed_{seed}', f'fold_{fold}', 'metrics.json')
            v = read_auc(p)
            if v:
                fold_aucs.append(v)
        if fold_aucs:
            means_per_seed.append(np.mean(fold_aucs))
    if len(means_per_seed) > 1:
        print(f"\n  Inter-seed mean AUC std = {np.std(means_per_seed):.2f}%")


def table_norm():
    """P2-1: Norm analysis summary."""
    norm_csv = os.path.join(EXP, 'norm_stats.csv')
    if not os.path.exists(norm_csv):
        print("\n[P2-1] norm_stats.csv not found — run p2_norm_analysis.py first")
        return

    print("\n" + "="*60)
    print("P2-1: NORM DISTRIBUTION SUMMARY")
    print("="*60)

    rows = []
    with open(norm_csv) as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) for k, v in row.items()
                         if k not in ('slide_id',)})

    arr = np.array([[r['norm_imm'], r['norm_cga'], r['norm_ahgr'],
                     r['w_g'], r['H_tilde']] for r in rows])

    labels = ['After IMM', 'After CGA', 'After AHGR']
    print(f"\n{'Stage':<14} {'mean‖h‖':>9} {'std':>7} {'min':>7} {'max':>7}")
    print("-"*46)
    for i, lab in enumerate(labels):
        col = arr[:, i]
        print(f"{lab:<14} {col.mean():>9.3f} {col.std():>7.3f} "
              f"{col.min():>7.3f} {col.max():>7.3f}")

    ratio = arr[:, 2] / (arr[:, 0] + 1e-8)
    print(f"\nAHGR/IMM norm ratio: mean={ratio.mean():.3f}, std={ratio.std():.3f}")

    hard = arr[arr[:, 4] > 0.5]
    easy = arr[arr[:, 4] <= 0.5]
    if len(hard) > 0 and len(easy) > 0:
        print(f"\nHard groups (H̃>0.5):  n={len(hard)}, mean‖h‖={hard[:,2].mean():.3f}")
        print(f"Easy groups (H̃≤0.5):  n={len(easy)}, mean‖h‖={easy[:,2].mean():.3f}")
        print(f"Hard/Easy norm ratio:  {hard[:,2].mean()/easy[:,2].mean():.3f}x")


if __name__ == '__main__':
    table_norm()
    table_sweep()
    table_multiseed()
    print("\n[Done] P2 aggregation complete.")
