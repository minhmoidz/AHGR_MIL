import numpy as np, sys
from sklearn.metrics import roc_auc_score
from mil_stats import *

rng = np.random.default_rng(7)
fails=[]
def chk(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ")+name+("  "+extra if extra else ""))
    if not cond: fails.append(name)

# --- 1. DeLong AUC == sklearn
y = rng.integers(0,2,600)
p1 = np.clip(0.5+0.25*y+rng.normal(0,.25,600),0,1)
p2 = np.clip(0.5+0.15*y+rng.normal(0,.25,600),0,1)
r = delong_roc_test(y,p1,p2)
chk("DeLong auc1==sklearn", abs(r['auc1']-roc_auc_score(y,p1))<1e-9, f"{r['auc1']:.6f}")
chk("DeLong auc2==sklearn", abs(r['auc2']-roc_auc_score(y,p2))<1e-9)

# --- 2. identical predictions -> delta 0, p=1
r0 = delong_roc_test(y,p1,p1.copy())
chk("DeLong identical -> delta 0", abs(r0['delta'])<1e-12, f"se={r0['se']:.2e}")
chk("DeLong identical -> p=1", r0['p_value']>0.999)

# --- 3. strongly different -> significant
chk("DeLong detects real diff", r['p_value']<0.05, f"p={r['p_value']:.2e} d={r['delta']:.4f}")

# --- 4. DeLong variance sanity vs bootstrap (iid, group=index)
g = np.arange(600)
pb = paired_cluster_bootstrap(y,p1,p2,g,lambda a,b: roc_auc_score(a,b), n_boot=1500, seed=1)
ratio = pb['se']/r['se']
chk("DeLong se ~ bootstrap se (0.7-1.4)", 0.7<ratio<1.4, f"ratio={ratio:.3f} delong={r['se']:.4f} boot={pb['se']:.4f}")

# --- 5. Brier decomposition identity
p = np.clip(rng.beta(2,2,4000),1e-6,1-1e-6)
yy = (rng.random(4000)<p).astype(int)
bd = brier_decomposition(yy,p,n_bins=20)
chk("Brier decomp residual ~0", abs(bd['residual'])<5e-3, f"res={bd['residual']:.2e} BS={bd['brier']:.4f}")
chk("Brier well-calib -> low reliability", bd['reliability']<0.005, f"rel={bd['reliability']:.5f}")
# miscalibrated: shift
bd2 = brier_decomposition(yy, np.clip(p*0.5,1e-6,1-1e-6), n_bins=20)
chk("Brier miscalib -> higher reliability", bd2['reliability']>bd['reliability']*5, f"{bd2['reliability']:.4f}")

# --- 6. ECE: calibrated probabilities should beat a shifted predictor
ece = expected_calibration_error(yy, p, n_bins=20)
ece_bad = expected_calibration_error(
    yy, np.clip(p * 0.5, 1e-6, 1 - 1e-6), n_bins=20
)
chk("ECE calibrated small", ece < 0.05, f"ece={ece:.4f}")
chk("ECE detects miscalibration", ece_bad > ece, f"bad={ece_bad:.4f}")

if fails:
    raise AssertionError(f"mil_stats checks failed: {fails}")
