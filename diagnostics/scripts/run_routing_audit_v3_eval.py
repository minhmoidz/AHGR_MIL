"""V3 per-slide evaluation (reuses verified V2 primitives + model)."""
import os, sys
import numpy as np
import torch

sys.path.insert(0, "/home/minhtt/Gmmamba_ours/diagnostics/scripts")
import run_routing_audit_v2 as R

from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import spearmanr

RAND_REPS = 20
KS = [1, 2, 3, 5, 7, 10]


def eval_scores(y, p1):
    """Label-INDEPENDENT scores -> (auroc, auprc, acc, f1, brier, nll)."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p1, dtype=float)
    n = len(y)
    if n == 0:
        return dict(auroc=float("nan"), auprc=float("nan"), acc=float("nan"),
                    f1=float("nan"), brier=float("nan"), nll=float("nan"))

    def safe(fn):
        try:
            return float(fn())
        except Exception:
            return float("nan")

    pred = (p > 0.5).astype(int)
    tp = float(np.sum((pred == 1) & (y == 1)))
    fp = float(np.sum((pred == 1) & (y == 0)))
    fn2 = float(np.sum((pred == 0) & (y == 1)))
    pr = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    rc = tp / (tp + fn2) if (tp + fn2) > 0 else float("nan")
    f1 = 2 * pr * rc / (pr + rc) if pr and pr + rc > 0 else (float("nan") if pr == float("nan") or rc == float("nan") else 0.0)
    eps = 1e-12
    return dict(
        auroc=safe(lambda: roc_auc_score(y, p)),
        auprc=safe(lambda: average_precision_score(y, p)),
        acc=float(((p > 0.5) == (y == 1)).mean()),
        f1=f1,
        brier=float(np.mean((p - y) ** 2)),
        nll=float(np.mean(-(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))),
    )


def spearman(a, b):
    """Tie-corrected Spearman correlation.

    Group weights can be clamped or constant, so ordinal argsort ranks are not
    valid: tied observations must receive average ranks.
    """
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.size < 2 or b.size < 2 or a.std() == 0 or b.std() == 0:
        return float("nan"), float("nan")
    result = spearmanr(a, b)
    return float(result.statistic), float(result.pvalue)


def process_slide(fold, sid, patient, y, H, ahgr, sm, clm, rng):
    """Per-slide oracle subsets, removal test, correlation + contribution structure.

    Returns dict(sub_rows, rem_rows, cor, contrib, full).
    """
    dev = H.device
    Gsel = H.shape[1]

    with torch.no_grad():
        _, aux = ahgr(H, return_aux=True)
    ent = aux["entropy"][0].float()
    w = aux["weight"][0].float()
    Hw = R.reweight(H, w)
    aff_raw = R.aff_of(Hw, sm)[0]
    aff = torch.softmax(aff_raw, dim=0)

    l_full, _ = R.css_from(Hw, sm, clm)
    pF = R.prob1(l_full)
    mFp = R.mpred(l_full)
    mFt = R.mtrue(l_full, y)
    aF = R.argmax_l(l_full)
    full = dict(variant="full", k=Gsel, p1=pF, m_pred=mFp, m_true=mFt, argmax=aF)

    _, d_true = R.loo_margin_true(H, w, sm, clm, y)
    dstr = np.argsort(d_true, kind="stable")
    ds_desc = dstr[::-1].copy()
    inf_desc = np.argsort(-np.abs(d_true), kind="stable").copy()

    w_ord = torch.argsort(w, descending=True)
    css_ord = torch.argsort(aff_raw, descending=True)

    variants = [
        ("oracle_support", torch.as_tensor(ds_desc, device=H.device)),
        ("oracle_influence", torch.as_tensor(inf_desc, device=H.device)),
        ("ahgr", w_ord),
        ("css", css_ord),
    ]

    sub_rows = []
    for k in KS:
        if k > Gsel:
            continue
        for vname, order in variants:
            idx_s = order[:k]
            Hs = Hw[:, idx_s, :]
            lk, _ = R.css_from(Hs, sm, clm)
            sub_rows.append(dict(variant=vname, k=int(k), p1=R.prob1(lk),
                                 m_pred=R.mpred(lk), m_true=R.mtrue(lk, y),
                                 argmax=R.argmax_l(lk)))
    # deterministic random-k (RAND_REPS repeated per slide, averaged)
    rand_rep = []
    for k in KS:
        if k > Gsel:
            continue
        p1s, mps, mts, args = [], [], [], []
        for rep in range(RAND_REPS):
            # Use the caller's seeded NumPy generator. torch.randperm without
            # an explicit generator made prior audit artifacts non-reproducible.
            idx_s = torch.as_tensor(
                rng.permutation(Gsel)[:k], device=H.device, dtype=torch.long
            )
            lk, _ = R.css_from(Hw[:, idx_s, :], sm, clm)
            p1 = R.prob1(lk)
            mp = R.mpred(lk)
            mt = R.mtrue(lk, y)
            am = R.argmax_l(lk)
            p1s.append(p1)
            mps.append(mp)
            mts.append(mt)
            args.append(am)
            rand_rep.append(dict(variant="random_k", k=int(k), rep=int(rep),
                                 p1=p1, m_pred=mp, m_true=mt, argmax=am))
        sub_rows.append(dict(variant="random_k", k=int(k),
                             p1=float(np.mean(p1s)), m_pred=float(np.mean(mps)),
                             m_true=float(np.mean(mts)), argmax=int(float(np.mean(mps)) > 0)))

    # ── removal test ──
    rem_cases = {
        "A_pos_support": int(ds_desc[0]),
        "B_neg_counter": int(dstr[0]),
        "C_max_abs": int(np.argmax(np.abs(d_true))),
        "D_random": int(rng.integers(0, Gsel)),
        "E_ahgr_top": int(w.argmax().item()),
        "F_css_top": int(aff_raw.argmax().item()),
    }
    rem_rows = []
    for vname, gi in rem_cases.items():
        keep = torch.arange(Gsel, device=H.device) != gi
        Hs = H[:, keep, :]
        ws = w[keep]
        ws = ws / ws.mean()
        Hrs = R.reweight(Hs, ws)
        lr, _ = R.css_from(Hrs, sm, clm)
        pr = R.prob1(lr)
        rm = R.mpred(lr)
        rt = R.mtrue(lr, y)
        ar = R.argmax_l(lr)
        rem_rows.append(dict(variant=vname, k=Gsel - 1, removed=gi,
                             p1=pr, m_pred=rm, m_true=rt, argmax=ar,
                             d_m_true=rt - mFt, d_m_pred=rm - mFp,
                             d_prob=pr - pF, flip=int(ar != aF)))

    # ── per-slide signed & magnitude correlations vs LOO ──
    wl = w.cpu().numpy()
    en = ent.cpu().numpy()
    afn = aff.cpu().numpy()
    dabs = np.abs(d_true)
    corr = {}
    for key, sc in (("ahgr", wl), ("entropy", en), ("css", afn)):
        c1, _ = spearman(sc, d_true)
        c2, _ = spearman(sc, dabs)
        corr[key + "_signed"] = c1
        corr[key + "_mag"] = c2

    contrib = dict(
        std_d=float(np.std(d_true)),
        range_d=float(np.ptp(d_true)),
        max_pos=float(np.max(d_true)),
        min_neg=float(np.min(d_true)),
        max_abs=float(np.max(dabs)),
        top1_share=float(np.max(dabs) / (np.sum(dabs) + 1e-12)),
        n_pos=int(np.sum(d_true > 0)),
        n_neg=int(np.sum(d_true < 0)),
        mean_d=float(np.mean(d_true)),
    )

    return dict(full=full, sub=sub_rows, rem=rem_rows, corr=corr, contrib=contrib,
                rand_rep=rand_rep)
