"""
mil_stats.py — Thư viện thống kê cho phân tích MIL/WSI ở mức paper.

Cung cấp:
  - fast DeLong test (paired, hai ROC tương quan trên cùng mẫu)
  - cluster bootstrap ở mức BỆNH NHÂN (không phải slide)
  - TOST equivalence test (chứng minh "không khác biệt")
  - Murphy Brier score decomposition (Reliability / Resolution / Uncertainty)
  - ECE (equal-width và equal-mass/adaptive)
  - risk-coverage curve, AURC, E-AURC
  - Holm-Bonferroni correction

Chỉ phụ thuộc: numpy, scipy, sklearn.
Tác giả: sinh cho dự án HIER-MIL. Không có state toàn cục, an toàn khi import.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score

__all__ = [
    "delong_roc_test", "delong_roc_variance",
    "cluster_bootstrap", "paired_cluster_bootstrap",
    "tost_from_bootstrap", "tost_paired",
    "brier_decomposition", "expected_calibration_error",
    "reliability_curve", "risk_coverage", "holm_bonferroni",
    "binary_metrics", "is_degenerate", "calibration_slope_intercept",
]

EPS = 1e-12


# ----------------------------------------------------------------------------
# 0. Tiện ích chung
# ----------------------------------------------------------------------------

def is_degenerate(y: np.ndarray) -> bool:
    """True nếu vector nhãn chỉ có 1 class -> AUROC không xác định."""
    y = np.asarray(y)
    return y.size == 0 or len(np.unique(y)) < 2


def binary_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    """Bộ metric đầy đủ cho bài toán nhị phân. Trả nan cho metric không xác định."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    out = {}
    if is_degenerate(y):
        out["auroc"] = np.nan
        out["auprc"] = np.nan
    else:
        out["auroc"] = roc_auc_score(y, p)
        out["auprc"] = average_precision_score(y, p)

    yhat = (p >= threshold).astype(int)
    tp = np.sum((yhat == 1) & (y == 1))
    tn = np.sum((yhat == 0) & (y == 0))
    fp = np.sum((yhat == 1) & (y == 0))
    fn = np.sum((yhat == 0) & (y == 1))

    out["acc"] = (tp + tn) / max(len(y), 1)
    prec1 = tp / max(tp + fp, 1)
    rec1 = tp / max(tp + fn, 1)
    prec0 = tn / max(tn + fn, 1)
    rec0 = tn / max(tn + fp, 1)
    f1_1 = 2 * prec1 * rec1 / max(prec1 + rec1, EPS)
    f1_0 = 2 * prec0 * rec0 / max(prec0 + rec0, EPS)
    out["macro_f1"] = 0.5 * (f1_0 + f1_1)
    out["balanced_acc"] = 0.5 * (rec0 + rec1)
    out["sensitivity"] = rec1
    out["specificity"] = rec0

    out["brier"] = float(np.mean((p - y) ** 2))
    pc = np.clip(p, EPS, 1 - EPS)
    out["nll"] = float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
    out["ece"] = expected_calibration_error(y, p, n_bins=15, strategy="uniform")
    out["ece_adaptive"] = expected_calibration_error(y, p, n_bins=15, strategy="quantile")
    bd = brier_decomposition(y, p, n_bins=15)
    out["brier_reliability"] = bd["reliability"]
    out["brier_resolution"] = bd["resolution"]
    out["brier_uncertainty"] = bd["uncertainty"]
    rc = risk_coverage(y, p)
    out["aurc"] = rc["aurc"]
    out["eaurc"] = rc["eaurc"]

    cal = calibration_slope_intercept(y, p)
    out["cal_slope"] = cal["slope"]
    out["cal_citl"] = cal["citl"]
    out["cal_intercept"] = cal["intercept"]
    return out


def _logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def calibration_slope_intercept(y, p) -> dict:
    """
    Cox recalibration — KHÔNG phân bin, không tham số tuỳ chọn.

      slope     : hệ số b trong y ~ sigmoid(a + b*logit(p))
                  b = 1 hoàn hảo; b < 1 quá tự tin; b > 1 quá thủ tin
      citl      : calibration-in-the-large, a trong y ~ sigmoid(logit(p) + a)
                  0 hoàn hảo; > 0 nghĩa là model dự đoán thấp hơn thực tế
      intercept : a khi ước lượng đồng thời với slope
    """
    from scipy import optimize
    y = np.asarray(y, dtype=float)
    lp = _logit(p)
    if y.size == 0 or len(np.unique(y)) < 2:
        return dict(slope=np.nan, intercept=np.nan, citl=np.nan)

    def nll(params):
        a, b = params
        z = a + b * lp
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    res = optimize.minimize(nll, x0=np.array([0.0, 1.0]), method="BFGS")
    a_hat, b_hat = res.x

    def nll_citl(a):
        z = lp + a
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    r2 = optimize.minimize_scalar(nll_citl, bounds=(-10, 10), method="bounded")
    return dict(slope=float(b_hat), intercept=float(a_hat), citl=float(r2.x))


# ----------------------------------------------------------------------------
# 1. Fast DeLong (Sun & Xu, 2014)
# ----------------------------------------------------------------------------

def _compute_midrank(x: np.ndarray) -> np.ndarray:
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def _fast_delong(preds_sorted: np.ndarray, m: int):
    """
    preds_sorted : [k, n] — các mẫu DƯƠNG xếp trước (m cột đầu).
    m            : số mẫu dương.
    Trả (aucs [k], cov [k,k]).
    """
    k, total = preds_sorted.shape
    n = total - m
    pos = preds_sorted[:, :m]
    neg = preds_sorted[:, m:]

    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, total], dtype=float)
    for r in range(k):
        tx[r] = _compute_midrank(pos[r])
        ty[r] = _compute_midrank(neg[r])
        tz[r] = _compute_midrank(preds_sorted[r])

    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01) if k > 1 else np.array([[np.var(v01[0], ddof=1)]])
    sy = np.cov(v10) if k > 1 else np.array([[np.var(v10[0], ddof=1)]])
    sx = np.atleast_2d(sx)
    sy = np.atleast_2d(sy)
    cov = sx / m + sy / n
    return aucs, cov


def delong_roc_variance(y: np.ndarray, p: np.ndarray):
    """AUC và phương sai DeLong cho MỘT model. Trả (auc, var)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    order = np.argsort(-y)          # dương (1) trước
    y_s, p_s = y[order], p[order]
    m = int(np.sum(y_s == 1))
    aucs, cov = _fast_delong(p_s[None, :], m)
    return float(aucs[0]), float(cov[0, 0])


def delong_roc_test(y: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict:
    """
    Paired DeLong test cho hai ROC tương quan trên CÙNG mẫu.
    Trả dict: auc1, auc2, delta, se, z, p_value, ci95_low, ci95_high.
    """
    y = np.asarray(y).astype(int)
    p1 = np.asarray(p1).astype(float)
    p2 = np.asarray(p2).astype(float)
    if is_degenerate(y):
        return dict(auc1=np.nan, auc2=np.nan, delta=np.nan, se=np.nan,
                    z=np.nan, p_value=np.nan, ci95_low=np.nan, ci95_high=np.nan,
                    n=len(y), note="degenerate: chỉ 1 class")

    order = np.argsort(-y)
    y_s = y[order]
    preds = np.vstack([p1[order], p2[order]])
    m = int(np.sum(y_s == 1))
    aucs, cov = _fast_delong(preds, m)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    se = float(np.sqrt(max(var, 0.0)))
    delta = float(aucs[0] - aucs[1])
    if se < EPS:
        z, pval = 0.0, 1.0
    else:
        z = delta / se
        pval = 2 * stats.norm.sf(abs(z))
    return dict(auc1=float(aucs[0]), auc2=float(aucs[1]), delta=delta, se=se,
                z=float(z), p_value=float(pval),
                ci95_low=delta - 1.96 * se, ci95_high=delta + 1.96 * se,
                n=len(y), note="")


# ----------------------------------------------------------------------------
# 2. Cluster bootstrap ở mức bệnh nhân
# ----------------------------------------------------------------------------

class _ClusterIndex:
    """Tiền tính chỉ số theo cluster MỘT LẦN. Gọi lại trong vòng lặp bootstrap
    nhanh hơn ~10x so với dựng lại dict mỗi vòng."""

    __slots__ = ("members", "n_groups")

    def __init__(self, groups: np.ndarray):
        groups = np.asarray(groups)
        order = np.argsort(groups, kind="stable")
        sorted_g = groups[order]
        # ranh giới giữa các cluster liền kề
        cuts = np.flatnonzero(sorted_g[1:] != sorted_g[:-1]) + 1
        self.members = np.split(order, cuts)
        self.n_groups = len(self.members)

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        picked = rng.integers(0, self.n_groups, size=self.n_groups)
        return np.concatenate([self.members[i] for i in picked])


def _resample_patients(groups: np.ndarray, rng: np.random.Generator):
    """Resample có hoàn lại ở mức cluster. Trả chỉ số hàng.
    (Giữ lại cho tương thích ngược; dùng _ClusterIndex khi lặp nhiều lần.)"""
    return _ClusterIndex(groups).draw(rng)


def cluster_bootstrap(y, p, groups, metric_fn, n_boot=2000, seed=0, alpha=0.05):
    """
    Bootstrap CI cho một metric, resample ở mức `groups` (patient_id).
    metric_fn(y, p) -> float (được phép trả nan).
    Trả dict: point, mean, se, ci_low, ci_high, n_valid, n_boot.
    """
    y = np.asarray(y); p = np.asarray(p); groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    ci = _ClusterIndex(groups)
    point = metric_fn(y, p)
    vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = ci.draw(rng)
        try:
            vals[b] = metric_fn(y[idx], p[idx])
        except Exception:
            vals[b] = np.nan
    ok = vals[np.isfinite(vals)]
    if ok.size < 10:
        return dict(point=point, mean=np.nan, se=np.nan, ci_low=np.nan,
                    ci_high=np.nan, n_valid=int(ok.size), n_boot=n_boot)
    lo, hi = np.percentile(ok, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return dict(point=float(point), mean=float(np.mean(ok)), se=float(np.std(ok, ddof=1)),
                ci_low=float(lo), ci_high=float(hi), n_valid=int(ok.size), n_boot=n_boot)


def paired_cluster_bootstrap(y, p_a, p_b, groups, metric_fn,
                             n_boot=2000, seed=0, alpha=0.05):
    """
    Bootstrap PHÂN PHỐI CỦA HIỆU (metric_a - metric_b) trên cùng bệnh nhân.
    Đây là thứ dùng cho cả CI lẫn TOST.
    Trả dict kèm `deltas` (mảng bootstrap) để tái sử dụng.
    """
    y = np.asarray(y); p_a = np.asarray(p_a); p_b = np.asarray(p_b)
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    ci = _ClusterIndex(groups)
    point = metric_fn(y, p_a) - metric_fn(y, p_b)
    deltas = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = ci.draw(rng)
        try:
            deltas[b] = metric_fn(y[idx], p_a[idx]) - metric_fn(y[idx], p_b[idx])
        except Exception:
            deltas[b] = np.nan
    ok = deltas[np.isfinite(deltas)]
    if ok.size < 10:
        return dict(point=point, ci_low=np.nan, ci_high=np.nan, se=np.nan,
                    p_two_sided=np.nan, n_valid=int(ok.size), deltas=ok)
    lo, hi = np.percentile(ok, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    # p-value hai phía kiểu bootstrap: tỉ lệ delta vượt qua 0
    frac_le0 = np.mean(ok <= 0)
    p_two = 2 * min(frac_le0, 1 - frac_le0)
    p_two = min(max(p_two, 1.0 / (ok.size + 1)), 1.0)
    return dict(point=float(point), ci_low=float(lo), ci_high=float(hi),
                se=float(np.std(ok, ddof=1)), p_two_sided=float(p_two),
                n_valid=int(ok.size), deltas=ok)


# ----------------------------------------------------------------------------
# 3. TOST — Two One-Sided Tests (equivalence)
# ----------------------------------------------------------------------------

def tost_from_bootstrap(deltas: np.ndarray, margin: float, alpha: float = 0.05) -> dict:
    """
    Kiểm định tương đương dựa trên phân phối bootstrap của hiệu.

    Quy tắc CI (tương đương TOST): kết luận TƯƠNG ĐƯƠNG nếu khoảng tin cậy
    (1-2*alpha) của delta nằm HOÀN TOÀN trong [-margin, +margin].

    margin : ngưỡng tương đương, cùng đơn vị với metric (vd 0.01 = 1pp AUROC).
    """
    d = np.asarray(deltas)
    d = d[np.isfinite(d)]
    if d.size < 10:
        return dict(equivalent=None, note="không đủ mẫu bootstrap")
    lo, hi = np.percentile(d, [100 * alpha, 100 * (1 - alpha)])   # CI 1-2a (90% khi a=.05)
    p_lower = np.mean(d <= -margin)   # H0: delta <= -margin
    p_upper = np.mean(d >= margin)    # H0: delta >= +margin
    p_tost = max(p_lower, p_upper)
    # Margin NHỎ NHẤT mà tại đó vẫn kết luận được tương đương với dữ liệu này.
    # Nếu nó lớn hơn margin bạn chọn => THIẾU POWER, không phải "có khác biệt".
    min_margin = float(max(abs(lo), abs(hi)))
    return dict(
        equivalent=bool(lo > -margin and hi < margin),
        delta_point=float(np.mean(d)),
        ci_low=float(lo), ci_high=float(hi), ci_level=1 - 2 * alpha,
        margin=float(margin), p_tost=float(p_tost),
        p_lower=float(p_lower), p_upper=float(p_upper),
        min_detectable_margin=min_margin,
        underpowered=bool(min_margin > margin and abs(np.mean(d)) < margin),
        note="")


def tost_paired(y, p_a, p_b, groups, metric_fn, margin,
                n_boot=2000, seed=0, alpha=0.05) -> dict:
    """Tiện lợi: chạy paired bootstrap rồi TOST luôn."""
    pb = paired_cluster_bootstrap(y, p_a, p_b, groups, metric_fn,
                                  n_boot=n_boot, seed=seed, alpha=alpha)
    res = tost_from_bootstrap(pb.get("deltas", np.array([])), margin, alpha=alpha)
    res.update({f"boot_{k}": v for k, v in pb.items() if k != "deltas"})
    return res


# ----------------------------------------------------------------------------
# 4. Calibration
# ----------------------------------------------------------------------------

def _bin_edges(p, n_bins, strategy):
    if strategy == "quantile":
        qs = np.linspace(0, 1, n_bins + 1)
        edges = np.unique(np.quantile(p, qs))
        if edges.size < 2:
            edges = np.array([0.0, 1.0])
        edges[0], edges[-1] = -EPS, 1.0 + EPS
        return edges
    return np.linspace(-EPS, 1.0 + EPS, n_bins + 1)


def expected_calibration_error(y, p, n_bins=15, strategy="uniform") -> float:
    y = np.asarray(y).astype(float)
    p = np.asarray(p).astype(float)
    if y.size == 0:
        return np.nan
    edges = _bin_edges(p, n_bins, strategy)
    idx = np.digitize(p, edges) - 1
    idx = np.clip(idx, 0, len(edges) - 2)
    ece = 0.0
    for b in range(len(edges) - 1):
        mask = idx == b
        if not np.any(mask):
            continue
        conf = np.mean(p[mask])
        acc = np.mean(y[mask])
        ece += (np.sum(mask) / y.size) * abs(acc - conf)
    return float(ece)


def brier_decomposition(y, p, n_bins=15, strategy="quantile") -> dict:
    """
    Murphy decomposition:  BS = Reliability - Resolution + Uncertainty
      Reliability  ↓ tốt hơn  (độ lệch calibration)
      Resolution   ↑ tốt hơn  (khả năng phân biệt)
      Uncertainty  = base rate variance, KHÔNG phụ thuộc model
    """
    y = np.asarray(y).astype(float)
    p = np.asarray(p).astype(float)
    if y.size == 0:
        return dict(brier=np.nan, reliability=np.nan, resolution=np.nan,
                    uncertainty=np.nan, residual=np.nan)
    obar = float(np.mean(y))
    unc = obar * (1 - obar)
    edges = _bin_edges(p, n_bins, strategy)
    idx = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
    rel = res = 0.0
    for b in range(len(edges) - 1):
        mask = idx == b
        nb = int(np.sum(mask))
        if nb == 0:
            continue
        fb = float(np.mean(p[mask]))
        ob = float(np.mean(y[mask]))
        rel += nb / y.size * (fb - ob) ** 2
        res += nb / y.size * (ob - obar) ** 2
    bs = float(np.mean((p - y) ** 2))
    return dict(brier=bs, reliability=float(rel), resolution=float(res),
                uncertainty=float(unc), residual=float(bs - (rel - res + unc)))


def reliability_curve(y, p, n_bins=15, strategy="quantile"):
    """Trả (conf_mean, acc_mean, counts) cho reliability diagram."""
    y = np.asarray(y).astype(float)
    p = np.asarray(p).astype(float)
    edges = _bin_edges(p, n_bins, strategy)
    idx = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
    conf, acc, cnt = [], [], []
    for b in range(len(edges) - 1):
        mask = idx == b
        if not np.any(mask):
            continue
        conf.append(float(np.mean(p[mask])))
        acc.append(float(np.mean(y[mask])))
        cnt.append(int(np.sum(mask)))
    return np.array(conf), np.array(acc), np.array(cnt)


# ----------------------------------------------------------------------------
# 5. Selective prediction
# ----------------------------------------------------------------------------

def risk_coverage(y, p) -> dict:
    """
    Đường risk-coverage với confidence = max(p, 1-p), risk = 0/1 error.
    Trả coverage, risk, AURC, và E-AURC (AURC trừ đi AURC của oracle).
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    n = y.size
    if n == 0:
        return dict(coverage=np.array([]), risk=np.array([]), aurc=np.nan, eaurc=np.nan)
    conf = np.maximum(p, 1 - p)
    pred = (p >= 0.5).astype(int)
    err = (pred != y).astype(float)
    order = np.argsort(-conf)              # tự tin nhất trước
    err_sorted = err[order]
    cum_err = np.cumsum(err_sorted)
    k = np.arange(1, n + 1)
    risk = cum_err / k
    coverage = k / n
    aurc = float(np.mean(risk))
    # oracle: mọi lỗi bị đẩy về cuối
    n_err = int(err.sum())
    oracle = np.concatenate([np.zeros(n - n_err), np.ones(n_err)])
    orisk = np.cumsum(oracle) / k
    eaurc = float(aurc - np.mean(orisk))
    return dict(coverage=coverage, risk=risk, aurc=aurc, eaurc=eaurc)


# ----------------------------------------------------------------------------
# 6. Hiệu chỉnh đa so sánh
# ----------------------------------------------------------------------------

def holm_bonferroni(pvals, alpha=0.05):
    """Trả (p_adjusted, reject) theo Holm step-down. Giữ nguyên thứ tự đầu vào."""
    p = np.asarray(pvals, dtype=float)
    valid = np.isfinite(p)
    out = np.full(p.shape, np.nan)
    rej = np.zeros(p.shape, dtype=bool)
    pv = p[valid]
    if pv.size == 0:
        return out, rej
    order = np.argsort(pv)
    m = pv.size
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pv[i]
        running = max(running, val)
        adj[i] = min(running, 1.0)
    idx = np.where(valid)[0]
    out[idx] = adj
    rej[idx] = adj < alpha
    return out, rej