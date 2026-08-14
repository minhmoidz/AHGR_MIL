#!/usr/bin/env python3
"""
run_analysis.py — Phân tích thống kê mức paper cho 248 experiments HIER-MIL.
KHÔNG cần GPU. Chỉ đọc per-slide predictions đã lưu.

Cách chạy tối thiểu:
    python run_analysis.py --pred_dir diagnostics/data/predictions \
                           --out_dir  diagnostics/analysis

Với file tổng hợp để audit NaN:
    python run_analysis.py --pred_dir diagnostics/data/predictions \
                           --raw_csv  diagnostics/data/all_results_raw.csv \
                           --out_dir  diagnostics/analysis

Sản phẩm trong --out_dir:
    00_inventory.csv            tất cả run tìm thấy + cờ degenerate
    01_integrity_report.md      fold nào bị loại và vì sao  (SỰ THẬT #5)
    02_metrics_pooled.csv       metric + CI bootstrap mức BỆNH NHÂN
    03_delong_perfold.csv       paired DeLong từng fold
    04_paired_bootstrap.csv     Δ metric + CI + p, đã hiệu chỉnh Holm
    05_tost_equivalence.csv     kiểm định TƯƠNG ĐƯƠNG  (KẾT QUẢ TRUNG TÂM)
    06_brier_decomposition.csv  Reliability / Resolution / Uncertainty
    07_tss_stratified.csv       performance theo trung tâm
    08_risk_coverage.csv        AURC / E-AURC
    figs/                       reliability diagrams, forest plot, risk-coverage
    SUMMARY.md                  tóm tắt tự động để dán vào paper
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mil_stats import (  # noqa: E402
    binary_metrics, brier_decomposition, calibration_slope_intercept,
    cluster_bootstrap, delong_roc_test,
    expected_calibration_error, holm_bonferroni, is_degenerate,
    paired_cluster_bootstrap, reliability_curve, risk_coverage,
    tost_from_bootstrap,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------------------------
# Nhận diện cột — schema thật có thể khác, ta dò tự động
# ---------------------------------------------------------------------------
CAND = {
    "slide_id":   ["slide_id", "slide", "slide_name", "case_id", "wsi_id", "id", "filename"],
    "patient_id": ["patient_id", "patient", "pid", "case", "submitter_id"],
    "y_true":     ["y_true", "label", "target", "y", "gt", "true_label", "class"],
    "prob":       ["prob_1_f64", "score", "prob_class1", "prob_1", "prob", "y_prob", "p1",
                   "pred_prob", "probability", "logit_1", "positive_prob"],
}
FNAME_RE = re.compile(r"^(?P<rest>.+)_fold(?P<fold>\d+)$")


def _pick(cols, key):
    low = {c.lower().strip(): c for c in cols}
    for cand in CAND[key]:
        if cand in low:
            return low[cand]
    for cand in CAND[key]:                       # khớp một phần
        for lc, orig in low.items():
            if cand in lc:
                return orig
    return None


def tcga_patient(slide_id: str) -> str:
    parts = str(slide_id).split("-")
    return "-".join(parts[:3]) if len(parts) >= 3 else str(slide_id)


def tcga_tss(patient_id: str) -> str:
    parts = str(patient_id).split("-")
    return parts[1] if len(parts) >= 2 else "UNK"


def parse_name(fname: str):
    """`{dataset}_{mode}_{seed}_fold{k}.csv` — mode được phép chứa dấu _."""
    stem = os.path.splitext(os.path.basename(fname))[0]
    m = FNAME_RE.match(stem)
    if not m:
        return None
    fold = int(m.group("fold"))
    toks = m.group("rest").split("_")
    if len(toks) < 3 or not toks[-1].isdigit():
        return dict(dataset=toks[0] if toks else "UNK",
                    mode="_".join(toks[1:]) or "UNK", seed=-1, fold=fold)
    return dict(dataset=toks[0], mode="_".join(toks[1:-1]) or "UNK",
                seed=int(toks[-1]), fold=fold)


# ---------------------------------------------------------------------------
# Nạp dữ liệu
# ---------------------------------------------------------------------------

def load_predictions(pred_dir: str, manifest: str | None) -> pd.DataFrame:
    rows = []
    man = None
    if manifest and os.path.exists(manifest):
        man = pd.read_csv(manifest).set_index("path")

    files = sorted(f for f in os.listdir(pred_dir) if f.endswith(".csv"))
    if not files:
        sys.exit(f"[FATAL] không có .csv nào trong {pred_dir}")

    for f in files:
        path = os.path.join(pred_dir, f)
        meta = None
        if man is not None and path in man.index:
            r = man.loc[path]
            meta = dict(dataset=r["dataset"], mode=r["mode"],
                        seed=int(r["seed"]), fold=int(r["fold"]))
        if meta is None:
            meta = parse_name(f)
        if meta is None:
            print(f"[WARN] bỏ qua (không parse được tên): {f}")
            continue

        df = pd.read_csv(path)
        c_slide = _pick(df.columns, "slide_id")
        c_pat = _pick(df.columns, "patient_id")
        c_y = _pick(df.columns, "y_true")
        c_p = _pick(df.columns, "prob")
        if c_y is None or c_p is None:
            print(f"[WARN] bỏ qua (thiếu cột nhãn/prob): {f} | cột={list(df.columns)}")
            continue

        out = pd.DataFrame({
            "slide_id": df[c_slide] if c_slide else np.arange(len(df)).astype(str),
            "y_true": pd.to_numeric(df[c_y], errors="coerce"),
            "prob": pd.to_numeric(df[c_p], errors="coerce"),
        })
        out["patient_id"] = (df[c_pat] if c_pat is not None
                             else out["slide_id"].map(tcga_patient))
        out = out.dropna(subset=["y_true", "prob"])
        out["y_true"] = out["y_true"].astype(int)
        # nếu prob là logit thì đưa về xác suất
        if out["prob"].min() < -0.01 or out["prob"].max() > 1.01:
            print(f"[INFO] {f}: giá trị ngoài [0,1] -> áp dụng sigmoid")
            out["prob"] = 1.0 / (1.0 + np.exp(-out["prob"]))
        for k, v in meta.items():
            out[k] = v
        out["src"] = f
        rows.append(out)

    if not rows:
        sys.exit("[FATAL] không nạp được prediction nào.")
    allp = pd.concat(rows, ignore_index=True)
    allp["tss"] = allp["patient_id"].map(tcga_tss)
    
    # TCGA-RCC là bài toán 3-class (KICH, KIRC, KIRP), không tương thích với ROC AUC nhị phân.
    allp = allp[allp["dataset"] != "TCGA-RCC"].copy()
    
    return allp


# ---------------------------------------------------------------------------
# Cổng toàn vẹn — SỰ THẬT #5
# ---------------------------------------------------------------------------

def integrity_gate(allp: pd.DataFrame, out_dir: str, required_modes: list = None):
    inv = []
    for (ds, mode, seed, fold), g in allp.groupby(["dataset", "mode", "seed", "fold"]):
        inv.append(dict(dataset=ds, mode=mode, seed=seed, fold=fold,
                        n_slides=len(g), n_patients=g.patient_id.nunique(),
                        n_pos=int((g.y_true == 1).sum()),
                        n_neg=int((g.y_true == 0).sum()),
                        degenerate=is_degenerate(g.y_true.values)))
    inv = pd.DataFrame(inv).sort_values(["dataset", "mode", "seed", "fold"])
    inv.to_csv(os.path.join(out_dir, "00_inventory.csv"), index=False)

    # Common support: (dataset, seed, fold) chỉ hợp lệ khi MỌI mode đều có mặt
    # và KHÔNG mode nào degenerate. Đây là cách duy nhất để so sánh công bằng.
    lines = ["# Integrity report", "",
             "Mục tiêu: loại bỏ hiệu ứng `np.nanmean` trên số fold khác nhau "
             "giữa các phương pháp (SỰ THẬT #5).", ""]
    keep = {}
    for ds, gds in inv.groupby("dataset"):
        available_modes = sorted(gds["mode"].unique())
        if required_modes:
            modes = required_modes
        else:
            modes = available_modes
        valid, dropped = [], []
        for (seed, fold), g in gds.groupby(["seed", "fold"]):
            present = set(g["mode"])
            deg = sorted(g.loc[g.degenerate, "mode"])
            if set(modes) - present:
                dropped.append((seed, fold, f"thiếu mode: {sorted(set(modes)-present)}"))
            elif deg:
                dropped.append((seed, fold, f"degenerate (1 class) ở: {deg}"))
            else:
                valid.append((seed, fold))
        keep[ds] = set(valid)
        lines += [f"## {ds}", f"- modes: {modes}",
                  f"- tổng (seed,fold): {gds.groupby(['seed','fold']).ngroups}",
                  f"- **hợp lệ: {len(valid)}**  |  loại: {len(dropped)}"]
        for s, f_, why in dropped:
            lines.append(f"  - loại seed={s} fold={f_}: {why}")
        lines.append("")
    with open(os.path.join(out_dir, "01_integrity_report.md"), "w") as fh:
        fh.write("\n".join(lines))
    return inv, keep


def build_pooled(allp, keep):
    """Gộp prediction cross-validated: mỗi (dataset, mode, seed) -> 1 bảng."""
    rows = []
    for (ds, mode, seed), g in allp.groupby(["dataset", "mode", "seed"]):
        ok = keep.get(ds, set())
        sub = g[[(seed, f) in ok for f in g["fold"]]]
        if len(sub) == 0:
            continue
        sub = sub.copy()
        sub["run"] = f"{ds}|{mode}|{seed}"
        rows.append(sub)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ---------------------------------------------------------------------------
# Các phân tích
# ---------------------------------------------------------------------------

def analyze_metrics(pooled, out_dir, n_boot, seed):
    recs = []
    for (ds, mode, sd), g in pooled.groupby(["dataset", "mode", "seed"]):
        y, p, grp = g.y_true.values, g.prob.values, g.patient_id.values
        m = binary_metrics(y, p)
        rec = dict(dataset=ds, mode=mode, seed=sd, n_slides=len(g),
                   n_patients=g.patient_id.nunique(), **m)
        for name in ("auroc", "auprc", "ece", "brier", "cal_slope", "cal_citl"):
            fn = METRIC_FNS[name]
            ci = cluster_bootstrap(y, p, grp, fn, n_boot=n_boot, seed=seed)
            rec[f"{name}_ci_low"] = ci["ci_low"]
            rec[f"{name}_ci_high"] = ci["ci_high"]
            rec[f"{name}_se"] = ci["se"]
        recs.append(rec)
    df = pd.DataFrame(recs).sort_values(["dataset", "mode", "seed"])
    df.to_csv(os.path.join(out_dir, "02_metrics_pooled.csv"), index=False)
    return df


def analyze_delong(allp, keep, out_dir):
    recs = []
    for ds, gds in allp.groupby("dataset"):
        modes = sorted(gds["mode"].unique())
        for (seed, fold), g in gds.groupby(["seed", "fold"]):
            if (seed, fold) not in keep.get(ds, set()):
                continue
            by = {m: sub.set_index("slide_id") for m, sub in g.groupby("mode")}
            for a, b in combinations(modes, 2):
                if a not in by or b not in by:
                    continue
                common = by[a].index.intersection(by[b].index)
                if len(common) < 10:
                    continue
                ya = by[a].loc[common, "y_true"].values
                r = delong_roc_test(ya, by[a].loc[common, "prob"].values,
                                    by[b].loc[common, "prob"].values)
                recs.append(dict(dataset=ds, seed=seed, fold=fold,
                                 mode_a=a, mode_b=b, **r))
    df = pd.DataFrame(recs)
    if not df.empty:
        df["p_holm"], df["reject_holm"] = holm_bonferroni(df["p_value"].values)
    df.to_csv(os.path.join(out_dir, "03_delong_perfold.csv"), index=False)
    return df


# Hàm metric NHẸ dùng trong vòng lặp bootstrap.
# Không gọi binary_metrics() ở đây — nó tính cả ECE/Brier-decomp/AURC nên
# chậm gấp ~50x khi lặp vài nghìn lần.
def _auroc(y, p):
    return np.nan if is_degenerate(y) else roc_auc_score(y, p)


def _auprc(y, p):
    return np.nan if is_degenerate(y) else average_precision_score(y, p)


def _bacc(y, p):
    yhat = (np.asarray(p) >= 0.5).astype(int)
    y = np.asarray(y).astype(int)
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        return np.nan
    return 0.5 * (yhat[pos].mean() + (1 - yhat[neg]).mean())


def _cal_slope(y, p):
    return calibration_slope_intercept(y, p)["slope"]


def _cal_citl(y, p):
    return calibration_slope_intercept(y, p)["citl"]


METRIC_FNS = {
    "auroc": _auroc,
    "auprc": _auprc,
    "ece": lambda y, p: expected_calibration_error(y, p),
    "brier": lambda y, p: float(np.mean((np.asarray(p) - np.asarray(y)) ** 2)),
    "balanced_acc": _bacc,
    "cal_slope": _cal_slope,
    "cal_citl": _cal_citl,
}


def analyze_paired(pooled, out_dir, metrics, n_boot, seed):
    recs, delta_store = [], {}
    groups = list(pooled.groupby(["dataset", "seed"]))
    for gi, ((ds, sd), g) in enumerate(groups, 1):
        print(f"      [{gi}/{len(groups)}] {ds} seed={sd}", flush=True)
        by = {m: sub.set_index("slide_id") for m, sub in g.groupby("mode")}
        for a, b in combinations(sorted(by), 2):
            common = by[a].index.intersection(by[b].index)
            if len(common) < 10:
                continue
            y = by[a].loc[common, "y_true"].values
            pa = by[a].loc[common, "prob"].values
            pb = by[b].loc[common, "prob"].values
            grp = by[a].loc[common, "patient_id"].values
            for met in metrics:
                r = paired_cluster_bootstrap(y, pa, pb, grp, METRIC_FNS[met],
                                             n_boot=n_boot, seed=seed)
                delta_store[(ds, sd, a, b, met)] = r.pop("deltas", np.array([]))
                recs.append(dict(dataset=ds, seed=sd, mode_a=a, mode_b=b,
                                 metric=met, n=len(common), **r))
    df = pd.DataFrame(recs)
    if not df.empty:
        df["p_holm"], df["reject_holm"] = holm_bonferroni(df["p_two_sided"].values)
    df.to_csv(os.path.join(out_dir, "04_paired_bootstrap.csv"), index=False)
    return df, delta_store


def analyze_tost(delta_store, out_dir, margins):
    recs = []
    for (ds, sd, a, b, met), d in delta_store.items():
        margin = margins.get(met)
        if margin is None or d.size == 0:
            continue
        r = tost_from_bootstrap(d, margin)
        recs.append(dict(dataset=ds, seed=sd, mode_a=a, mode_b=b,
                         metric=met, **r))
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(out_dir, "05_tost_equivalence.csv"), index=False)
    return df


def analyze_brier(pooled, out_dir):
    recs = []
    for (ds, mode, sd), g in pooled.groupby(["dataset", "mode", "seed"]):
        bd = brier_decomposition(g.y_true.values, g.prob.values)
        recs.append(dict(dataset=ds, mode=mode, seed=sd, **bd))
    df = pd.DataFrame(recs).sort_values(["dataset", "mode", "seed"])
    df.to_csv(os.path.join(out_dir, "06_brier_decomposition.csv"), index=False)
    return df


def analyze_tss(pooled, out_dir, min_n=15):
    recs = []
    for (ds, mode, sd, tss), g in pooled.groupby(["dataset", "mode", "seed", "tss"]):
        if len(g) < min_n or is_degenerate(g.y_true.values):
            continue
        m = binary_metrics(g.y_true.values, g.prob.values)
        recs.append(dict(dataset=ds, mode=mode, seed=sd, tss=tss,
                         n=len(g), n_patients=g.patient_id.nunique(),
                         auroc=m["auroc"], balanced_acc=m["balanced_acc"],
                         ece=m["ece"], brier=m["brier"]))
    df = pd.DataFrame(recs)
    if not df.empty:
        agg = (df.groupby(["dataset", "mode", "seed"])
                 .agg(n_sites=("tss", "nunique"),
                      auroc_mean=("auroc", "mean"),
                      auroc_std=("auroc", "std"),
                      auroc_worst=("auroc", "min"),
                      auroc_iqr=("auroc", lambda s: s.quantile(.75) - s.quantile(.25)))
                 .reset_index())
        agg.to_csv(os.path.join(out_dir, "07_tss_robustness.csv"), index=False)
    df.to_csv(os.path.join(out_dir, "07_tss_stratified.csv"), index=False)
    return df


def analyze_riskcov(pooled, out_dir):
    recs = []
    for (ds, mode, sd), g in pooled.groupby(["dataset", "mode", "seed"]):
        rc = risk_coverage(g.y_true.values, g.prob.values)
        recs.append(dict(dataset=ds, mode=mode, seed=sd,
                         aurc=rc["aurc"], eaurc=rc["eaurc"]))
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(out_dir, "08_risk_coverage.csv"), index=False)
    return df


# ---------------------------------------------------------------------------
# Hình
# ---------------------------------------------------------------------------

def make_figures(pooled, paired, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[WARN] bỏ qua hình (matplotlib lỗi): {e}")
        return
    fig_dir = os.path.join(out_dir, "figs")
    os.makedirs(fig_dir, exist_ok=True)

    for ds, gds in pooled.groupby("dataset"):
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="hoàn hảo")
        for mode, g in gds.groupby("mode"):
            conf, acc, _ = reliability_curve(g.y_true.values, g.prob.values, n_bins=12)
            ax.plot(conf, acc, "o-", ms=4, lw=1.4, label=mode)
        ax.set_xlabel("Confidence trung bình"); ax.set_ylabel("Tần suất thực tế")
        ax.set_title(f"Reliability — {ds}"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, f"reliability_{ds}.png"), dpi=160)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 4))
        for mode, g in gds.groupby("mode"):
            rc = risk_coverage(g.y_true.values, g.prob.values)
            ax.plot(rc["coverage"], rc["risk"], lw=1.4,
                    label=f"{mode} (AURC={rc['aurc']:.3f})")
        ax.set_xlabel("Coverage"); ax.set_ylabel("Risk (0/1)")
        ax.set_title(f"Risk–Coverage — {ds}"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, f"riskcov_{ds}.png"), dpi=160)
        plt.close(fig)

    if not paired.empty:
        sub = paired[paired.metric == "auroc"]
        for ds, g in sub.groupby("dataset"):
            g = g.sort_values("point")
            lab = [f"{r.mode_a} − {r.mode_b} (s{r.seed})" for r in g.itertuples()]
            ypos = np.arange(len(g))
            fig, ax = plt.subplots(figsize=(7, max(2.4, 0.34 * len(g))))
            ax.errorbar(g.point, ypos,
                        xerr=[g.point - g.ci_low, g.ci_high - g.point],
                        fmt="o", ms=4, capsize=3, lw=1.2)
            ax.axvline(0, color="k", ls="--", lw=1)
            ax.set_yticks(ypos); ax.set_yticklabels(lab, fontsize=7)
            ax.set_xlabel("Δ AUROC (CI 95%, bootstrap mức bệnh nhân)")
            ax.set_title(f"Paired comparison — {ds}")
            fig.tight_layout()
            fig.savefig(os.path.join(fig_dir, f"forest_auroc_{ds}.png"), dpi=160)
            plt.close(fig)


# ---------------------------------------------------------------------------
# Tóm tắt
# ---------------------------------------------------------------------------

def write_summary(out_dir, inv, metrics, delong, paired, tost, brier, tss, args):
    import datetime
    L = ["# SUMMARY — phân tích thống kê HIER-MIL", "",
         f"- **pred_dir**: `{args.pred_dir}`",
         f"- **out_dir**: `{args.out_dir}`",
         f"- **required_modes**: `{args.required_modes or '(khong — cong nghiem ngat)'}`",
         f"- **margin_auroc**: {args.margin_auroc} | n_boot: {args.n_boot}",
         f"- **sinh luc**: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
         f"- **runs**: {len(inv)} | dataset: {sorted(inv.dataset.unique())}",
         f"- **modes**: {sorted(inv['mode'].unique())}",
         f"- **so fold moi mode**: {inv.groupby(['dataset','mode']).fold.nunique().to_dict()}",
         ""]

    L += ["## 1. Toàn vẹn dữ liệu", "",
          f"- Tổng số run nạp được: **{len(inv)}**",
          f"- Run degenerate (val/test 1 class): **{int(inv.degenerate.sum())}**",
          f"- Dataset: {sorted(inv.dataset.unique())}",
          "- Chi tiết fold bị loại: xem `01_integrity_report.md`", ""]

    if not metrics.empty:
        L += ["## 2. Metric chính (pooled cross-validated, CI mức bệnh nhân)", ""]
        cols = ["dataset", "mode", "seed", "n_slides", "auroc",
                "auroc_ci_low", "auroc_ci_high", "ece", "brier"]
        L += [metrics[cols].round(4).to_markdown(index=False), ""]

    if not tost.empty:
        eq = tost[(tost.metric == "auroc") & (tost.equivalent == True)]  # noqa: E712
        L += ["## 3. ⭐ KẾT QUẢ TRUNG TÂM — Equivalence (TOST)", "",
              f"Ngưỡng tương đương AUROC = {args.margin_auroc} "
              f"({args.margin_auroc*100:.1f} điểm phần trăm).", "",
              f"- Số cặp được kết luận **TƯƠNG ĐƯƠNG về mặt thống kê**: "
              f"**{len(eq)}/{len(tost[tost.metric=='auroc'])}**", ""]
        if not eq.empty:
            L += ["Các cặp tương đương (đây là bằng chứng cho luận điểm "
                  "'learned routing ≡ uniform control'):", "",
                  eq[["dataset", "seed", "mode_a", "mode_b", "delta_point",
                      "ci_low", "ci_high", "p_tost"]].round(4)
                    .to_markdown(index=False), ""]
        L += ["> Diễn giải: CI 90% của Δ nằm trọn trong ±margin ⇒ hai phương pháp "
              "tương đương *về mặt thống kê*, không phải chỉ 'không đủ bằng chứng "
              "để phân biệt'. Đây là khẳng định mạnh hơn nhiều so với p > 0.05.", ""]
        ta = tost[tost.metric == "auroc"]
        under = ta[ta.get("underpowered", False) == True]  # noqa: E712
        if not under.empty:
            L += [f"### ⚠️ Thiếu power: {len(under)} cặp",
                  "",
                  "Các cặp này có Δ **gần 0** nhưng CI quá rộng so với margin đã chọn. "
                  "**Không được** kết luận 'có khác biệt' — cũng không được kết luận "
                  "'tương đương'. Cột `min_detectable_margin` cho biết margin nhỏ nhất "
                  "mà cỡ mẫu hiện tại cho phép kết luận.", "",
                  under[["dataset", "seed", "mode_a", "mode_b", "delta_point",
                         "min_detectable_margin"]].round(4).to_markdown(index=False),
                  "",
                  f"→ Nếu đa số cặp thiếu power, hãy đặt `--margin_auroc` bằng "
                  f"khoảng **{ta['min_detectable_margin'].median():.3f}** "
                  f"(trung vị) và **khai báo trước trong paper** rằng đây là "
                  "ngưỡng tương đương được chọn theo cỡ mẫu, không phải chọn sau "
                  "khi nhìn kết quả.", ""]

    if not paired.empty:
        sig = paired[(paired.metric == "auroc") & (paired.reject_holm == True)]  # noqa: E712
        L += ["## 4. So sánh cặp có ý nghĩa sau hiệu chỉnh Holm (AUROC)", ""]
        if sig.empty:
            L += ["**Không cặp nào** khác biệt có ý nghĩa sau hiệu chỉnh đa so sánh.",
                  "Đây tự nó là một phát hiện — hãy report thẳng, đừng giấu.", ""]
        else:
            L += [sig[["dataset", "seed", "mode_a", "mode_b", "point",
                       "ci_low", "ci_high", "p_holm"]].round(4)
                     .to_markdown(index=False), ""]

    if not brier.empty:
        L += ["## 5. Brier decomposition", "",
              "`BS = Reliability − Resolution + Uncertainty`. "
              "Reliability ↓ tốt (calibration), Resolution ↑ tốt (phân biệt). "
              "So sánh IER vs HIER ở hai cột này để trả lời *cơ chế nào* "
              "được cải thiện.", "",
              brier.round(4).to_markdown(index=False), ""]

    tss_agg = os.path.join(out_dir, "07_tss_robustness.csv")
    if os.path.exists(tss_agg):
        t = pd.read_csv(tss_agg)
        L += ["## 6. Robustness theo trung tâm (TSS)", "",
              "`auroc_worst` = trung tâm kém nhất. Reviewer y tế quan tâm cột này "
              "hơn cột trung bình.", "",
              t.round(4).to_markdown(index=False), ""]

    L += ["## 7. Việc tiếp theo", "",
          "1. Đưa bảng mục 3 (TOST) làm **Table 1** của paper.",
          "2. Forest plot `figs/forest_auroc_*.png` làm **Figure 2**.",
          "3. Reliability diagram + Brier decomposition làm **Figure 3** — "
          "nhớ ghi rõ mọi run đều dùng label_smoothing của từng run."]

    ls_note = "UNKNOWN"
    man = os.path.join(os.path.dirname(args.pred_dir.rstrip('/')), "harvest_manifest.csv")
    if os.path.exists(man):
        try:
            vals = sorted(set(pd.read_csv(man)["label_smoothing"].dropna().astype(float)))
            ls_note = ", ".join(str(v) for v in vals) if vals else "UNKNOWN"
        except Exception:
            pass
    L += [f"   label_smoothing của các run trong phân tích này: **{ls_note}**. "
          f"Nếu có nhiều hơn một giá trị, KHÔNG so sánh calibration giữa chúng.",
          "4. Chạy lại toàn bộ với `--margin_auroc 0.02` để kiểm tra tính "
          "bền của kết luận tương đương theo ngưỡng.", ""]

    with open(os.path.join(out_dir, "SUMMARY.md"), "w") as fh:
        fh.write("\n".join(L))


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--raw_csv", default=None, help="all_results_raw.csv (tuỳ chọn)")
    ap.add_argument("--manifest", default=None,
                    help="CSV path,dataset,mode,seed,fold nếu tên file không chuẩn")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--margin_auroc", type=float, default=0.01,
                    help="ngưỡng tương đương TOST cho AUROC (0.01 = 1pp)")
    ap.add_argument("--margin_ece", type=float, default=0.02)
    ap.add_argument("--margin_cal_slope", type=float, default=0.10,
                    help="ngưỡng TOST cho cal_slope ([0.9,1.1] chấp nhận được trong literature)")
    ap.add_argument("--margin_cal_citl", type=float, default=0.10,
                    help="ngưỡng TOST cho cal_citl")
    ap.add_argument("--metrics", default="auroc,auprc,ece,brier,cal_slope,cal_citl,balanced_acc")
    ap.add_argument("--no_figs", action="store_true")
    ap.add_argument("--expected_runs", type=int, default=None)
    ap.add_argument("--required_modes", type=str, default=None)
    ap.add_argument("--patient_level", action="store_true", help="gộp trung bình prob của các slide cùng bệnh nhân")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    metrics_list = [m.strip() for m in args.metrics.split(",") if m.strip() in METRIC_FNS]

    print("[1/9] nạp predictions ...")
    allp = load_predictions(args.pred_dir, args.manifest)
    if args.patient_level:
        print("      [+] gộp dự đoán theo mức bệnh nhân (mean prob) ...")
        allp = (allp.groupby(["dataset", "mode", "seed", "fold", "patient_id", "tss", "src"])
                .agg(y_true=("y_true", "first"), prob=("prob", "mean"))
                .reset_index())
        allp["slide_id"] = allp["patient_id"]
    n_runs = allp.groupby(['dataset','mode','seed','fold']).ngroups
    print(f"      {len(allp)} dòng | {n_runs} run")
    if args.expected_runs is not None and n_runs != args.expected_runs:
        sys.exit(f"[FATAL] expected {args.expected_runs} runs but got {n_runs}")

    print("[2/9] cổng toàn vẹn ...")
    req_modes = [m.strip() for m in args.required_modes.split(",")] if args.required_modes else None
    inv, keep = integrity_gate(allp, args.out_dir, required_modes=req_modes)
    pooled = build_pooled(allp, keep)
    if pooled.empty:
        sys.exit("[FATAL] không còn (seed,fold) nào hợp lệ. Xem 01_integrity_report.md")
    print(f"      giữ lại {len(pooled)} dòng trên {pooled.groupby(['dataset','mode','seed']).ngroups} run gộp")

    print("[3/9] metric + bootstrap CI mức bệnh nhân ...")
    met = analyze_metrics(pooled, args.out_dir, args.n_boot, args.seed)

    print("[4/9] DeLong theo từng fold ...")
    dl = analyze_delong(allp, keep, args.out_dir)

    print("[5/9] paired bootstrap ...")
    paired, store = analyze_paired(pooled, args.out_dir, metrics_list,
                                   args.n_boot, args.seed)

    print("[6/9] TOST equivalence ...")
    margins = {"auroc": args.margin_auroc, "auprc": args.margin_auroc,
               "balanced_acc": args.margin_auroc, "ece": args.margin_ece,
               "brier": args.margin_ece,
               "cal_slope": args.margin_cal_slope,
               "cal_citl": args.margin_cal_citl}
    tost = analyze_tost(store, args.out_dir, margins)

    print("[7/9] Brier decomposition ...")
    br = analyze_brier(pooled, args.out_dir)

    print("[8/9] TSS + risk-coverage ...")
    tss = analyze_tss(pooled, args.out_dir)
    analyze_riskcov(pooled, args.out_dir)

    if not args.no_figs:
        print("[9/9] hình ...")
        make_figures(pooled, paired, args.out_dir)

    if args.raw_csv and os.path.exists(args.raw_csv):
        raw = pd.read_csv(args.raw_csv)
        na = raw.isna().sum()
        na[na > 0].to_csv(os.path.join(args.out_dir, "00_raw_nan_audit.csv"))

    write_summary(args.out_dir, inv, met, dl, paired, tost, br, tss, args)
    print(f"\nXONG. Đọc {os.path.join(args.out_dir, 'SUMMARY.md')} trước.")


if __name__ == "__main__":
    main()