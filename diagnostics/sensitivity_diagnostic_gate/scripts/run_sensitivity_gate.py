#!/usr/bin/env python3
"""
run_sensitivity_gate.py — SENSITIVITY DIAGNOSTIC GATE for HIER-MIL (TCGA-Lung).

TRAINING-DATA ONLY. Outer-test predictions are NEVER loaded (Q14: NO).

Pipeline per slide (canonical forward, reused from the numeric lock):
  stored int64 coords -> CanonicalGrouping(10, random_state=0) -> IERPatch(trained, enabled)
  -> basedmodel(fg, first=True) -> H [1,10,512] -> AHGRModule -> h_prime, w, entropy
  -> CSS memory -> super_token_model.stoken_forward -> classifymodel -> logits (z0, z1)

Primary object (label-free decision sensitivity, C-FROZEN):
  m_pred = z_1 - z_0
  c_g    = m_pred(full) - m_pred(H' without group g)   [group removed from h_prime, weights FROZEN]
  d_g    = m_true(full) - m_true(without g)            [label-conditioned, for Gate -1]
  Identity: d_g == s_y * c_g, s_y = +1 (y=1), -1 (y=0)  [machine precision, f64]

Stage 1 (ALL outer-train slides, per fold):
  decomposition_check.csv, sensitivity_heterogeneity.csv, classwise_sensitivity_alignment.csv,
  sensitivity_correlation_eligibility.csv, per-slide cache (H, w, entropy, c_g).

Stage 2 (inner-VALIDATION slides only):
  Selection arms A=RANDOM-k(20 reps), B=ENTROPY-k, C=AHGR-WEIGHT-k, D=ABS-SENSITIVITY-k,
  E=LOW-SENSITIVITY-k for k=1..10 on h_prime (frozen weights).
  Fidelity (margin MAE/RMSE, Spearman subset-vs-full, flip rate, prob MAE f64) + classification
  endpoints (slide AUROC; patient AUROC/AUPRC/ACC/Brier/NLL). -> selection_fidelity_by_k.csv,
  selection_performance_by_k.csv, random_k_distribution.csv.

Random-k seeds: deterministic hash(fold, slide_id, k, rep), rep in 0..19.

No selector/training is performed (training_performed=false, selector_training_performed=false).
"""
from __future__ import annotations
import os, sys, json, hashlib, time
import numpy as np, pandas as pd, h5py, torch

_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
_GATE = os.path.dirname(_SCRIPTS)
_REPO = os.path.abspath(os.path.join(_GATE, "..", ".."))
sys.path[:0] = [
    os.path.join(_REPO, "Meta_Ours"),
    os.path.join(_SCRIPTS, "..", "..", "scripts"),           # diagnostics/scripts (dump_logits)
    os.path.join(_REPO, "MambaMIL", "MambaMIL"),
    os.path.join(_REPO, "GMMamba", "GMMamba"),
    os.path.join(_REPO, "diagnostics"),
    os.path.join(_SCRIPTS),
]
os.environ.setdefault("MAMBA_BACKEND", "native")

from Meta_Ours.utils.canonical_grouping import CanonicalGrouping
from Meta_Ours.utils.createmode import create_model
from Meta_Ours.models.AHGR_module import AHGRModule
from Meta_Ours.models.IER_patch import IERPatch
from dump_logits import load_config_and_args, ArgsWrapper

OUT = _GATE
SPLITS = os.path.join(_REPO, "splits", "canonical", "TCGA-Lung")
FEAT = os.path.join(_REPO, "data", "TCGA-Lung", "all_features")
RESULTS = os.path.join(_REPO, "results", "canonical", "TCGA-Lung")
CACHE = os.path.join(OUT, "cache")
os.makedirs(CACHE, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_fold_modules(fold, device):
    out_dir = os.path.join(RESULTS, f"hier_seed42_fold{fold}")
    args = load_config_and_args(out_dir)
    feature_dim = int(args.feature_dim)
    ckpt = torch.load(os.path.join(out_dir, "best_model.pth"), map_location=device, weights_only=False)
    basedmodel, classifymodel, memory, super_token_model = create_model(
        ArgsWrapper(
            in_chans=feature_dim, embed_dim=512, num_subbags=int(args.num_subbags),
            mask_ratio=float(args.mask_ratio), n_classes=int(args.n_classes),
            num_layers=1, mambamil_layer=1, mambamil_type="BiMamba", drop_out=0.25,
            epoch=int(args.epoch), seed=int(args.seed), save_dir=args.output_dir,
            attn="normal", h5=args.feature_dir,
            csv=getattr(args, "split_csv", None) or getattr(args, "csv", None),
            flod=str(fold), arch=args.dataset, cls=True, num_msg=1, ape=True,
            patch_aux_gamma=float(getattr(args, "patch_aux_gamma", 0.0)),
            group_aux_gamma=float(getattr(args, "group_aux_gamma", 0.0)),
            aux_warmup_epochs=int(getattr(args, "aux_warmup_epochs", 0)),
            entropy_reg_weight=float(getattr(args, "entropy_reg_weight", 0.0)),
            reweight_temperature=float(getattr(args, "group_tau", 1.0)),
            use_grace=bool(getattr(args, "use_grace", False)),
            grace_mode=getattr(args, "grace_mode", ""),
            grace_lambda_unc=float(getattr(args, "grace_lambda_unc", 0.0)),
            grace_tau=float(getattr(args, "grace_tau", 1.0)),
            grace_warmup_epochs=int(getattr(args, "grace_warmup_epochs", 0)),
            grace_alpha_floor=float(getattr(args, "grace_alpha_floor", 0.0)),
            grace_base_ce_weight=float(getattr(args, "grace_base_ce_weight", 1.0)),
            grace_control=getattr(args, "grace_control", ""),
            grace_routing=getattr(args, "grace_routing", ""),
            grace_beta=float(getattr(args, "grace_beta", 0.0)),
            grace_beta_ramp_epochs=int(getattr(args, "grace_beta_ramp_epochs", 0)),
            grace_eps=float(getattr(args, "grace_eps", 0.0)),
            grace_log_diagnostics=bool(getattr(args, "grace_log_diagnostics", False)),
            grace_export_group_diagnostics=bool(getattr(args, "grace_export_group_diagnostics", False)),
            reweight_alpha=float(getattr(args, "reweight_alpha", 1.0)),
            reweight_beta=float(getattr(args, "reweight_beta", 0.0)),
        ),
        device=device,
    )
    basedmodel.load_state_dict(ckpt["basedmodel"], strict=False)
    classifymodel.load_state_dict(ckpt["classifymodel"], strict=False)
    super_token_model.load_state_dict(ckpt["super_token_model"], strict=False)
    ahgr = AHGRModule(embed_dim=512, n_classes=int(args.n_classes), alpha=float(args.group_alpha),
                      beta=float(args.group_beta), w_min=float(args.group_w_min), w_max=float(args.group_w_max),
                      temperature=float(args.group_tau), entropy_mode=args.group_entropy_mode,
                      enabled=bool(args.use_ahgr), use_random_routing=bool(getattr(args, "use_random_routing", False)),
                      identity_mode=bool(getattr(args, "ahgr_identity", False))).to(device)
    if "ahgr_module" in ckpt:
        ahgr.load_state_dict(ckpt["ahgr_module"], strict=False)
    ier = IERPatch(in_dim=feature_dim, n_classes=int(args.n_classes), alpha=float(args.patch_alpha),
                   temperature=float(getattr(args, "patch_tau", 2.0)), entropy_mode=args.patch_entropy_mode,
                   w_min=float(args.patch_w_min), w_max=float(args.patch_w_max),
                   enabled=bool(args.use_ier_patch), use_random_routing=bool(getattr(args, "use_random_routing", False))).to(device)
    if "ier_patch_module" in ckpt:
        ier.load_state_dict(ckpt["ier_patch_module"], strict=False)
    for m in (basedmodel, classifymodel, super_token_model, ahgr, ier):
        m.eval()
    return basedmodel, classifymodel, super_token_model, memory, ahgr, ier


def compute_H(feats_t, coords_raw, basedmodel, ier, device):
    cg = CanonicalGrouping(groups_num=10, random_state=0)
    fgs, _, _ = cg.group_wsi(feats_t, coords_raw)
    emb = []
    with torch.no_grad():
        for fg in fgs:
            fg = fg.to(device)
            if ier.enabled:
                fg = ier(fg, return_aux=False)
            emb.append(basedmodel(fg, first=True))
    return torch.cat(emb, dim=1)


def run_css(h_prime, super_token_model, classifymodel, memory, device):
    memory.clear_memory()
    for i in range(h_prime.shape[1]):
        memory.msg_states.append(h_prime[:, i:i+1, :])
    x = torch.stack(memory.msg_states, dim=1).view(1, -1, 1, 512)
    sf = super_token_model.stoken_forward(x)
    logits = classifymodel(sf)["logits"].detach().cpu().flatten()  # [2]
    memory.clear_memory()
    return logits


def f64_pair(logits):
    l0, l1 = float(logits[0]), float(logits[1])
    z = torch.tensor([l0, l1], dtype=torch.float64)
    m_pred = float(z[1] - z[0])
    p1 = float(torch.softmax(z, dim=0)[1])
    return m_pred, p1


def m_true_for(m_pred, label):
    return m_pred if label == 1 else -m_pred


def load_slide(sid):
    with h5py.File(os.path.join(FEAT, f"{sid}.h5"), "r") as f:
        feats = f["features"][:]; coords = f["coords"][:]
    feats_t = torch.from_numpy(feats).float()
    if feats_t.dim() == 2:
        feats_t = feats_t.unsqueeze(0)
    return feats_t, coords


def seed_for(fold, sid, k, rep):
    h = hashlib.md5(f"{fold}|{sid}|{k}|{rep}".encode()).hexdigest()
    return int(h[:8], 16)


def random_k_groups(fold, sid, k, rep, G=10):
    rng = np.random.default_rng(seed_for(fold, sid, k, rep))
    return np.sort(rng.choice(G, size=k, replace=False)).tolist()


def slide_stage1(fold, sid, pat, label, modules, device, is_inner_val):
    basedmodel, classifymodel, super_token_model, memory, ahgr, ier = modules
    feats_t, coords_raw = load_slide(sid)
    H = compute_H(feats_t, coords_raw, basedmodel, ier, device)
    with torch.no_grad():
        h_prime, aux = ahgr(H, return_aux=True)
    w = aux["weight"].squeeze(0).cpu().numpy()          # [10]
    ent = aux["entropy"].squeeze(0).cpu().numpy()       # [10]
    Hp = h_prime.squeeze(0).cpu().numpy()               # [10,512]

    with torch.no_grad():
        logits_full = run_css(h_prime, super_token_model, classifymodel, memory, device)
    m_pred_full, p1_full = f64_pair(logits_full)
    m_true_full = m_true_for(m_pred_full, label)

    c_g, d_g, abs_err = [], [], []
    for g in range(10):
        rem = [i for i in range(10) if i != g]
        sub = h_prime[:, rem, :]
        with torch.no_grad():
            logits_wo = run_css(sub, super_token_model, classifymodel, memory, device)
        m_pred_wo, p1_wo = f64_pair(logits_wo)
        m_true_wo = m_true_for(m_pred_wo, label)
        c = m_pred_full - m_pred_wo
        d = m_true_full - m_true_wo
        s_y = 1.0 if label == 1 else -1.0
        c_g.append(c); d_g.append(d); abs_err.append(abs(d - s_y * c))
    c_g = np.array(c_g); d_g = np.array(d_g); abs_err = np.array(abs_err)

    rec = dict(outer_fold=fold, slide_id=sid, patient_id=pat, label=label,
               m_pred_full=m_pred_full, p1_full=p1_full,
               m_true_full=m_true_full,
               w_mean=float(w.mean()), w_std=float(w.std()), w_min=float(w.min()), w_max=float(w.max()),
               entropy_mean=float(ent.mean()), entropy_std=float(ent.std()))
    for g in range(10):
        rec[f"w_g{g}"] = float(w[g]); rec[f"ent_g{g}"] = float(ent[g])
        rec[f"c_g{g}"] = float(c_g[g]); rec[f"d_g{g}"] = float(d_g[g])
        rec[f"abs_c_g{g}"] = float(abs(c_g[g]))
    return rec, dict(Hp=Hp, w=w, ent=ent, c_g=c_g, m_pred_full=m_pred_full, p1_full=p1_full)


def _spearman(a, b):
    from scipy.stats import spearmanr
    if len(np.unique(a)) < 2 or len(np.unique(b)) < 2:
        return np.nan
    return float(spearmanr(a, b).statistic)


def selection_metrics(m_sub_all, p1_sub_all, labels, patients):
    m = np.array(m_sub_all, dtype=float)
    p = np.array(p1_sub_all, dtype=float)
    lab = np.array(labels, dtype=int)
    from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, log_loss
    # fidelity vs full (computed later in caller for speed), here just slide/patient metrics
    slide_auroc = roc_auc_score(lab, m)
    df = pd.DataFrame({"patient": patients, "label": lab, "p1": p})
    pg = df.groupby("patient").agg(label=("label", "first"), p1=("p1", "mean"))
    pat_auroc = roc_auc_score(pg.label, pg.p1)
    pat_auprc = average_precision_score(pg.label, pg.p1)
    pat_acc = accuracy_score(pg.label, (pg.p1 >= 0.5).astype(int))
    pat_brier = float(np.mean((pg.p1 - pg.label) ** 2))
    eps = 1e-15
    pc = np.clip(pg.p1, eps, 1 - eps)
    pat_nll = float(log_loss(pg.label, pc))
    return dict(slide_auroc=slide_auroc, patient_auroc=pat_auroc, patient_auprc=pat_auprc,
                patient_acc=pat_acc, patient_brier=pat_brier, patient_nll=pat_nll)


def _strict_inner_role(role, fold, patient):
    """Strict (fold, patient) -> inner_role lookup. Raises on missing.

    R1: replaced the old `role.get((fold, patient), "TRAIN")` fallback, which
    silently defaulted any unknown patient to inner TRAIN. A missing mapping is
    now a hard error; no fallback role is ever returned.
    """
    key = (fold, patient)
    try:
        return role[key]
    except KeyError:
        raise KeyError(
            f"[sg] missing inner-split role for (fold={fold}, patient={patient}); "
            "no fallback allowed (R1)"
        ) from None


def main():
    t_start = time.time()
    print(f"[sg] device={DEV} out={OUT}", flush=True)
    active_manifest = os.path.join(OUT, "inner_split_manifest.csv")
    if not os.path.exists(active_manifest):
        raise SystemExit(
            "[sg] R1: active inner_split_manifest.csv does not exist. The "
            "contaminated inner split was retired (R1). The sensitivity gate "
            "must fail closed until R5 supplies a scientifically compatible "
            "inner split + checkpoint pair. Archived evidence: "
            "diagnostics/sensitivity_diagnostic_gate/archive/"
            "INVALID_inner_split_manifest_pre_R1.csv"
        )
    man = pd.read_csv(active_manifest)
    role = {(r.outer_fold, str(r.patient_id)): r.inner_role for r in man.itertuples()}

    deco_rows, het_rows, elig_rows = [], [], []
    val_cache = {}   # (fold, slide_id) -> dict for stage 2
    all_full = []    # all outer-train full predictions (for reference; outer-train only)

    for fold in range(5):
        print(f"\n[fold {fold}] loading modules...", flush=True)
        modules = load_fold_modules(fold, DEV)
        df = pd.read_csv(os.path.join(SPLITS, f"fold_{fold}.csv"))
        ot = df[df["split"].isin(["train", "val"])].reset_index(drop=True)
        print(f"  outer-train slides for fold {fold}: {len(ot)}", flush=True)
        for _i, r in ot.iterrows():
            sid, pat, label = r["slide_id"], str(r["patient_id"]), int(r["label"])
            inner_role = _strict_inner_role(role, fold, pat)
            is_val = inner_role == "VALIDATION"
            rec, cache = slide_stage1(fold, sid, pat, label, modules, DEV, is_val)
            all_full.append(dict(outer_fold=fold, slide_id=sid, patient_id=pat, label=label,
                                 m_pred_full=rec["m_pred_full"], p1_full=rec["p1_full"]))
            # decomposition rows
            s_y = 1.0 if label == 1 else -1.0
            for g in range(10):
                c = cache["c_g"][g]
                deco_rows.append(dict(outer_fold=fold, slide_id=sid, patient_id=pat, label=label, group_id=g,
                                      d_true=float(cache["d_g"][g]), c_margin=float(c),
                                      s_y_times_c=float(s_y * c), abs_error=float(abs(cache["d_g"][g] - s_y * c))))
            # heterogeneity
            ac = np.abs(cache["c_g"])
            het_rows.append(dict(
                outer_fold=fold, slide_id=sid, patient_id=pat, label=label,
                mean_c=float(cache["c_g"].mean()), std_c=float(cache["c_g"].std()),
                min_c=float(cache["c_g"].min()), max_c=float(cache["c_g"].max()),
                range_c=float(cache["c_g"].max() - cache["c_g"].min()),
                mean_abs_c=float(ac.mean()), std_abs_c=float(ac.std()),
                max_abs_c=float(ac.max()),
                top1_abs_share=float(ac.max() / ac.sum()) if ac.sum() > 0 else np.nan,
                num_positive_c=int((cache["c_g"] > 0).sum()), num_negative_c=int((cache["c_g"] < 0).sum())))
            # correlations + eligibility (per slide)
            w, ent, cg = cache["w"], cache["ent"], cache["c_g"]
            wc, wabs, ec, eabs = _spearman(w, cg), _spearman(w, ac), _spearman(ent, cg), _spearman(ent, ac)
            w_const = np.ptp(w) < 1e-9
            c_const = np.ptp(cg) < 1e-9
            nan_present = bool(np.isnan(wc) or np.isnan(wabs) or np.isnan(ec) or np.isnan(eabs) or np.isnan(cg).any())
            if nan_present:
                cat = "NAN"
            elif w_const and c_const:
                cat = "BOTH_CONSTANT"
            elif w_const:
                cat = "CONSTANT_AHGR"
            elif c_const:
                cat = "CONSTANT_SENSITIVITY"
            else:
                cat = "VALID"
            elig_rows.append(dict(outer_fold=fold, slide_id=sid, patient_id=pat, label=label, category=cat,
                                  w_const=bool(w_const), c_const=bool(c_const),
                                  rho_w_c=wc, rho_w_abs=wabs, rho_entropy_c=ec, rho_entropy_abs=eabs))
            # cache for stage 2 (inner-val only)
            if is_val:
                val_cache[(fold, sid)] = cache
            if (_i + 1) % 100 == 0:
                print(f"  fold {fold}: {_i+1}/{len(ot)} slides ({time.time()-t_start:.0f}s)", flush=True)

    pd.DataFrame(deco_rows).to_csv(os.path.join(OUT, "decomposition_check.csv"), index=False)
    pd.DataFrame(het_rows).to_csv(os.path.join(OUT, "sensitivity_heterogeneity.csv"), index=False)
    pd.DataFrame(elig_rows).to_csv(os.path.join(OUT, "sensitivity_correlation_eligibility.csv"), index=False)
    pd.DataFrame(all_full).to_csv(os.path.join(OUT, "outer_train_full_predictions.csv"), index=False)
    print(f"[sg] stage 1 done: {len(deco_rows)} decomposition rows, {len(val_cache)} inner-val slides cached ({time.time()-t_start:.0f}s)", flush=True)

    # ================= STAGE 2 : inner-validation selection arms =================
    print("[sg] stage 2: selection arms on inner-validation slides", flush=True)
    inner_df = pd.read_csv(os.path.join(SPLITS, "fold_0.csv")).iloc[0:0]
    for fold in range(5):
        df = pd.read_csv(os.path.join(SPLITS, f"fold_{fold}.csv"))
        ot = df[df["split"].isin(["train", "val"])].reset_index(drop=True)
        ot["outer_fold"] = fold
        ot["inner_role"] = ot["patient_id"].astype(str).map(lambda p: _strict_inner_role(role, fold, p))
        inner_df = pd.concat([inner_df, ot[ot["inner_role"] == "VALIDATION"]], ignore_index=True)
    print(f"  inner-validation slides: {len(inner_df)}", flush=True)

    fidelity_rows, perf_rows, random_rows = [], [], []
    for fold in range(5):
        # reload modules for css
        modules = load_fold_modules(fold, DEV)
        basedmodel, classifymodel, super_token_model, memory, ahgr, ier = modules
        sub = inner_df[inner_df["outer_fold"] == fold]
        for _i, r in sub.iterrows():
            sid, pat, label = r["slide_id"], str(r["patient_id"]), int(r["label"])
            c = val_cache.get((fold, sid))
            if c is None:
                print(f"  WARN: no cache for {sid} fold {fold} (role mismatch), recomputing", flush=True)
                rec2, c = slide_stage1(fold, sid, pat, label, modules, DEV, True)
            Hp = torch.from_numpy(c["Hp"]).float().to(DEV)   # [10,512]
            w = c["w"]; ent = c["ent"]; cg = c["c_g"]
            mf, pf = c["m_pred_full"], c["p1_full"]
            ac = np.abs(cg)
            for k in range(1, 11):
                # Arm B ENTROPY-k : k lowest entropy
                selB = np.argsort(ent)[:k].tolist()
                # Arm C AHGR-WEIGHT-k : k highest w
                selC = np.argsort(-w)[:k].tolist()
                # Arm D ABS-SENSITIVITY-k : k highest |c_g|
                selD = np.argsort(-ac)[:k].tolist()
                # Arm E LOW-SENSITIVITY-k : k lowest |c_g|
                selE = np.argsort(ac)[:k].tolist()
                for arm, sel in [("B_ENTROPY", selB), ("C_AHGR_WEIGHT", selC),
                                 ("D_ABS_SENSITIVITY", selD), ("E_LOW_SENSITIVITY", selE)]:
                    with torch.no_grad():
                        lg = run_css(Hp[sel].unsqueeze(0), super_token_model, classifymodel, memory, DEV)
                    m_sub, p1_sub = f64_pair(lg)
                    fidelity_rows.append(dict(outer_fold=fold, slide_id=sid, patient_id=pat, label=label,
                                              arm=arm, k=k, m_pred_full=mf, p1_full=pf,
                                              m_pred_sub=m_sub, p1_sub=p1_sub))
                # Arm A RANDOM-k : 20 reps
                for rep in range(20):
                    sel = random_k_groups(fold, sid, k, rep)
                    with torch.no_grad():
                        lg = run_css(Hp[sel].unsqueeze(0), super_token_model, classifymodel, memory, DEV)
                    m_sub, p1_sub = f64_pair(lg)
                    random_rows.append(dict(outer_fold=fold, slide_id=sid, patient_id=pat, label=label,
                                            arm="A_RANDOM", k=k, rep=rep, m_pred_full=mf, p1_full=pf,
                                            m_pred_sub=m_sub, p1_sub=p1_sub))
            if (_i + 1) % 100 == 0:
                print(f"  stage2 fold {fold}: {_i+1}/{len(sub)} ({time.time()-t_start:.0f}s)", flush=True)

    pd.DataFrame(fidelity_rows).to_csv(os.path.join(OUT, "_stage2_fidelity_raw.csv"), index=False)
    pd.DataFrame(random_rows).to_csv(os.path.join(OUT, "_stage2_random_raw.csv"), index=False)
    print(f"[sg] stage 2 raw done: {len(fidelity_rows)} deterministic rows, {len(random_rows)} random rows ({time.time()-t_start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
