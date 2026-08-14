#!/usr/bin/env python3
"""
dump_logits.py — G1: tái lập forward float32 ĐẦY ĐỦ trên best_model.pth của mọi
run, xuất logits thô + xác suất float64 + pred.

Khác duy nhất so với run_ours gốc: KHÔNG lưu y_prob (float32, dễ tràn về 1.0),
mà lưu logits thô và tính lại softmax ở float64 -> tránh hiện vật tràn số.

Output columns (float_format='%.17g'):
    slide_id, patient_id, label, logit_0, logit_1, score, prob_1_f64, pred

Forward khớp HẬU-BEST-CKPT run_ours.py:479-546 (test loop) với mọi tầng eval():
    grouping -> (nếu ier enabled) IERPatch -> basedmodel -> AHGR_module(nếu enabled)
    -> CSS memory.msg_states -> super_token_model.stoken_forward -> classifymodel
    -> logits.

Chạy:
    python diagnostics/scripts/dump_logits.py --results_dir results \\
        --out_dir diagnostics/data/pred_logits --device cuda [--match REGEX]
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import h5py
import pandas as pd
import torch
import yaml

_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_SCRIPTS, "..", ".."))
os.environ.setdefault("MAMBA_BACKEND", "native")
_sys_path_inserts = [
    os.path.abspath('Meta_Ours'),                          # models/ — ƯU TIÊN CAO NHẤT
    os.path.join(_SCRIPTS, ".."),                          # harvest_predictions
    os.path.join(_REPO, "MambaMIL", "MambaMIL"),           # mamba.mamba_ssm
    os.path.join(_REPO, "GMMamba", "GMMamba"),             # sẵn nếu cần
]
sys.path[:0] = _sys_path_inserts

from models.AHGR_module import AHGRModule     # noqa: E402
from models.IER_patch import IERPatch         # noqa: E402
from datasets.pre_input_data import grouping  # noqa: E402
from utils.createmode import create_model     # noqa: E402
from harvest_predictions import (             # noqa: E402
    resolve_mode, resolve_dataset, resolve_seed, _f, _num,
)


class ArgsWrapper:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def load_config_and_args(out_dir):
    with open(os.path.join(out_dir, "config.yaml")) as f:
        config = yaml.safe_load(f)
    return ArgsWrapper(**config)


def _feature_dim(feature_dir):
    h5 = sorted(glob.glob(os.path.join(feature_dir, "*.h5")))
    if not h5:
        raise FileNotFoundError(f"no .h5 in {feature_dir}")
    with h5py.File(h5[0], "r") as f:
        return int(f["features"].shape[-1])


def build_modules(args, feature_dim, device):
    inner_args = ArgsWrapper(
        in_chans=feature_dim,
        embed_dim=512,
        num_subbags=args.num_subbags,
        mask_ratio=args.mask_ratio,
        n_classes=args.n_classes,
        num_layers=1,
        mambamil_layer=1,
        mambamil_type="BiMamba",
        drop_out=0.25,
        epoch=args.epoch,
        seed=args.seed,
        save_dir=args.output_dir,
        attn="normal",
        h5=args.feature_dir,
        csv=getattr(args, "split_csv", None) or getattr(args, "csv", None),
        flod=str(args.fold),
        arch=args.dataset,
        cls=True,
        num_msg=1,
        ape=True,
        patch_aux_gamma=getattr(args, "patch_aux_gamma", 0.0),
        group_aux_gamma=getattr(args, "group_aux_gamma", 0.0),
        aux_warmup_epochs=getattr(args, "aux_warmup_epochs", 0),
        entropy_reg_weight=getattr(args, "entropy_reg_weight", 0.0),
        reweight_temperature=getattr(args, "group_tau", 1.0),
        use_grace=getattr(args, "use_grace", False),
        grace_mode=getattr(args, "grace_mode", ""),
        grace_lambda_unc=getattr(args, "grace_lambda_unc", 0.0),
        grace_tau=getattr(args, "grace_tau", 1.0),
        grace_warmup_epochs=getattr(args, "grace_warmup_epochs", 0),
        grace_alpha_floor=getattr(args, "grace_alpha_floor", 0.0),
        grace_base_ce_weight=getattr(args, "grace_base_ce_weight", 1.0),
        grace_control=getattr(args, "grace_control", ""),
        grace_routing=getattr(args, "grace_routing", ""),
        grace_beta=getattr(args, "grace_beta", 0.0),
        grace_beta_ramp_epochs=getattr(args, "grace_beta_ramp_epochs", 0),
        grace_eps=getattr(args, "grace_eps", 0.0),
        grace_log_diagnostics=getattr(args, "grace_log_diagnostics", False),
        grace_export_group_diagnostics=getattr(args, "grace_export_group_diagnostics", False),
        reweight_alpha=getattr(args, "reweight_alpha", 1.0),
        reweight_beta=getattr(args, "reweight_beta", 0.0),
    )
    device = torch.device(device)
    basedmodel, classifymodel, memory, super_token_model = create_model(inner_args, device=device)

    ahgr_module = AHGRModule(
        embed_dim=512,
        n_classes=args.n_classes,
        alpha=args.group_alpha,
        beta=args.group_beta,
        w_min=args.group_w_min,
        w_max=args.group_w_max,
        temperature=args.group_tau,
        entropy_mode=args.group_entropy_mode,
        enabled=args.use_ahgr,
        use_random_routing=args.use_random_routing,
        identity_mode=getattr(args, "ahgr_identity", False),
    ).to(device)

    ier_module = IERPatch(
        in_dim=feature_dim,
        n_classes=args.n_classes,
        alpha=args.patch_alpha,
        temperature=args.patch_tau,
        entropy_mode=args.patch_entropy_mode,
        w_min=args.patch_w_min,
        w_max=args.patch_w_max,
        enabled=args.use_ier_patch,
        use_random_routing=args.use_random_routing,
    ).to(device)

    return dict(basedmodel=basedmodel, classifymodel=classifymodel, memory=memory,
                super_token_model=super_token_model, ahgr_module=ahgr_module,
                ier_module=ier_module)


def _dataset_key(args):
    cfg = {k.lower(): v for k, v in vars(args).items()}
    dataset = resolve_dataset(cfg, args.output_dir)
    mode = resolve_mode(cfg, args.output_dir)
    seed = resolve_seed(cfg, args.output_dir)
    fold = int(_num(_f(cfg, "fold", "fold_idx", "fold_id", default=None), -1))
    ls = _num(_f(cfg, "label_smoothing", default=0.0), 0.0)
    if ls != 0.0:
        mode = f"{mode}_ls{str(ls).replace('.', '')}"
    return dataset, mode, seed, fold


def dump_run(out_dir, device):
    ckpt_path = os.path.join(out_dir, "best_model.pth")
    if not os.path.exists(ckpt_path):
        return None, "no best_model.pth"

    args = load_config_and_args(out_dir)
    dataset, mode, seed, fold = _dataset_key(args)
    if mode in ("UNRESOLVED", "NO_CONFIG") or seed < 0 or fold < 0:
        return None, f"mode={mode} seed={seed} fold={fold}"

    feature_dim = _feature_dim(args.feature_dir)
    M = build_modules(args, feature_dim, device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    M["basedmodel"].load_state_dict(ckpt['basedmodel'], strict=False)
    M["super_token_model"].load_state_dict(ckpt['super_token_model'], strict=False)
    M["classifymodel"].load_state_dict(ckpt['classifymodel'], strict=False)
    if 'ahgr_module' in ckpt:
        M["ahgr_module"].load_state_dict(ckpt['ahgr_module'], strict=False)
    if 'ier_patch_module' in ckpt:
        M["ier_module"].load_state_dict(ckpt['ier_patch_module'], strict=False)

    for _name in ("basedmodel", "classifymodel", "super_token_model",
                  "ahgr_module", "ier_module"):
        M[_name].eval()

    split_csv = getattr(args, "split_csv", None) or getattr(args, "csv", None)
    if not split_csv or not os.path.exists(split_csv):
        return None, f"no split_csv ({split_csv})"
    split_df = pd.read_csv(split_csv)
    test_split = split_df[split_df["split"] == "test"].reset_index(drop=True)
    if len(test_split) == 0:
        return None, "empty test split"

    grp_inst = grouping(args.num_subbags)
    rows = []
    with torch.no_grad():
        for _, row in test_split.iterrows():
            h5_name = (os.path.basename(row["path"]) if "path" in row and pd.notna(row["path"])
                       else row["slide_id"] + ".h5")
            h5_path = os.path.join(args.feature_dir, h5_name)
            with h5py.File(h5_path, "r") as hf:
                features = torch.from_numpy(hf["features"][:]).float().to(device)
                coords = torch.from_numpy(hf["coords"][:]).to(device)
            if features.dim() == 2:
                features = features.unsqueeze(0)
            if coords.dim() == 2:
                coords = coords.unsqueeze(0)

            feat_groups = grp_inst.coords_grouping(coords, features)
            group_embeddings = []
            for fg in feat_groups:
                if M["ier_module"].enabled:
                    fg = M["ier_module"](fg, return_aux=False)
                h = M["basedmodel"](fg, first=True)
                group_embeddings.append(h)
            h_all = torch.cat(group_embeddings, dim=1)

            if M["ahgr_module"].enabled:
                h_all = M["ahgr_module"](h_all, return_logits=False)

            for i in range(h_all.shape[1]):
                M["memory"].msg_states.append(h_all[:, i:i+1, :])
            x = torch.stack(M["memory"].msg_states, dim=1).view(1, -1, 1, 512)
            sf = M["super_token_model"].stoken_forward(x)
            res = M["classifymodel"](sf)
            M["memory"].clear_memory()

            logits = res["logits"].detach().cpu().flatten()
            logit0, logit1 = float(logits[0]), float(logits[1])
            logits_f64 = torch.tensor([logit0, logit1], dtype=torch.float64)
            probs_f64 = torch.softmax(logits_f64, dim=0)
            prob1 = float(probs_f64[1])
            pred = int(prob1 >= 0.5)
            patient = row.get("patient_id", pd.NA)
            if patient is None or pd.isna(patient):
                patient = "-".join(str(row["slide_id"]).split("-")[:3])
            rows.append(dict(slide_id=row["slide_id"], patient_id=str(patient),
                             label=int(row["label"]),
                             logit_0=logit0, logit_1=logit1,
                             score=logit1 - logit0, prob_1_f64=prob1, pred=pred))

    return dict(out_dir=out_dir, dataset=dataset, mode=mode, seed=seed, fold=fold,
                df=pd.DataFrame(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--out_dir", default="diagnostics/data/pred_logits")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--match", default=None, help="regex lọc đường dẫn run")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    candidates = sorted(r for r, _d, f in os.walk(a.results_dir) if "best_model.pth" in f)
    if a.match:
        pat = re.compile(a.match)
        candidates = [c for c in candidates if pat.search(c)]

    print(f"{len(candidates)} run có best_model.pth", flush=True)
    inv_path = os.path.join(a.out_dir, "_manifest.csv")
    inv = []
    if os.path.exists(inv_path):
        inv = pd.read_csv(inv_path).to_dict("records")
        done = {r["out_dir"] for r in inv}
        candidates = [c for c in candidates if c not in done]
        print(f"  resume: {len(done)} run đã xong, còn {len(candidates)}", flush=True)
    written = 0
    for d in candidates:
        try:
            meta = dump_run(d, a.device)
        except Exception as e:
            print(f"[FAIL] {d}: {e}", flush=True)
            continue
        if isinstance(meta, tuple) and meta[0] is None:
            print(f"[SKIP] {d} ({meta[1]})", flush=True)
            continue
        name = f"{meta['dataset']}_{meta['mode']}_{meta['seed']}_fold{meta['fold']}.csv"
        dst = os.path.join(a.out_dir, name)
        if not a.dry_run:
            if os.path.exists(dst):
                print(f"[FATAL] {dst} đã tồn tại — không ghi đè.", flush=True)
                sys.exit(3)
            meta["df"].to_csv(dst, index=False, float_format="%.17g")
        inv.append(dict(out_dir=d, dataset=meta["dataset"], mode=meta["mode"],
                        seed=meta["seed"], fold=meta["fold"],
                        n_slides=len(meta["df"]), dst=dst))
        pd.DataFrame(inv).to_csv(inv_path, index=False)
        written += 1
        print(f"[OK] {d} → mode={meta['mode']} seed={meta['seed']} fold={meta['fold']} "
              f"({len(meta['df'])} slides)", flush=True)

    pd.DataFrame(inv).to_csv(inv_path, index=False)
    print("\n=== manifest (dataset × mode × seed) ===")
    if inv:
        print(pd.DataFrame(inv).groupby(["dataset", "mode", "seed"])
              .size().rename("n_folds").to_string())
    print(f"\nTổng {written} file (dry_run={a.dry_run}) → {a.out_dir}")


if __name__ == "__main__":
    main()