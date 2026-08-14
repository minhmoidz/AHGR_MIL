import os
import sys
import re
import glob
import torch
import h5py
import yaml
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath('Meta_Ours'))
from utils.createmode import create_model
from models.AHGR_module import AHGRModule
from models.IER_patch import IERPatch
from datasets.pre_input_data import grouping


class ArgsWrapper:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def _mode_of_dir(out_dir):
    base = os.path.basename(out_dir.rstrip('/'))
    m = re.match(r'^(.+)_seed\d+_fold\d+$', base)
    return m.group(1) if m else base


def load_config_and_args(out_dir):
    with open(os.path.join(out_dir, "config.yaml")) as f:
        config = yaml.safe_load(f)
    return ArgsWrapper(**config)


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
        cls=True,
        num_msg=1,
        ape=True,
    )
    device = torch.device(device)
    basedmodel, _, _, _ = create_model(inner_args, device=device)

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
        identity_mode=args.ahgr_identity,
    ).to(device)

    ier_patch_module = IERPatch(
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

    return basedmodel, ahgr_module, ier_patch_module


def run_fold(out_dir, device):
    ckpt_path = os.path.join(out_dir, "best_model.pth")
    if not os.path.exists(ckpt_path):
        print(f"SKIP {out_dir}: no best_model.pth")
        return None, None

    args = load_config_and_args(out_dir)
    if not args.use_ahgr:
        print(f"SKIP {out_dir}: use_ahgr=False")
        return None, None

    with h5py.File(os.path.join(args.feature_dir, os.listdir(args.feature_dir)[0]), "r") as f:
        feature_dim = f["features"].shape[-1]

    basedmodel, ahgr_module, ier_patch_module = build_modules(args, feature_dim, device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    basedmodel.load_state_dict(ckpt['basedmodel'], strict=False)
    if 'ahgr_module' in ckpt:
        ahgr_module.load_state_dict(ckpt['ahgr_module'], strict=False)
    if ier_patch_module.enabled and 'ier_patch_module' in ckpt:
        ier_patch_module.load_state_dict(ckpt['ier_patch_module'], strict=False)

    basedmodel.eval()
    ahgr_module.eval()
    ier_patch_module.eval()

    split_df = pd.read_csv(args.split_csv)
    test_split = split_df[split_df["split"] == "test"].reset_index(drop=True)

    eps = 1e-6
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

            grp_inst = grouping(args.num_subbags)
            feat_groups = grp_inst.coords_grouping(coords, features)

            group_embeddings = []
            for fg in feat_groups:
                if ier_patch_module.enabled:
                    fg = ier_patch_module(fg, return_aux=False)
                h = basedmodel(fg, first=True)
                group_embeddings.append(h)
            h_all = torch.cat(group_embeddings, dim=1)

            _, aux = ahgr_module(h_all, return_aux=True)

            H = aux['entropy'].squeeze(0).cpu().numpy().astype(np.float64)
            w = aux['weight'].squeeze(0).cpu().numpy().astype(np.float64)

            w_raw = ahgr_module._compute_weight(aux['entropy'].squeeze(0)).squeeze(0).cpu().numpy().astype(np.float64)

            n_g = len(H)
            ratio = float(w.max() / w.min()) if n_g > 1 and w.min() > 0 else float('nan')
            rows.append({
                "dataset": args.dataset,
                "mode": _mode_of_dir(out_dir),
                "seed": args.seed,
                "fold": args.fold,
                "slide_id": row["slide_id"],
                "n_groups": n_g,
                "H_mean": float(H.mean()), "H_std": float(H.std(ddof=0)),
                "H_min": float(H.min()), "H_max": float(H.max()),
                "w_mean": float(w.mean()), "w_std": float(w.std(ddof=0)),
                "w_min": float(w.min()), "w_max": float(w.max()),
                "pct_clamped_low": float(np.mean(w_raw <= args.group_w_min + eps) * 100.0),
                "pct_clamped_high": float(np.mean(w_raw >= args.group_w_max - eps) * 100.0),
                "w_ratio_max_min": ratio,
            })

    fold_df = pd.DataFrame(rows)
    fold_df.to_csv(os.path.join(args.output_dir, "routing_stats_slide.csv"), index=False)
    print(f"DONE {out_dir}: {len(rows)} test slides")
    return fold_df, rows


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dirs = sys.argv[1:] if len(sys.argv) > 1 else sorted(glob.glob("results/canonical/TCGA-Lung/hier_seed42_fold*"))
    os.makedirs("diagnostics/data", exist_ok=True)

    all_slide = []
    all_fold = []
    for d in dirs:
        fold_df, rows = run_fold(d, device)
        if fold_df is None:
            continue
        all_slide.append(fold_df)
        all_H = np.concatenate([np.repeat(np.array([r["H_mean"]]), r["n_groups"]) for r in rows])
        all_w = np.concatenate([np.repeat(np.array([r["w_mean"]]), r["n_groups"]) for r in rows])
        clamped = np.concatenate([np.repeat(
            np.array([max(r["pct_clamped_low"], r["pct_clamped_high"])]), r["n_groups"]) for r in rows])
        summary = {
            "fold": int(fold_df["fold"].iloc[0]),
            "n_slides": len(rows),
            "n_groups_total": int(fold_df["n_groups"].sum()),
            "H_std_within_slide_median": float(fold_df["H_std"].median()),
            "H_std_across_all_groups": float(np.std(all_H)),
            "w_std_within_slide_median": float(fold_df["w_std"].median()),
            "w_std_across_all_groups": float(np.std(all_w)),
            "pct_groups_clamped": float(np.mean(clamped > 0) * 100.0),
            "w_ratio_max_min_median": float(fold_df["w_ratio_max_min"].median()),
        }
        all_fold.append(summary)
        print(json.dumps(summary, indent=2))

    if all_slide:
        pd.concat(all_slide).to_csv("diagnostics/data/routing_stats.csv", index=False)
        pd.DataFrame(all_fold).to_csv("diagnostics/data/routing_stats_fold_summary.csv", index=False)
        print(f"WROTE diagnostics/data/routing_stats.csv  ({len(pd.concat(all_slide))} slides)")
        print(f"WROTE diagnostics/data/routing_stats_fold_summary.csv")


if __name__ == '__main__':
    main()
