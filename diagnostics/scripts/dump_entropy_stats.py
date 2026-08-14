import os
import sys
import torch
import json
import yaml
import numpy as np
import glob
import h5py
import pandas as pd
from tqdm import tqdm

sys.path.append(os.path.abspath('Meta_Ours'))
from utils.createmode import create_model
from models.AHGR_module import AHGRModule
class ArgsWrapper:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

from datasets.toloda_datasets import h5file_Dataset
from torch.utils.data import DataLoader
from datasets.pre_input_data import grouping


def run_stats_on_checkpoint(ckpt_dir):
    print(f"Running stats for {ckpt_dir}")
    ckpt_path = os.path.join(ckpt_dir, "best_model.pth")
    if not os.path.exists(ckpt_path):
        print(f"Skipping {ckpt_dir}, no best_model.pth")
        return None
        
    config_path = os.path.join(ckpt_dir, "config.yaml")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    args = ArgsWrapper(**config)
    
    if not args.use_ahgr:
        print(f"AHGR not enabled for {ckpt_dir}")
        return None

    # auto-detect feature dim
    sample_files = [f for f in os.listdir(args.feature_dir) if f.endswith(".h5")]
    with h5py.File(os.path.join(args.feature_dir, sample_files[0]), "r") as f:
        feature_dim = f["features"].shape[-1]
    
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
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    basedmodel, _, memory, _ = create_model(inner_args, device=device)
    
    ahgr_module = AHGRModule(
        embed_dim=512,
        n_classes=args.n_classes,
        alpha=args.group_alpha,
        beta=args.group_beta,
        w_min=args.group_w_min,
        w_max=args.group_w_max,
        temperature=args.group_tau,
        entropy_mode=args.group_entropy_mode,
        enabled=args.use_ahgr
    ).to(device)
    
    ckpt = torch.load(ckpt_path, map_location=device)
    basedmodel.load_state_dict(ckpt['basedmodel'], strict=False)
    if 'ahgr_module' in ckpt:
        ahgr_module.load_state_dict(ckpt['ahgr_module'], strict=False)
    else:
        print(f"Skipping {ckpt_dir}, no ahgr_module in ckpt")
        return None
        
    basedmodel.eval()
    ahgr_module.eval()
    
    # get val set
    gm_csv = os.path.join(args.output_dir, "gmmamba_split.csv")
    if not os.path.exists(gm_csv):
        print(f"Skipping {ckpt_dir}, no gmmamba_split.csv")
        return None
        
    val_dataset = h5file_Dataset(gm_csv, args.feature_dir, "val")
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    
    all_H_norm = []
    all_w = []
    
    with torch.no_grad():
        for coords, data, label, data_dir in tqdm(val_loader, desc=os.path.basename(ckpt_dir.strip('/'))):
            update_coords = coords.to(device)
            update_data = data.to(device)
            
            grp_inst = grouping(args.num_subbags)
            features_group = grp_inst.coords_grouping(update_coords, update_data)
            
            group_embeddings = []
            for feat in features_group:
                feat = feat.to(device)
                h = basedmodel(feat, first=True)
                group_embeddings.append(h)
            
            h_all = torch.cat(group_embeddings, dim=1)
            _, aux = ahgr_module(h_all, return_aux=True)
            
            H_norm = aux['entropy'].squeeze(0).cpu().numpy()
            w = aux['weight'].squeeze(0).cpu().numpy()
            
            all_H_norm.extend(H_norm.tolist())
            all_w.extend(w.tolist())
            
    all_H_norm = np.array(all_H_norm)
    all_w = np.array(all_w)
    
    if len(all_H_norm) == 0:
        return None
        
    stats = {
        'H_norm_mean': float(np.mean(all_H_norm)),
        'H_norm_std': float(np.std(all_H_norm)),
        'H_norm_min': float(np.min(all_H_norm)),
        'H_norm_p05': float(np.percentile(all_H_norm, 5)),
        'H_norm_p25': float(np.percentile(all_H_norm, 25)),
        'H_norm_p50': float(np.percentile(all_H_norm, 50)),
        'H_norm_p75': float(np.percentile(all_H_norm, 75)),
        'H_norm_p95': float(np.percentile(all_H_norm, 95)),
        'H_norm_max': float(np.max(all_H_norm)),
        'w_mean': float(np.mean(all_w)),
        'w_std': float(np.std(all_w)),
        'w_clamp_min_pct': float(np.mean(all_w <= args.group_w_min + 1e-4) * 100),
        'w_clamp_max_pct': float(np.mean(all_w >= args.group_w_max - 1e-4) * 100),
    }
    
    hist_H, bin_edges_H = np.histogram(all_H_norm, bins=20, range=(0, 1))
    hist_w, bin_edges_w = np.histogram(all_w, bins=20, range=(args.group_w_min, args.group_w_max))
    
    hist_data = {
        'H_norm_hist': hist_H.tolist(),
        'H_norm_bins': bin_edges_H.tolist(),
        'w_hist': hist_w.tolist(),
        'w_bins': bin_edges_w.tolist(),
    }
    
    return stats, hist_data

def main():
    dirs_to_check = [
        "results/p6_lung/TCGA-Lung/hier_p3_seed42_fold0/",
        "results/p5_esca/TCGA-ESCA/ier_fold0/",
    ]
    
    all_stats = []
    os.makedirs('diagnostics/data', exist_ok=True)
    
    for d in dirs_to_check:
        res = run_stats_on_checkpoint(d)
        if res is not None:
            stats, hist_data = res
            stats['checkpoint'] = d
            all_stats.append(stats)
            
            with open(f"diagnostics/data/entropy_hist_{os.path.basename(d.strip('/'))}.json", "w") as f:
                json.dump(hist_data, f, indent=2)
                
    if all_stats:
        df = pd.DataFrame(all_stats)
        df.to_csv("diagnostics/data/entropy_stats.csv", index=False)

if __name__ == '__main__':
    main()
