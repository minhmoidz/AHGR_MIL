"""
generate_heatmaps.py — Extract and visualize HIER-MIL entropy routing weights.

Loads a saved best_model.pth or swa_model.pth, runs a forward pass on a specified
slide H5 feature file, extracts the patch-level (IER) and group-level (AHGR)
routing weights, and generates a heatmap visualization overlaying the spatial
coordinates of the patches.
"""

import argparse
import os
import h5py
import numpy as np
import torch
import matplotlib.pyplot as plt

# Assume script is run from project root or utils is in PYTHONPATH
from datasets.pre_input_data import grouping as _grouping
from utils.createmode import create_model
from models.AHGR_module import AHGRModule
from models.IER_patch import IERPatch

class ArgsWrapper:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

def main():
    parser = argparse.ArgumentParser(description="Generate HIER-MIL Heatmaps")
    parser.add_argument("--ckpt", required=True, help="Path to best_model.pth or swa_model.pth")
    parser.add_argument("--h5", required=True, help="Path to slide features (.h5)")
    parser.add_argument("--out", required=True, help="Output image path (.png)")
    parser.add_argument("--n_classes", type=int, default=3)
    parser.add_argument("--num_subbags", type=int, default=10)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading slide: {args.h5}")
    with h5py.File(args.h5, "r") as hf:
        features = torch.from_numpy(hf["features"][:]).float().to(device)
        coords   = torch.from_numpy(hf["coords"][:]).to(device)
    
    if features.dim() == 2:
        features = features.unsqueeze(0)
    if coords.dim() == 2:
        coords = coords.unsqueeze(0)
    
    feature_dim = features.shape[-1]
    
    print(f"Loading checkpoint: {args.ckpt}")
    ckpt = torch.load(args.ckpt, map_location=device)
    
    # Setup models
    inner_args = ArgsWrapper(
        in_chans=feature_dim, embed_dim=512, num_subbags=args.num_subbags,
        mask_ratio=0.3, n_classes=args.n_classes, num_layers=1, mambamil_layer=1,
        mambamil_type="BiMamba", drop_out=0.25, epoch=100, seed=42, save_dir="/tmp",
        attn="normal", h5="/tmp", csv="/tmp", flod="0", arch="TCGA-RCC", cls=True,
        num_msg=1, ape=True, patch_aux_gamma=0.01, group_aux_gamma=0.0,
        aux_warmup_epochs=15, entropy_reg_weight=0.0, reweight_temperature=2.0,
        reweight_alpha=0.5, reweight_beta=0.3
    )
    
    basedmodel, classifymodel, memory, super_token_model = create_model(inner_args)
    
    ahgr_module = AHGRModule(
        embed_dim=512, n_classes=args.n_classes, alpha=0.5, beta=0.3, w_min=0.5, w_max=2.0,
        temperature=2.0, entropy_mode="linear", enabled=True, use_random_routing=False
    ).to(device)
    
    ier_patch_module = IERPatch(
        in_dim=feature_dim, n_classes=args.n_classes, alpha=0.5, temperature=2.0,
        entropy_mode="linear", w_min=0.5, w_max=2.0, enabled=True, use_random_routing=False
    ).to(device)
    
    basedmodel.load_state_dict(ckpt["basedmodel"])
    super_token_model.load_state_dict(ckpt["super_token_model"])
    classifymodel.load_state_dict(ckpt["classifymodel"])
    ahgr_module.load_state_dict(ckpt["ahgr_module"])
    ier_patch_module.load_state_dict(ckpt["ier_patch_module"])
    
    for m in (basedmodel, classifymodel, super_token_model, ahgr_module, ier_patch_module):
        m.eval()
    
    print("Running forward pass...")
    grp_inst = _grouping(args.num_subbags)
    feat_groups = grp_inst.coords_grouping(coords, features)
    
    patch_weights = []
    group_embeddings = []
    
    with torch.no_grad():
        for fg in feat_groups:
            # IER patch routing
            fg_rw, aux_patch = ier_patch_module(fg, return_aux=True)
            # aux_patch['patch_weights'] is [1, N, 1]
            patch_weights.append(aux_patch['patch_weights'].squeeze().cpu().numpy())
            
            h = basedmodel(fg_rw, first=True)
            group_embeddings.append(h)
            
        h_all = torch.cat(group_embeddings, dim=1) # [1, G, 512]
        
        # AHGR group routing
        h_all_rw, aux_group = ahgr_module(h_all, return_aux=True)
        # aux_group['weight'] is [1, G]
        group_weights = aux_group['weight'].squeeze().cpu().numpy()
        
    print("Generating visualization...")
    
    c = coords.squeeze().cpu().numpy()
    
    # We don't have the original indices from coords_grouping easily returned, 
    # so we'll re-run KMeans to map coords to groups just for viz
    from sklearn.cluster import KMeans
    k = KMeans(n_clusters=args.num_subbags, random_state=0, n_init='auto').fit(c)
    labels = k.labels_
    
    fig, ax = plt.subplots(1, 2, figsize=(16, 7))
    
    # Plot 1: Patch weights (IER)
    scatter_patch = ax[0].scatter(c[:, 0], c[:, 1], c=labels, cmap='tab20', alpha=0.3, s=10)
    for g in range(args.num_subbags):
        g_idx = np.where(labels == g)[0]
        # Size proportional to patch weight
        pw = patch_weights[g]
        # Normalize for visualization size
        sizes = pw * 500
        ax[0].scatter(c[g_idx, 0], c[g_idx, 1], s=sizes, c='red', alpha=0.5, edgecolor='none')
    
    ax[0].set_title("IER-Patch: Patch Attention + Entropy Routing")
    ax[0].invert_yaxis()
    
    # Plot 2: Group weights (AHGR)
    scatter_group = ax[1].scatter(c[:, 0], c[:, 1], c='lightgrey', alpha=0.3, s=10)
    for g in range(args.num_subbags):
        g_idx = np.where(labels == g)[0]
        gw = group_weights[g]
        # Color based on group weight
        color = plt.cm.coolwarm(gw / 2.0) # assuming max weight ~ 2.0
        ax[1].scatter(c[g_idx, 0], c[g_idx, 1], s=50, color=color, alpha=0.8, label=f"G{g}: w={gw:.2f}")
    
    ax[1].set_title("AHGR: Group Routing Weights")
    ax[1].invert_yaxis()
    ax[1].legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='small')
    
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"Saved heatmap to: {args.out}")

if __name__ == "__main__":
    main()
