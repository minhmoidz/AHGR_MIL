import os
import sys
import torch
import json
import yaml
import numpy as np
import pandas as pd
import glob
import h5py
import torch.nn.functional as F

sys.path.append(os.path.abspath('Meta_Ours'))
from utils.createmode import create_model
from datasets.pre_input_data import grouping
class ArgsWrapper:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

def compute_effective_rank(tensor):
    # tensor: [G, D]
    _, S, _ = torch.svd(tensor)
    S = S / S.sum()
    entropy = - (S * torch.log(S + 1e-9)).sum()
    return torch.exp(entropy).item()

def run_embeddings_check():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    dirs = [
        "results/p6_lung/TCGA-Lung/hier_p3_seed42_fold0",
        "results/p5_esca/TCGA-ESCA/ier_fold0",
        "results/p6_rcc/TCGA-RCC/hier_fold0"
    ]
    
    results = []
    
    for ckpt_dir in dirs:
        if not os.path.exists(ckpt_dir):
            continue
            
        ckpt_path = os.path.join(ckpt_dir, "best_model.pth")
        if not os.path.exists(ckpt_path): continue
            
        config_path = os.path.join(ckpt_dir, "config.yaml")
        if not os.path.exists(config_path):
            config_path = os.path.join(ckpt_dir, "args.json")
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f) if config_path.endswith('.yaml') else json.load(f)
        
        args = ArgsWrapper(**config)
        dataset = args.dataset
        
        sample_files = [f for f in os.listdir(args.feature_dir) if f.endswith(".h5")]
        with h5py.File(os.path.join(args.feature_dir, sample_files[0]), "r") as f:
            args.feature_dim = f["features"].shape[-1]
            
        inner_args = ArgsWrapper(
            in_chans=args.feature_dim, embed_dim=512, num_subbags=args.num_subbags, mask_ratio=args.mask_ratio,
            n_classes=args.n_classes, num_layers=1, mambamil_layer=1, mambamil_type="BiMamba",
            drop_out=0.25, epoch=args.epoch, seed=args.seed, save_dir=args.output_dir,
            attn="normal", h5=args.feature_dir, cls=True, num_msg=1, ape=True,
        )
        
        basedmodel, _, memory, _ = create_model(inner_args, device=device)
        ckpt = torch.load(ckpt_path, map_location=device)
        basedmodel.load_state_dict(ckpt['basedmodel'], strict=False)
        basedmodel.eval()
        
        h5_files = glob.glob(os.path.join(args.feature_dir, '*.h5'))[:20]
        for h5f in h5_files:
            slide_id = os.path.basename(h5f)
            with h5py.File(h5f, 'r') as f:
                features = torch.tensor(f['features'][:], dtype=torch.float32).to(device)
                coords = torch.tensor(f['coords'][:]).to(device)
                
            grp_inst = grouping(args.num_subbags)
            features_group = grp_inst.coords_grouping(coords, features)
            
            with torch.no_grad():
                group_embeddings = []
                for feat in features_group:
                    feat = feat.to(device)
                    h = basedmodel(feat, first=True)
                    group_embeddings.append(h)
                
                h_all = torch.cat(group_embeddings, dim=1) # [1, G, D]
                h_all = h_all.squeeze(0) # [G, D]
                
                # Pairwise cosine similarity
                norm_h = F.normalize(h_all, p=2, dim=1)
                sim_matrix = torch.mm(norm_h, norm_h.t())
                # exclude diagonal
                G = h_all.size(0)
                mask = ~torch.eye(G, dtype=torch.bool, device=device)
                pairwise_sims = sim_matrix[mask]
                
                mean_cos = pairwise_sims.mean().item()
                std_cos = pairwise_sims.std().item()
                
                eff_rank = compute_effective_rank(h_all)
                
                # PCA Top 1 var ratio
                centered = h_all - h_all.mean(dim=0, keepdim=True)
                _, S, _ = torch.svd(centered)
                var = S.pow(2)
                top1_ratio = (var[0] / var.sum()).item()
                
                results.append({
                    "dataset": dataset,
                    "slide_id": slide_id,
                    "G": G,
                    "mean_pairwise_cosine": mean_cos,
                    "std_pairwise_cosine": std_cos,
                    "effective_rank": eff_rank,
                    "top1_pca_var_ratio": top1_ratio
                })

    df = pd.DataFrame(results)
    df.to_csv("diagnostics/data/group_embedding_similarity.csv", index=False)
    print("Done")

if __name__ == '__main__':
    run_embeddings_check()
