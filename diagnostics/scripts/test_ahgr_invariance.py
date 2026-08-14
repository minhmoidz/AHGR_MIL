import sys
import os
import torch
import json
import yaml
import glob
import h5py
import numpy as np

# Add Meta_Ours to path
sys.path.append(os.path.abspath('Meta_Ours'))
from utils.createmode import create_model
from models.AHGR_module import AHGRModule
from models.IER_patch import IERPatch
class ArgsWrapper:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

from datasets.pre_input_data import grouping



def run_test():
    ckpt_path = "results/p6_lung/TCGA-Lung/hier_p3_seed42_fold0/best_model.pth"
    config_path = "results/p6_lung/TCGA-Lung/hier_p3_seed42_fold0/config.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    args = ArgsWrapper(**config)
    
    inner_args = ArgsWrapper(
        in_chans=args.feature_dim,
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
        enabled=args.use_ahgr
    ).to(device)
    
    ier_patch_module = IERPatch(
        in_dim=args.feature_dim,
        n_classes=args.n_classes,
        alpha=args.patch_alpha,
        w_min=args.patch_w_min,
        w_max=args.patch_w_max,
        temperature=args.patch_tau,
        entropy_mode=args.patch_entropy_mode,
        enabled=args.use_ier_patch
    ).to(device)
    
    ckpt = torch.load(ckpt_path, map_location=device)
    basedmodel.load_state_dict(ckpt['basedmodel'], strict=False)
    classifymodel.load_state_dict(ckpt['classifymodel'], strict=False)
    super_token_model.load_state_dict(ckpt['super_token_model'], strict=False)
    if 'ahgr_module' in ckpt:
        ahgr_module.load_state_dict(ckpt['ahgr_module'], strict=False)
    if 'ier_patch_module' in ckpt:
        ier_patch_module.load_state_dict(ckpt['ier_patch_module'], strict=False)
    
    basedmodel.eval()
    classifymodel.eval()
    super_token_model.eval()
    ahgr_module.eval()
    ier_patch_module.eval()
    
    h5_files = glob.glob(os.path.join(args.feature_dir, '*.h5'))[:3]
    results = {}
    
    for h5f in h5_files:
        with h5py.File(h5f, 'r') as f:
            features = torch.tensor(f['features'][:]).to(device)
            coords = torch.tensor(f['coords'][:]).to(device)
            
        grp_inst = grouping(args.num_subbags)
        features_group = grp_inst.coords_grouping(coords, features)
        
        def forward_pass(ahgr_patch=None):
            memory.clear_memory()
            group_embeddings = []
            for feat in features_group:
                feat = feat.to(device)
                if args.use_ier_patch:
                    feat, _ = ier_patch_module(feat, return_aux=True)
                h = basedmodel(feat, first=True)
                group_embeddings.append(h)
            
            h_all = torch.cat(group_embeddings, dim=1)
            
            if ahgr_patch == 'noop':
                pass # skip ahgr
            elif ahgr_patch == 'uniform':
                h_all = 0.7 * h_all
            else:
                if args.use_ahgr:
                    h_all, _ = ahgr_module(h_all, return_aux=True)
            
            for i in range(h_all.shape[1]):
                memory.msg_states.append(h_all[:, i:i+1, :])
            
            x = torch.stack(memory.msg_states, dim=1).view(1, -1, 1, 512)
            group_super_features = super_token_model.stoken_forward(x)
            W_dict = classifymodel(group_super_features)
            return W_dict['logits'].detach().cpu().numpy()[0]
            
        logits_normal = forward_pass(None)
        logits_noop = forward_pass('noop')
        logits_uniform = forward_pass('uniform')
        
        results[os.path.basename(h5f)] = {
            'normal': logits_normal.tolist(),
            'noop': logits_noop.tolist(),
            'uniform': logits_uniform.tolist(),
            'max_diff_noop': float(np.max(np.abs(logits_normal - logits_noop))),
            'max_diff_uniform': float(np.max(np.abs(logits_normal - logits_uniform)))
        }
        
    os.makedirs('diagnostics/data', exist_ok=True)
    with open('diagnostics/data/ahgr_invariance.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("Done")

if __name__ == '__main__':
    run_test()
