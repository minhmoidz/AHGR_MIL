"""
intra-group masking Mamba (IMM)
"""
import torch
import torch.nn as nn
import os
mamba_backend = os.environ.get("MAMBA_BACKEND", "native")

if mamba_backend == "fallback_conv":
    print("[WARN] Using SRMambaFallback block as requested via MAMBA_BACKEND.", flush=True)
    class SRMambaFallback(nn.Module):
        def __init__(self, d_model=512, d_state=None, d_conv=4, expand=2, **kwargs):
            super().__init__()
            hidden = int(d_model * expand)
            self.norm = nn.LayerNorm(d_model)
            self.in_proj = nn.Linear(d_model, hidden)
            self.dwconv = nn.Conv1d(
                hidden,
                hidden,
                kernel_size=d_conv,
                padding=d_conv // 2,
                groups=hidden
            )
            self.act = nn.GELU()
            self.out_proj = nn.Linear(hidden, d_model)

        def forward(self, x):
            residual = x
            seq_len = x.shape[1]
            x = self.norm(x)
            x = self.in_proj(x)
            x = x.transpose(1, 2)
            x = self.dwconv(x)
            x = x[..., :seq_len]
            x = x.transpose(1, 2)
            x = self.act(x)
            x = self.out_proj(x)
            return residual + x

    BiMamba = SRMambaFallback
    Mamba = SRMambaFallback
    SRMamba = SRMambaFallback
else:
    from mamba.mamba_ssm import SRMamba
    from mamba.mamba_ssm import BiMamba
    from mamba.mamba_ssm import Mamba

import torch.nn.functional as F




def initialize_weights(module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                m.bias.data.zero_()
        if isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


class IMM_block(nn.Module):
    def __init__(self, in_dim, n_classes, dropout, act, survival = False, layer=2, mask_ratio=0.2):
        super(IMM_block, self).__init__()
        self.in_dim = in_dim
        self._fc1 = [nn.Linear(in_dim, 512)]
        if act.lower() == 'relu':
            self._fc1 += [nn.ReLU()]
        elif act.lower() == 'gelu':
            self._fc1 += [nn.GELU()]
        if dropout:
            self._fc1 += [nn.Dropout(dropout)]

        self._fc1 = nn.Sequential(*self._fc1)
        
        self.layers = nn.ModuleList()
        self.survival = survival
        self.n_classes = n_classes
        
        self.norm = nn.LayerNorm(512)


        self.BiMamba1 = nn.Sequential(
                        nn.LayerNorm(512),
                        BiMamba(
                            d_model=512,
                            d_state=16,  
                            d_conv=4,    
                            expand=2,
                        ))
        self.mask_attention = nn.Sequential(
            nn.Linear(512, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

        self.BiMamba2 = nn.Sequential(
                        nn.LayerNorm(512),
                        BiMamba(
                            d_model=512,
                            d_state=16,  
                            d_conv=4,    
                            expand=2,
                        ))

        self.group_ins_attention = nn.Sequential(
            nn.Linear(512, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )
        self.mask_ratio = mask_ratio
        # self.type = type

        self.apply(initialize_weights)

    def forward(self, x,first=False):
        if len(x.shape) == 2:
            x = x.expand(1, -1, -1)
        h_orgin = x.float()  # [B, n, in_dim]
        # Project to 512-dim before Mamba layers (supports any input dim)
        h_orgin = self._fc1(h_orgin)
        len_ins = h_orgin.shape[1]

        h_0 = self.BiMamba1[0](h_orgin)
        h_1 = self.BiMamba1[1](h_0)
        BiMamba1_h_orgin = h_1 + h_orgin

        #-Group-masking 
        BiMamba1_h = self.norm(BiMamba1_h_orgin) 
        A = self.mask_attention(BiMamba1_h) # [B, n, K]
        A = torch.transpose(A, 1, 2)
        A = F.softmax(A, dim=-1) # [B, K, n]
        instance_score = A.view(-1)
        sorted_scores, sorted_indices = torch.sort(instance_score, descending=True)
        n_masked = int(self.mask_ratio * len_ins) #0.2
        mask = torch.ones(len_ins, dtype=torch.bool)  # True
        # A zero mask ratio is a true no-masking control.  Keep at least one
        # instance only when a positive ratio actually requests masking.
        if n_masked > 0 and len_ins > 1:
            n_masked = min(n_masked, len_ins - 1)
            mask[sorted_indices[-n_masked:]] = False
        filtered_h = BiMamba1_h_orgin[:, mask, :]  


        filtered_h_0 = self.BiMamba2[0](filtered_h)
        filtered_h_1 = self.BiMamba2[1](filtered_h_0)
        BiMamba2_h = filtered_h_1 + filtered_h

        BiMamba2_h = self.norm(BiMamba2_h)
        A = self.group_ins_attention(BiMamba2_h) # [B, n, K]
        A = torch.transpose(A, 1, 2)
        A = F.softmax(A, dim=-1) # [B, K, n]
        BiMamba2_h = torch.bmm(A, BiMamba2_h) # [B, K, 512]

        return BiMamba2_h #

        
