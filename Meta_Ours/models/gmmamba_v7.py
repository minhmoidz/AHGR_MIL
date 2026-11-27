"""
GMMamba V7: Mathematically-corrected EAAR with SOTA projection
═══════════════════════════════════════════════════════════════

Fixes vs V5:
1. EAARv2: W = softmax(attn_logits + alpha*H, dim=1) → valid probability distribution
   Scale-back: h_rw = h * (W*N) so average patch weight stays at 1.0
   V5 additive form W = A*(1+alpha*H) was not normalized: sum > 1 → magnitude drift
2. SOTA projection: Linear(in_dim, d_model) → ReLU → Dropout
   No LayerNorm before projection, no GELU. Matches CLAM/TransMIL/MambaMIL.
   V5 'gradual' had LayerNorm + double-GELU + 47.5% cumulative dropout.
3. l2_norm_input=True by default — normalizes raw features before projection
4. eaar_alpha=0.5 default — within empirically validated range [0.5, 0.8]
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


_HILBERT_LUT = None
_HILBERT_P = 8


def _xy2d_hilbert(n, x, y):
    d = 0
    s = n // 2
    while s > 0:
        rx = 1 if (x & s) > 0 else 0
        ry = 1 if (y & s) > 0 else 0
        d += s * s * ((3 * rx) ^ ry)
        if ry == 0:
            if rx == 1:
                x = s - 1 - x
                y = s - 1 - y
            x, y = y, x
        s //= 2
    return d


def _build_hilbert_lut():
    global _HILBERT_LUT
    grid_size = 2 ** _HILBERT_P
    lut = np.zeros((grid_size, grid_size), dtype=np.int32)
    for x in range(grid_size):
        for y in range(grid_size):
            lut[x, y] = _xy2d_hilbert(grid_size, x, y)
    _HILBERT_LUT = lut


def hilbert_sort(coords_2d):
    global _HILBERT_LUT
    if _HILBERT_LUT is None:
        _build_hilbert_lut()
    c = coords_2d.float().cpu().numpy()
    c_norm = c - c.min(0)
    c_max = c_norm.max(0) + 1e-6
    c_norm = c_norm / c_max
    grid_size = 2 ** _HILBERT_P
    coords_int = (c_norm * (grid_size - 1)).astype(np.int32).clip(0, grid_size - 1)
    distances = _HILBERT_LUT[coords_int[:, 0], coords_int[:, 1]]
    return torch.from_numpy(np.argsort(distances))


class BiMamba(nn.Module):
    def __init__(self, d_model=512, d_state=16, d_conv=4, expand=2):
        super().__init__()
        from mamba_ssm import Mamba
        self.fwd = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.bwd = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, x):
        return self.fwd(x) + self.bwd(x.flip(1)).flip(1)


class HSSBiMamba(nn.Module):
    def __init__(self, d_model=512):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.bimamba = BiMamba(d_model)
        self.hss_gate = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, d_model),
            nn.Sigmoid()
        )

    def forward(self, x):
        mamba_out = self.bimamba(self.norm(x))
        gate = self.hss_gate(mamba_out)
        return x + gate * mamba_out


class GatedAttentionPool(nn.Module):
    def __init__(self, d_model=512, d_attn=128):
        super().__init__()
        self.attn_a = nn.Linear(d_model, d_attn)
        self.attn_b = nn.Linear(d_model, d_attn)
        self.attn_c = nn.Linear(d_attn, 1)

    def forward(self, x):
        a = torch.tanh(self.attn_a(x))
        b = torch.sigmoid(self.attn_b(x))
        attn = self.attn_c(a * b)
        attn = F.softmax(attn.transpose(1, 2), dim=-1)
        pooled = torch.bmm(attn, x)
        return pooled.squeeze(1), attn.squeeze(1)


class EAARv2Block(nn.Module):
    """
    EAAR v2: softmax-space entropy reweighting.

    W = softmax(attn_logits + alpha * H_norm, dim=1)   # valid dist: sum(W)=1
    h_rw = h * (W * N)                                  # scale-back: E[W*N]=1

    V5 used W = A*(1+alpha*H) which is un-normalized (sum != 1),
    causing feature magnitude to drift with bag size N.
    """
    def __init__(self, d_model=512, alpha=0.5):
        super().__init__()
        self.alpha = alpha
        self.attention = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.instance_classifier = nn.Linear(d_model, 1)

    def forward(self, h):
        B, N, D = h.shape
        attn_logits = self.attention(h)              # [B, N, 1]

        p = torch.sigmoid(self.instance_classifier(h))  # [B, N, 1]
        p_safe = p.clamp(1e-7, 1 - 1e-7)
        H_norm = (-p_safe * torch.log(p_safe) - (1 - p_safe) * torch.log(1 - p_safe)) / math.log(2)

        W = F.softmax(attn_logits + self.alpha * H_norm, dim=1)  # sums to 1
        h_rw = h * (W * N)   # average weight = 1, selected patches amplified

        return h_rw, W.squeeze(-1), H_norm.squeeze(-1), p.squeeze(-1)


class GMMambaV7(nn.Module):
    def __init__(self, in_dim=512, n_classes=2, d_model=512,
                 noise_sigma=0.05, dropout=0.25,
                 use_hilbert=True, use_hss=True,
                 eaar_alpha=0.5, l2_norm_input=True, slide_norm=False):
        super().__init__()
        self.n_classes = n_classes
        self.noise_sigma = noise_sigma
        self.use_hilbert = use_hilbert
        self.use_hss = use_hss
        self.l2_norm_input = l2_norm_input
        self.slide_norm = slide_norm
        self._hilbert_cache = {}

        # SOTA projection: Linear → ReLU → Dropout (no LN before, no GELU)
        self.fc1 = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        if use_hss:
            self.mamba1 = HSSBiMamba(d_model)
            self.mamba2 = HSSBiMamba(d_model)
        else:
            self.norm1 = nn.LayerNorm(d_model)
            self.mamba1_raw = BiMamba(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.mamba2_raw = BiMamba(d_model)

        self.eaar = EAARv2Block(d_model=d_model, alpha=eaar_alpha)
        # Normalize EAAR output: W*N scale-back can amplify selected patches by 10-100x,
        # saturating tanh/sigmoid in GatedAttentionPool and collapsing its gradients.
        # LayerNorm preserves relative ranking (which patches are selected) as z-scores.
        self.eaar_norm = nn.LayerNorm(d_model)
        self.pool = GatedAttentionPool(d_model, d_attn=128)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, n_classes)

        self._init_weights()

    def _init_weights(self):
        skip_keywords = ('mamba1.bimamba', 'mamba2.bimamba',
                         'mamba1_raw', 'mamba2_raw', 'fwd', 'bwd')
        for name, m in self.named_modules():
            if any(kw in name for kw in skip_keywords):
                continue
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

    def _get_hilbert_order(self, coords):
        N = coords.shape[0]
        c = coords.float().cpu()
        cache_key = (N, hash(c.numpy().tobytes()))
        if cache_key not in self._hilbert_cache:
            self._hilbert_cache[cache_key] = hilbert_sort(c)
        return self._hilbert_cache[cache_key]

    def precompute_hilbert(self, dataloader, device):
        for coords_b, data, label, _ in dataloader:
            coords = coords_b.squeeze(0)
            if coords.dim() == 3:
                coords = coords.squeeze(0)
            self._get_hilbert_order(coords)

    def _noise(self, x):
        if self.training and self.noise_sigma > 0:
            return x + torch.randn_like(x) * self.noise_sigma
        return x

    def forward(self, features, coords=None):
        if features.dim() == 2:
            features = features.unsqueeze(0)
        B, N, D = features.shape

        x = features.float()
        if self.slide_norm:
            mean = x.mean(dim=1, keepdim=True)
            std = x.std(dim=1, keepdim=True) + 1e-6
            x = (x - mean) / std
        if self.l2_norm_input:
            x = F.normalize(x, p=2, dim=-1)
        h = self.fc1(x)

        if self.use_hilbert and coords is not None and N > 3:
            c = coords.squeeze(0) if coords.dim() == 3 else coords
            c = c.squeeze(0) if c.dim() == 3 else c
            order = self._get_hilbert_order(c).to(h.device)
            h = h[:, order, :]

        h = self._noise(h)

        if self.use_hss:
            h1 = self.mamba1(h)
        else:
            h1 = self.mamba1_raw(self.norm1(h)) + h

        h_eaar, eaar_W, eaar_H, inst_p = self.eaar(h1)
        h_eaar = self.eaar_norm(h_eaar)

        if self.use_hss:
            h2 = self.mamba2(h_eaar)
        else:
            h2 = self.mamba2_raw(self.norm2(h_eaar)) + h_eaar

        slide_feat, attn_weights = self.pool(h2)
        logits = self.classifier(self.drop(slide_feat))

        Y_prob = F.softmax(logits, dim=1)
        Y_hat = torch.argmax(logits, dim=1)

        return {
            'logits': logits,
            'Y_prob': Y_prob,
            'Y_hat': Y_hat,
            'attn': attn_weights,
            'eaar_W': eaar_W,
            'eaar_H': eaar_H,
            'inst_p': inst_p,
        }
