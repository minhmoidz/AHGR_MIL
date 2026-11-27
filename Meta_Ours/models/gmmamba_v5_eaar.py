"""
GMMamba V5 (EAAR-Mamba): Entropy-Aware Attention Reweighting Mamba
═══════════════════════════════════════════════════════════════════

Final paper-track variant used in this repository.

Design principle: replace hard patch removal with soft uncertainty-aware
reweighting. EAAR preserves all patches and modulates attention-derived
instance weights using entropy from a weakly supervised pseudo instance
classifier.

Architecture:
  Input [N, D]
    → fc1: LayerNorm(D) → Linear(D, 512) → GELU → Dropout
    → Hilbert curve sort (optional spatial sequence alignment)
    → HSS-BiMamba1 (Hidden State Suppression + bidirectional Mamba)
    → EAAR Block:
        -> A = Softmax(Attention(h))
        -> P = Sigmoid(PseudoInstanceClassifier(h))
        -> H = NormalizedEntropy(P)
        -> W = A * (1 + alpha * H)  # additive, not re-normalized
        -> h_reweighted = h * W
    → HSS-BiMamba2
    → Gated Attention Pooling → slide feature [1, 512]
    → Classifier → [1, n_classes]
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


class EAARBlock(nn.Module):
    """
    Entropy-Aware Attention Reweighting block.
    """
    def __init__(self, d_model=512, alpha=1.0, reweight_type='additive'):
        super().__init__()
        self.alpha = alpha
        self.reweight_type = reweight_type

        self.attention = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

        self.instance_classifier = nn.Linear(d_model, 1)

        if self.reweight_type == 'gated':
            self.gate = nn.Sequential(
                nn.Linear(2, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
                nn.Sigmoid()
            )

    def forward(self, h):
        attn_logits = self.attention(h)
        A = F.softmax(attn_logits, dim=1)

        p_logits = self.instance_classifier(h)
        p = torch.sigmoid(p_logits)

        eps = 1e-7
        p_safe = torch.clamp(p, eps, 1.0 - eps)
        entropy = -p_safe * torch.log(p_safe) - (1 - p_safe) * torch.log(1 - p_safe)
        H_norm = entropy / math.log(2)

        if self.reweight_type == 'additive':
            W = A * (1.0 + self.alpha * H_norm)
        elif self.reweight_type == 'exponential':
            W = A * torch.exp(self.alpha * H_norm)
        elif self.reweight_type == 'softmax':
            W = F.softmax(attn_logits + self.alpha * H_norm, dim=1)
        elif self.reweight_type == 'gated':
            concat_features = torch.cat([A, H_norm], dim=-1)
            gate_val = self.gate(concat_features)
            W = A * (1.0 + self.alpha * gate_val)
        else:
            W = A

        h_reweighted = h * W

        return h_reweighted, A.squeeze(-1), H_norm.squeeze(-1), p.squeeze(-1)

class GroupEAARBlock(nn.Module):
    """
    Group-level EAAR: reweight spatial groups của patches.
    Spatial grouping dựa trên Hilbert-sorted sequence (chunking đều).
    Boost groups có entropy cao (hard/uncertain) — likely micro-metastasis.
    Suppress groups có entropy thấp (easy) — obvious normal/tumor.
    """
    def __init__(self, d_model=512, n_groups=10, alpha=0.5):
        super().__init__()
        self.n_groups = n_groups
        self.alpha = alpha
        self.attn_a = nn.Linear(d_model, 128)
        self.attn_b = nn.Linear(d_model, 128)
        self.attn_c = nn.Linear(128, 1)
        self.group_cls = nn.Linear(d_model, 1)

    def forward(self, h):
        B, N, D = h.shape
        K = self.n_groups

        # Pad N lên bội số của K
        pad = (K - N % K) % K
        if pad > 0:
            h = F.pad(h, (0, 0, 0, pad))
        N_pad = h.shape[1]
        chunk = N_pad // K

        # Group embedding: mean pool mỗi spatial chunk
        g = h.reshape(B, K, chunk, D).mean(2)   # [B, K, D]

        # Group attention logit (Gated Attention style)
        a_logit = self.attn_c(
            torch.tanh(self.attn_a(g)) * torch.sigmoid(self.attn_b(g))
        )  # [B, K, 1]

        # Group entropy từ pseudo-instance classifier
        p = torch.sigmoid(self.group_cls(g))     # [B, K, 1]
        p_s = p.clamp(1e-7, 1 - 1e-7)
        H = (-p_s * torch.log(p_s) - (1 - p_s) * torch.log(1 - p_s)) / math.log(2)

        # Softmax-space reweighting (normalized, scale-back)
        W = F.softmax(a_logit + self.alpha * H, dim=1) * K   # [B, K, 1], mean=1

        # Broadcast: nhân weight của group về lại từng patch
        W_bc = W.unsqueeze(2).expand(B, K, chunk, 1)
        h_rw = (h.reshape(B, K, chunk, D) * W_bc).reshape(B, N_pad, D)

        return h_rw[:, :N, :], W.squeeze(-1)    # [B, N, D], [B, K]


class GMMambaV5(nn.Module):
    def __init__(self, in_dim=512, n_classes=2, d_model=512,
                 noise_sigma=0.05, dropout=0.25,
                 use_hilbert=True, use_hss=True,
                 eaar_alpha=1.0, eaar_type='additive',
                 use_group_eaar=False, group_eaar_alpha=0.5, n_groups=10,
                 use_sparse_head=False, sparse_tau=0.25, sparse_beta=0.5, sparse_topk=16,
                 sparse_mode='global_lse', sparse_window=64, sparse_region_topk=4,
                 l2_norm_input=False, input_projector='linear', projector_rank=128, projector_dropout=0.35,
                 slide_norm=False):
        super().__init__()
        if sparse_mode not in ('global_lse', 'local_lse', 'multi_local_lse'):
            raise ValueError(f'Unknown sparse_mode: {sparse_mode}')
        self.n_classes = n_classes
        self.noise_sigma = noise_sigma
        self.use_hilbert = use_hilbert
        self.use_hss = use_hss
        self.use_sparse_head = use_sparse_head
        self.sparse_tau = sparse_tau
        self.sparse_beta = sparse_beta
        self.sparse_topk = sparse_topk
        self.sparse_mode = sparse_mode
        self.sparse_window = sparse_window
        self.sparse_region_topk = sparse_region_topk
        self.l2_norm_input = l2_norm_input
        self.slide_norm = slide_norm

        self._hilbert_cache = {}

        if input_projector == 'sota':
            # SOTA-style projection (matches CLAM, TransMIL, MambaMIL):
            # Linear → ReLU → Dropout — NO LayerNorm before projection.
            # All top MIL models use this exact pattern.
            self.fc1 = nn.Sequential(
                nn.Linear(in_dim, d_model),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
        elif input_projector == 'sota_gradual' and in_dim > d_model:
            # SOTA-style gradual projection (no LayerNorm before, ReLU):
            mid_dim = (in_dim + d_model) // 2  # e.g. 2048→1280→512
            self.fc1 = nn.Sequential(
                nn.Linear(in_dim, mid_dim),
                nn.ReLU(),
                nn.Dropout(projector_dropout),
                nn.Linear(mid_dim, d_model),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
        elif input_projector == 'gradual' and in_dim > d_model:
            # Gradual multi-layer projection: avoids destructive single-step
            # compression (e.g. 2048→512 = 4:1). Instead, each layer compresses
            # at most ~2:1, preserving more information across the bottleneck.
            mid_dim = (in_dim + d_model) // 2  # e.g. 2048→1280→512
            self.fc1 = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, mid_dim),
                nn.GELU(),
                nn.Dropout(projector_dropout),
                nn.Linear(mid_dim, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        elif input_projector == 'low_rank' and in_dim > d_model:
            self.fc1 = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, projector_rank),
                nn.GELU(),
                nn.Dropout(projector_dropout),
                nn.Linear(projector_rank, d_model),
            )
        else:
            self.fc1 = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        if input_projector == 'frozen_random':
            for p in self.fc1.parameters():
                p.requires_grad = False

        if use_hss:
            self.mamba1 = HSSBiMamba(d_model)
            self.mamba2 = HSSBiMamba(d_model)
        else:
            self.norm1 = nn.LayerNorm(d_model)
            self.mamba1_raw = BiMamba(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.mamba2_raw = BiMamba(d_model)

        self.eaar = EAARBlock(d_model=d_model, alpha=eaar_alpha, reweight_type=eaar_type)

        self.use_group_eaar = use_group_eaar
        if self.use_group_eaar:
            self.group_eaar = GroupEAARBlock(d_model=d_model, n_groups=n_groups, alpha=group_eaar_alpha)

        self.pool = GatedAttentionPool(d_model, d_attn=128)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, n_classes)
        self.sparse_classifier = nn.Linear(d_model, 1)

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
            if coords.dim() == 3: coords = coords.squeeze(0)
            self._get_hilbert_order(coords)

    def _noise(self, x):
        if self.training and self.noise_sigma > 0:
            return x + torch.randn_like(x) * self.noise_sigma
        return x

    def _topk_lse(self, logits, k):
        k = min(max(1, k), logits.shape[1])
        topk_logits = torch.topk(logits, k, dim=1).values
        return self.sparse_tau * torch.logsumexp(topk_logits / self.sparse_tau, dim=1) - self.sparse_tau * math.log(k)

    def _local_sparse_score_for_window(self, sparse_logits, window):
        B, N = sparse_logits.shape
        window = min(max(1, window), N)
        region_scores = []
        for start in range(0, N, window):
            region_scores.append(self._topk_lse(sparse_logits[:, start:start + window], self.sparse_topk))
        return torch.stack(region_scores, dim=1)

    def _local_sparse_score(self, sparse_logits):
        region_scores = self._local_sparse_score_for_window(sparse_logits, self.sparse_window)
        sparse_score = self._topk_lse(region_scores, self.sparse_region_topk)
        return sparse_score, region_scores

    def _multi_local_sparse_score(self, sparse_logits):
        region_scores = torch.cat([
            self._local_sparse_score_for_window(sparse_logits, 32),
            self._local_sparse_score_for_window(sparse_logits, 64),
        ], dim=1)
        sparse_score = self._topk_lse(region_scores, self.sparse_region_topk)
        return sparse_score, region_scores

    def forward(self, features, coords=None):
        if features.dim() == 2:
            features = features.unsqueeze(0)
        B, N, D = features.shape

        x = features.float()
        if self.slide_norm:
            # Standardize across patches (N dimension) per slide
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

        h_eaar, eaar_A, eaar_H, inst_p = self.eaar(h1)

        if self.use_hss:
            h2 = self.mamba2(h_eaar)
        else:
            h2 = self.mamba2_raw(self.norm2(h_eaar)) + h_eaar

        group_W = None
        if self.use_group_eaar:
            h2, group_W = self.group_eaar(h2)

        slide_feat, attn_weights = self.pool(h2)

        logits = self.classifier(self.drop(slide_feat))
        sparse_logits = self.sparse_classifier(h2).squeeze(-1)
        sparse_score = torch.zeros(B, device=h2.device)
        sparse_region_scores = sparse_logits.new_zeros(B, 0)
        if self.use_sparse_head:
            if self.sparse_mode == 'local_lse':
                sparse_score, sparse_region_scores = self._local_sparse_score(sparse_logits)
            elif self.sparse_mode == 'multi_local_lse':
                sparse_score, sparse_region_scores = self._multi_local_sparse_score(sparse_logits)
            else:
                sparse_score = self._topk_lse(sparse_logits, self.sparse_topk)
            logits = logits.clone()
            logits[:, 1] = logits[:, 1] + self.sparse_beta * sparse_score

        Y_prob = F.softmax(logits, dim=1)
        Y_hat = torch.argmax(logits, dim=1)

        return {
            'logits': logits,
            'Y_prob': Y_prob,
            'Y_hat': Y_hat,
            'attn': attn_weights,
            'eaar_A': eaar_A,
            'eaar_H': eaar_H,
            'inst_p': inst_p,
            'group_W': group_W,
            'sparse_logits': sparse_logits,
            'sparse_score': sparse_score,
            'sparse_region_scores': sparse_region_scores
        }
