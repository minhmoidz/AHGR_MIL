"""
mock_gmmamba.py — Minimal CPU stubs for GMMamba pipeline components.

Replaces the server-only CSS_block / IMM_block / ClassMultiMILTransformer / Memory
so that core_ours.py train_function can be exercised locally without the full
GMMamba codebase.

Components:
    MockIMM:          [1,N,D_in] → [1,1,D_out] via mean-pool + linear
    MockCSS:          stoken_forward([1,G,1,D_out]) → [1,G,D_out]
    MockClassifier:   [1,G,D_out] → {logits, Y_prob, Y_hat}
    MockMemory:       drop-in for GMMamba Memory

None of these have any real inductive bias — they just produce the right shapes
and support gradient flow for testing.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── IMM stub ──────────────────────────────────────────────────────────────────
class MockIMM(nn.Module):
    """Replaces basedmodel (BiMamba block).
    Input:  x [1, N, D_in]   (one group's patch features)
    Output: h [1, 1, D_out]  (group embedding)
    """
    def __init__(self, d_in: int = 1536, d_out: int = 512):
        super().__init__()
        self.proj = nn.Linear(d_in, d_out)

    def forward(self, x, first=True):
        # x: [1, N, D_in]  (GMMamba convention: first=True means fresh group)
        B, N, D = x.shape
        h = self.proj(x).mean(dim=1, keepdim=True)  # [1, 1, D_out]
        return h


# ── CSS stub ──────────────────────────────────────────────────────────────────
class MockCSS(nn.Module):
    """Replaces super_token_model (CSS_block).
    stoken_forward([1, G, 1, D]) → [1, G, D]
    """
    def __init__(self, d: int = 512):
        super().__init__()
        self.norm = nn.LayerNorm(d)

    def stoken_forward(self, x):
        # x: [1, G, 1, D]
        x = x.squeeze(2)            # [1, G, D]
        return self.norm(x)         # [1, G, D]


# ── Classifier stub ───────────────────────────────────────────────────────────
class MockClassifier(nn.Module):
    """Replaces ClassMultiMILTransformer.
    Input:  [1, G, D]
    Output: dict(logits, Y_prob, Y_hat)
    """
    def __init__(self, d: int = 512, n_classes: int = 2):
        super().__init__()
        self.attn = nn.Linear(d, 1)
        self.head = nn.Linear(d, n_classes)

    def forward(self, x):
        # x: [1, G, D]
        w = F.softmax(self.attn(x), dim=1)     # [1, G, 1]
        bag = (w * x).sum(dim=1)               # [1, D]
        logits = self.head(bag)                # [1, n_classes]
        Y_prob = F.softmax(logits, dim=-1)     # [1, n_classes]
        Y_hat  = logits.argmax(dim=-1)         # [1]
        return dict(logits=logits, Y_prob=Y_prob, Y_hat=Y_hat)


# ── Memory stub ───────────────────────────────────────────────────────────────
class MockMemory:
    """Drop-in for GMMamba Memory object used in core_ours.py."""
    def __init__(self):
        self.msg_states = []

    def clear_memory(self):
        self.msg_states = []
