"""
cggr/router.py — CGGRRouter: wraps the trained phi + normalizer into a
drop-in group router for the training loop.

route(h_all, raw_groups, k) -> [1, k, D]:
    score each group with s_g = sigmoid(phi(z_g)), hard-select top-k,
    return the selected group embeddings only.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from cggr.features import make_zg_from_groups, normalize_features  # noqa: E402


class CGGRRouter:
    """Stateless wrapper around a trained CGGRPredictor + normalizer stats."""

    def __init__(self, phi, mu: torch.Tensor, sd: torch.Tensor,
                 k: int = 3, expected_dim: int = 1536, device="cpu"):
        self.phi = phi
        self.mu = mu
        self.sd = sd
        self.k = k
        self.expected_dim = expected_dim
        self.device = device
        self.phi.to(device)
        self.phi.eval()
        self.mu = self.mu.to(device)
        self.sd = self.sd.to(device)

    @torch.no_grad()
    def scores(self, raw_groups: list[torch.Tensor],
               h_all: torch.Tensor | None = None) -> torch.Tensor:
        """Return s_g = sigmoid(phi(z_g)) for each group, shape [G].

        z_g = concat(raw_instance_stats, H_embedding_stats) when h_all is
        given; otherwise raw_instance_stats only.
        """
        z_raw = make_zg_from_groups(raw_groups, expected_dim=self.expected_dim)
        z = z_raw.to(self.device)
        if h_all is not None:
            G = h_all.shape[1]
            h = h_all[0]
            z_H = torch.cat([h.mean(0), h.max(0).values, h.std(0, unbiased=False)],
                            dim=-1).expand(G, -1)
            z = torch.cat([z, z_H.to(self.device)], dim=-1)
        z = normalize_features(z, self.mu, self.sd)
        logit = self.phi(z)
        return torch.sigmoid(logit).squeeze(-1)

    @torch.no_grad()
    def route(self, h_all: torch.Tensor,
              raw_groups: list[torch.Tensor]) -> torch.Tensor:
        """Select top-k groups by s_g; return [1, k, D] embeddings."""
        G = h_all.shape[1]
        k = min(self.k, G)
        if k <= 0 or G <= 1:
            return h_all
        s = self.scores(raw_groups, h_all=h_all)
        idx = torch.topk(s, k).indices.sort().values
        return h_all[:, idx, :]

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        torch.save(self.phi.state_dict(), os.path.join(path, "phi.pth"))
        torch.save({"mu": self.mu.cpu(), "sd": self.sd.cpu()},
                   os.path.join(path, "norm.pt"))
        in_dim = next(self.phi.parameters()).shape[-1]
        with open(os.path.join(path, "cfg.json"), "w") as f:
            json.dump({"k": self.k, "expected_dim": self.expected_dim,
                       "in_dim": int(in_dim)}, f)

    @classmethod
    def load(cls, path: str, device="cpu") -> "CGGRRouter":
        from cggr.predictor import CGGRPredictor
        cfg = json.load(open(os.path.join(path, "cfg.json")))
        in_dim = int(cfg.get("in_dim", cfg["expected_dim"] * 3))
        phi = CGGRPredictor(in_dim, hidden=256, dropout=0.1)
        phi.load_state_dict(torch.load(os.path.join(path, "phi.pth"),
                                       map_location=device, weights_only=True))
        norm = torch.load(os.path.join(path, "norm.pt"), map_location=device,
                          weights_only=True)
        return cls(phi, norm["mu"], norm["sd"], k=cfg["k"],
                   expected_dim=cfg["expected_dim"], device=device)
