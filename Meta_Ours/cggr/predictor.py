"""
cggr/predictor.py — Lightweight MLP phi(z_g) -> delta_g, the CGGR router.

Architecture: 2 hidden layers, width 256, ReLU, dropout 0.1.
Training: L2 loss, Adam lr=1e-3, batch 256, early stop 10 epochs.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


class CGGRPredictor(nn.Module):
    """phi(z_g) -> delta_g: lightweight MLP for contribution-grounded routing."""

    def __init__(self, in_dim: int, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self._reset()

    def _reset(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Return predicted score s_g = phi(z_g), shape [N, 1]."""
        return self.net(z)


def train_predictor(
    z_train: torch.Tensor,
    d_train: torch.Tensor,
    z_val: torch.Tensor | None = None,
    d_val: torch.Tensor | None = None,
    hidden: int = 256,
    lr: float = 1e-3,
    batch_size: int = 256,
    max_epochs: int = 200,
    patience: int = 10,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> CGGRPredictor:
    """Train phi(z_g) -> delta_g. Returns trained model."""
    torch.manual_seed(seed)
    in_dim = z_train.shape[-1]
    model = CGGRPredictor(in_dim, hidden=hidden).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    with torch.enable_grad():
        train_ds = TensorDataset(z_train.to(device), d_train.to(device))
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  generator=torch.Generator().manual_seed(seed))

        if z_val is not None and d_val is not None:
            z_val_d = z_val.to(device)
            d_val_d = d_val.to(device)
        else:
            z_val_d = d_val_d = None

        best_val_loss = float("inf")
        best_state = None
        stall = 0

        for epoch in range(max_epochs):
            model.train()
            for z_b, d_b in train_loader:
                opt.zero_grad()
                loss = loss_fn(model(z_b), d_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()

            if z_val_d is not None:
                model.eval()
                with torch.no_grad():
                    val_loss = loss_fn(model(z_val_d), d_val_d).item()
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                    stall = 0
                else:
                    stall += 1
                if stall >= patience:
                    break
            else:
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model: CGGRPredictor, z: torch.Tensor,
            device: torch.device) -> torch.Tensor:
    """Score all groups. Returns [N, 1] raw scores."""
    model.eval()
    return model(z.to(device)).cpu()


def make_topk_labels(delta: torch.Tensor, k: int = 3,
                     group_counts: torch.Tensor | None = None) -> torch.Tensor:
    """Binary labels: 1 if the group is in the top-k by delta_g, else 0.

    When delta concatenates several slides' groups, pass group_counts (the
    number of groups per slide) so the top-k is computed per slide.
    """
    if group_counts is None:
        group_counts = torch.tensor([delta.shape[0]])
    labels = torch.zeros(delta.shape[0], dtype=torch.float32)
    off = 0
    for n in group_counts.tolist():
        seg = delta[off:off + n]
        if n > k:
            thr = torch.topk(seg.flatten(), k).values[-1]
            labels[off:off + n] = (seg.flatten() >= thr).float()
        else:
            labels[off:off + n] = 1.0
        off += n
    return labels


def train_topk_classifier(
    z_train: torch.Tensor,
    d_train: torch.Tensor,
    z_val: torch.Tensor | None = None,
    d_val: torch.Tensor | None = None,
    k: int = 3,
    train_counts: torch.Tensor | None = None,
    val_counts: torch.Tensor | None = None,
    hidden: int = 256,
    lr: float = 1e-3,
    batch_size: int = 256,
    max_epochs: int = 200,
    patience: int = 10,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> CGGRPredictor:
    """Train phi(z_g) -> P(group in top-k delta_g) with BCE.

    Returns a CGGRPredictor whose raw output is the probability logit; use
    sigmoid at inference as the selection score.
    """
    torch.manual_seed(seed)
    in_dim = z_train.shape[-1]
    model = CGGRPredictor(in_dim, hidden=hidden).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    with torch.enable_grad():
        ytr = make_topk_labels(d_train, k, group_counts=train_counts)
        train_ds = TensorDataset(z_train.to(device), ytr.to(device))
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  generator=torch.Generator().manual_seed(seed))

        if z_val is not None and d_val is not None:
            z_val_d = z_val.to(device)
            y_val_d = make_topk_labels(d_val, k, group_counts=val_counts).to(device)
        else:
            z_val_d = y_val_d = None

        best_val_loss = float("inf")
        best_state = None
        stall = 0

        for epoch in range(max_epochs):
            model.train()
            for z_b, y_b in train_loader:
                opt.zero_grad()
                loss = loss_fn(model(z_b), y_b.unsqueeze(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()

            if z_val_d is not None:
                model.eval()
                with torch.no_grad():
                    val_loss = loss_fn(model(z_val_d), y_val_d.unsqueeze(-1)).item()
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {k_: v.clone() for k_, v in model.state_dict().items()}
                    stall = 0
                else:
                    stall += 1
                if stall >= patience:
                    break
            else:
                best_state = {k_: v.clone() for k_, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
    return model