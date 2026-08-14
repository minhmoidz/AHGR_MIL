import torch
import torch.nn as nn


class CrossGroupAttention(nn.Module):
    """Lightweight self-attention between group representations before CSS aggregation.

    Allows groups to share context with each other before reweighting, which
    helps the downstream CSS select more informative super tokens.
    Pre-norm + residual; ~2M params at embed_dim=512, num_heads=4.
    """

    def __init__(self, embed_dim=512, num_heads=4, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, all_h):
        """
        all_h : list of G tensors, each [1, 1, embed_dim]
        returns: list of G tensors, each [1, 1, embed_dim]
        """
        if len(all_h) <= 1:
            return all_h
        h_stacked = torch.cat(all_h, dim=1)           # [1, G, D]
        h_attn, _ = self.attn(
            self.norm(h_stacked), self.norm(h_stacked), self.norm(h_stacked)
        )
        h_out = h_stacked + self.dropout(h_attn)       # residual, [1, G, D]
        return [h_out[:, i:i+1, :] for i in range(len(all_h))]


class CrossGroupAttentionWithCLS(nn.Module):
    """Cross-Group Attention with a Global CLS Token.
    
    The CLS token collects global information across all group representations.
    Returns both the processed group representations and the CLS token output.
    """

    def __init__(self, embed_dim=512, num_heads=4, dropout=0.1):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.norm = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, all_h):
        """
        all_h : list of G tensors, each [1, 1, embed_dim]
        returns: (list of G tensors, cls_out tensor [1, 1, embed_dim])
        """
        if len(all_h) == 0:
            return all_h, self.cls_token
            
        h_stacked = torch.cat(all_h, dim=1)           # [1, G, D]
        
        # Expand CLS token to batch size
        cls_t = self.cls_token.expand(h_stacked.size(0), -1, -1) # [1, 1, D]
        
        x = torch.cat([cls_t, h_stacked], dim=1)      # [1, 1+G, D]
        
        x_norm = self.norm(x)
        x_attn, _ = self.attn(x_norm, x_norm, x_norm)
        x_out = x + self.dropout(x_attn)              # residual, [1, 1+G, D]
        
        cls_out = x_out[:, 0:1, :]                    # [1, 1, D]
        h_out = x_out[:, 1:, :]                       # [1, G, D]
        
        return [h_out[:, i:i+1, :] for i in range(len(all_h))], cls_out
