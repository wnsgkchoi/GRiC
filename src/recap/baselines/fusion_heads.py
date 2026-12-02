"""Fusion heads for the co-trained method-family reconstructions."""

import torch
from torch import nn


class FHGnnHead(nn.Module):
    """FH-GNN adaptive/additive fusion: fx = tau(W_b*F + b_b); P = mlp(W_F*fx + W_G*hG + b).

    hG is the pooled graph embedding and F is the molecular-feature block."""

    def __init__(self, emb_dim, man_dim, hidden=128, fuse=128):
        super().__init__()
        self.fp_enc = nn.Sequential(nn.Linear(man_dim, hidden), nn.ReLU())  # fx = τ(W_β F + b)
        self.w_f = nn.Linear(hidden, fuse)  # W_F · fx
        self.w_g = nn.Linear(emb_dim, fuse)  # W_G · hG
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(fuse, fuse), nn.ReLU(), nn.Linear(fuse, 1))

    def forward(self, h, m):
        fx = self.fp_enc(m)
        return self.head(self.w_f(fx) + self.w_g(h))


class AddGnnHead(nn.Module):
    """Add-GNN operator-level additive attention over the graph and manual tokens.

    The published Add-GNN layer applies additive attention during message passing over
    neighboring node and edge features, then combines the graph representation with RDKit
    descriptors. This head only reconstructs the modality-fusion operator:
    score_i = v^T tanh(t_i) over two projected modality tokens, softmax-weighted sum, MLP head."""

    def __init__(self, emb_dim, man_dim, d=128):
        super().__init__()
        self.g_proj = nn.Linear(emb_dim, d)
        self.m_proj = nn.Sequential(nn.Linear(man_dim, d), nn.ReLU())
        self.att = nn.Linear(d, 1)  # v in vᵀ tanh(t)
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, h, m):
        tg, tm = self.g_proj(h), self.m_proj(m)
        scores = torch.cat([self.att(torch.tanh(tg)), self.att(torch.tanh(tm))], dim=1)  # (N,2)
        a = torch.softmax(scores, dim=1)
        fused = a[:, :1] * tg + a[:, 1:] * tm
        return self.head(fused)


class MlfgnnHead(nn.Module):
    """MLFGNN reconstruction interaction/cross attention fusion of graph and fingerprint tokens.

    The local GAT backbone supplies the graph token. Multi-head attention combines
    it with the projected molecular-feature token."""

    def __init__(self, emb_dim, man_dim, d=128, heads=4):
        super().__init__()
        self.g_proj = nn.Linear(emb_dim, d)
        self.m_proj = nn.Sequential(nn.Linear(man_dim, d), nn.ReLU())
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, h, m):
        tokens = torch.stack([self.g_proj(h), self.m_proj(m)], dim=1)  # (N, 2, d)
        out, _ = self.attn(tokens, tokens, tokens)
        return self.head(out.mean(dim=1))
