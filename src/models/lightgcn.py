"""LightGCN encoder (He et al., SIGIR 2020)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LightGCN(nn.Module):
    def __init__(self, n_users: int, n_items: int, embedding_dim: int = 64, n_layers: int = 3):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        self.user_emb = nn.Embedding(n_users, embedding_dim)
        self.item_emb = nn.Embedding(n_items, embedding_dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)

    def get_ego(self) -> torch.Tensor:
        return torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)

    def propagate(self, adj: torch.Tensor, x: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if x is None:
            x = self.get_ego()
        outs = [x]
        for _ in range(self.n_layers):
            x = torch.sparse.mm(adj, x)
            outs.append(x)
        out = torch.stack(outs, dim=0).mean(0)
        return out[: self.n_users], out[self.n_users :]

    def forward(self, adj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.propagate(adj)

    @staticmethod
    def bpr_loss(users: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
        pos_scores = (users * pos).sum(-1)
        neg_scores = (users * neg).sum(-1)
        return -F.logsigmoid(pos_scores - neg_scores).mean()

    def reg_loss(self, users_idx: torch.Tensor, pos_idx: torch.Tensor, neg_idx: torch.Tensor) -> torch.Tensor:
        u = self.user_emb(users_idx)
        i = self.item_emb(pos_idx)
        j = self.item_emb(neg_idx)
        return (u.norm(2).pow(2) + i.norm(2).pow(2) + j.norm(2).pow(2)) / (2.0 * users_idx.size(0))
