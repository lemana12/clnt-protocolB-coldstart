"""SGL: Self-supervised Graph Learning for Recommendation (Wu et al., SIGIR 2021).

Implements edge-dropout (ED) views + InfoNCE (corrected other-view form).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lightgcn import LightGCN


def dropout_adj(adj: torch.Tensor, drop_ratio: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """Randomly drop edges of a coalesced sparse COO adjacency."""
    if drop_ratio <= 0:
        return adj
    idx = adj.indices()
    val = adj.values()
    n = val.numel()
    keep = torch.rand(n, device=val.device, generator=generator) > drop_ratio
    if keep.sum() == 0:
        # keep at least one edge
        keep[0] = True
    new = torch.sparse_coo_tensor(idx[:, keep], val[keep], adj.size()).coalesce()
    return new


def info_nce(z1: torch.Tensor, z2: torch.Tensor, tau: float = 0.2) -> torch.Tensor:
    """Corrected InfoNCE: positives z1·z2; negatives other rows of z2."""
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    logits = z1 @ z2.t() / tau
    labels = torch.arange(z1.size(0), device=z1.device)
    return F.cross_entropy(logits, labels)


class SGL(LightGCN):
    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int = 64,
        n_layers: int = 3,
        drop_ratio: float = 0.1,
        tau: float = 0.2,
        lambda_cl: float = 0.1,
    ):
        super().__init__(n_users, n_items, embedding_dim, n_layers)
        self.drop_ratio = drop_ratio
        self.tau = tau
        self.lambda_cl = lambda_cl

    def contrastive_loss(
        self,
        adj: torch.Tensor,
        users_idx: torch.Tensor,
        items_idx: torch.Tensor,
    ) -> torch.Tensor:
        adj1 = dropout_adj(adj, self.drop_ratio)
        adj2 = dropout_adj(adj, self.drop_ratio)
        u1, i1 = self.propagate(adj1)
        u2, i2 = self.propagate(adj2)
        loss_u = info_nce(u1[users_idx], u2[users_idx], self.tau)
        loss_i = info_nce(i1[items_idx], i2[items_idx], self.tau)
        return 0.5 * (loss_u + loss_i)
