"""SimGCL: Simple Graph Contrastive Learning (Yu et al., SIGIR 2022).

Noise-based augmentation on embeddings (no graph dropout) + InfoNCE.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .lightgcn import LightGCN
from .sgl import info_nce


class SimGCL(LightGCN):
    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int = 64,
        n_layers: int = 3,
        noise_eps: float = 0.1,
        tau: float = 0.2,
        lambda_cl: float = 0.1,
    ):
        super().__init__(n_users, n_items, embedding_dim, n_layers)
        self.noise_eps = noise_eps
        self.tau = tau
        self.lambda_cl = lambda_cl

    def _noise(self, x: torch.Tensor) -> torch.Tensor:
        # SimGCL: random noise with same shape, L2-normalized direction * eps * ||x||
        random = torch.rand_like(x)
        noise = F.normalize(random, dim=1) * self.noise_eps
        # sign aligned with x (paper)
        noise = torch.sign(x) * noise.abs()
        return x + noise

    def propagate_noise(self, adj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.get_ego()
        outs = [x]
        for _ in range(self.n_layers):
            x = torch.sparse.mm(adj, x)
            x = self._noise(x)
            outs.append(x)
        out = torch.stack(outs, dim=0).mean(0)
        return out[: self.n_users], out[self.n_users :]

    def contrastive_loss(
        self,
        adj: torch.Tensor,
        users_idx: torch.Tensor,
        items_idx: torch.Tensor,
    ) -> torch.Tensor:
        u1, i1 = self.propagate_noise(adj)
        u2, i2 = self.propagate_noise(adj)
        return 0.5 * (
            info_nce(u1[users_idx], u2[users_idx], self.tau)
            + info_nce(i1[items_idx], i2[items_idx], self.tau)
        )
