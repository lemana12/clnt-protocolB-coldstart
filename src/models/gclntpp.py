"""GCLNT++: improvements over faithful GCLNT for cold-start.

I1: degree-/cold-aware noise (stronger on low-degree & designated cold nodes)
I3: popularity-debiased contrastive (down-weight high-degree nodes in CL)
Optional: SimGCL-style noise view (no edge dropout) for low-degree safety
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .gclnt import GCLNT
from .sgl import dropout_adj, info_nce


class GCLNTPP(GCLNT):
    def __init__(
        self,
        *args,
        cold_noise_boost: float = 2.0,
        degree_noise: bool = True,
        debias_cl: bool = True,
        simgcl_view: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.cold_noise_boost = cold_noise_boost
        self.degree_noise = degree_noise
        self.debias_cl = debias_cl
        self.simgcl_view = simgcl_view
        self.register_buffer("user_deg", torch.ones(self.n_users))
        self.register_buffer("item_deg", torch.ones(self.n_items))
        self.register_buffer("is_cold_user", torch.zeros(self.n_users, dtype=torch.bool))
        self.register_buffer("is_cold_item", torch.zeros(self.n_items, dtype=torch.bool))

    @torch.no_grad()
    def set_cold_and_degree(
        self,
        train_edges: np.ndarray,
        cold_users: np.ndarray,
        cold_items: np.ndarray,
    ) -> None:
        device = self.user_emb.weight.device
        u_deg = np.bincount(train_edges[:, 0], minlength=self.n_users).astype(np.float32)
        i_deg = np.bincount(train_edges[:, 1], minlength=self.n_items).astype(np.float32)
        u_deg = np.maximum(u_deg, 1.0)
        i_deg = np.maximum(i_deg, 1.0)
        self.user_deg.copy_(torch.from_numpy(u_deg).to(device))
        self.item_deg.copy_(torch.from_numpy(i_deg).to(device))
        self.is_cold_user.copy_(torch.from_numpy(cold_users.astype(bool)).to(device))
        self.is_cold_item.copy_(torch.from_numpy(cold_items.astype(bool)).to(device))

    def _node_eps(self, is_user: bool) -> torch.Tensor:
        if is_user:
            deg = self.user_deg
            cold = self.is_cold_user
            env = self.user_env
        else:
            deg = self.item_deg
            cold = self.is_cold_item
            env = self.item_env
        eps = self.env_eps[env]
        if self.degree_noise:
            # higher noise for lower degree
            eps = eps * (1.0 / torch.log1p(deg))
            eps = eps * (self.noise_eps / (eps.mean() + 1e-8))
        if self.cold_noise_boost > 1.0:
            boost = torch.where(cold, torch.full_like(eps, self.cold_noise_boost), torch.ones_like(eps))
            eps = eps * boost
        return eps.unsqueeze(1)

    def _add_env_noise(self, user_e: torch.Tensor, item_e: torch.Tensor):
        if not self.use_noise:
            return user_e, item_e
        u_eps = self._node_eps(True)
        i_eps = self._node_eps(False)
        return user_e + torch.randn_like(user_e) * u_eps, item_e + torch.randn_like(item_e) * i_eps

    def _simgcl_noise(self, x: torch.Tensor) -> torch.Tensor:
        random = torch.rand_like(x)
        noise = F.normalize(random, dim=1) * self.noise_eps
        noise = torch.sign(x) * noise.abs()
        return x + noise

    def propagate_simgcl(self, adj: torch.Tensor):
        x = self.get_ego()
        outs = [x]
        for _ in range(self.n_layers):
            x = torch.sparse.mm(adj, x)
            x = self._simgcl_noise(x)
            outs.append(x)
        out = torch.stack(outs, dim=0).mean(0)
        return out[: self.n_users], out[self.n_users :]

    def contrastive_loss(
        self,
        adj: torch.Tensor,
        users_idx: torch.Tensor,
        items_idx: torch.Tensor,
        sample_weights_u: torch.Tensor | None = None,
        sample_weights_i: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # View 1: LightGCN + cold/degree-aware noise
        u1, i1 = self.propagate(adj)
        u1, i1 = self._add_env_noise(u1, i1)

        # View 2: SimGCL-style (safer for cold) or env-dropout path
        if self.simgcl_view:
            u2, i2 = self.propagate_simgcl(adj)
            u2, i2 = self._add_env_noise(u2, i2)
        else:
            adj_env = self._same_env_adj(adj)
            adj2 = dropout_adj(adj_env, self.drop_ratio)
            u2, i2 = self.propagate(adj2)
            u2, i2 = self._add_env_noise(u2, i2)

        def cl(a, b, idx, deg, w_extra):
            za = F.normalize(a[idx], dim=1)
            zb = F.normalize(b[idx], dim=1)
            logits = za @ zb.t() / self.tau
            labels = torch.arange(za.size(0), device=za.device)
            per = F.cross_entropy(logits, labels, reduction="none")
            w = torch.ones_like(per)
            if self.debias_cl:
                # down-weight popular nodes in CL
                w = w * (1.0 / torch.log1p(deg[idx]))
            if w_extra is not None:
                w = w * w_extra
            w = w / (w.sum() + 1e-8)
            return (per * w).sum()

        wu, wi = sample_weights_u, sample_weights_i
        loss_u = cl(u1, u2, users_idx, self.user_deg, wu)
        loss_i = cl(i1, i2, items_idx, self.item_deg, wi)
        return 0.5 * (loss_u + loss_i)
