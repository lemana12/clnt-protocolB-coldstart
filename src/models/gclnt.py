"""GCLNT: Graph Contrastive Learning via Noisy Training (faithful §3.1–3.2).

Defaults (approved):
- Corrected InfoNCE (other-view negatives); optional paper-typo ablation
- Prose-aligned curriculum: dense -> sparse
- User K-means environments; items inherit via neighbor majority
- Environment-specific Gaussian noise
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

from .lightgcn import LightGCN
from .sgl import dropout_adj, info_nce


def info_nce_paper_typo(z1: torch.Tensor, z2: torch.Tensor, tau: float = 0.2) -> torch.Tensor:
    """Paper Eq.(1) typo form: denominator uses z1·z1_j instead of z1·z2_j."""
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    pos = (z1 * z2).sum(-1) / tau
    logits_neg = (z1 @ z1.t()) / tau
    # exclude self from negatives by masking diagonal with -inf then restore pos elsewhere
    eye = torch.eye(z1.size(0), device=z1.device, dtype=torch.bool)
    logits_neg = logits_neg.masked_fill(eye, -1e9)
    # InfoNCE with explicit positive
    loss = -pos + torch.logsumexp(torch.cat([pos.unsqueeze(1), logits_neg], dim=1), dim=1)
    return loss.mean()


class GCLNT(LightGCN):
    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int = 64,
        n_layers: int = 3,
        n_envs: int = 8,
        noise_eps: float = 0.1,
        drop_ratio: float = 0.1,
        tau: float = 0.2,
        lambda_cl: float = 0.1,
        twarm_ratio: float = 0.2,
        recluster_every: int = 10,
        use_env: bool = True,
        use_noise: bool = True,
        use_curriculum: bool = True,
        use_env_weights: bool = True,
        info_nce_mode: str = "corrected",  # or "paper_typo"
    ):
        super().__init__(n_users, n_items, embedding_dim, n_layers)
        self.n_envs = n_envs
        self.noise_eps = noise_eps
        self.drop_ratio = drop_ratio
        self.tau = tau
        self.lambda_cl = lambda_cl
        self.twarm_ratio = twarm_ratio
        self.recluster_every = recluster_every
        self.use_env = use_env
        self.use_noise = use_noise
        self.use_curriculum = use_curriculum
        self.use_env_weights = use_env_weights
        self.info_nce_mode = info_nce_mode

        self.pref_W = nn.Linear(embedding_dim, embedding_dim, bias=False)
        nn.init.xavier_uniform_(self.pref_W.weight)

        self.register_buffer("user_env", torch.zeros(n_users, dtype=torch.long))
        self.register_buffer("item_env", torch.zeros(n_items, dtype=torch.long))
        self.register_buffer("env_size", torch.ones(n_envs, dtype=torch.float32))
        self.register_buffer("env_eps", torch.ones(n_envs, dtype=torch.float32) * noise_eps)
        self.register_buffer("env_w", torch.ones(n_envs, dtype=torch.float32) / n_envs)
        self._clustered = False

    @torch.no_grad()
    def update_environments(
        self,
        train_user_dict: dict[int, list[int]],
        seed: int = 0,
        train_edges: np.ndarray | None = None,
    ) -> None:
        """Preference vectors + K-means on users; items inherit majority vote."""
        if not self.use_env:
            self.user_env.zero_()
            self.item_env.zero_()
            self.env_size.fill_(1.0)
            self.env_eps.fill_(self.noise_eps)
            self.env_w.fill_(1.0 / max(1, self.n_envs))
            self._clustered = True
            return

        device = self.user_emb.weight.device
        item_e = self.item_emb.weight.detach()
        if train_edges is None:
            pairs = [(u, i) for u, items in train_user_dict.items() for i in items]
            train_edges = np.asarray(pairs, dtype=np.int64) if pairs else np.zeros((0, 2), dtype=np.int64)

        prefs = torch.zeros(self.n_users, self.embedding_dim, device=device)
        if len(train_edges):
            eu = torch.from_numpy(train_edges[:, 0].astype(np.int64)).to(device)
            ei = torch.from_numpy(train_edges[:, 1].astype(np.int64)).to(device)
            summed = torch.zeros(self.n_users, self.embedding_dim, device=device)
            summed.index_add_(0, eu, item_e[ei])
            counts = torch.zeros(self.n_users, device=device)
            counts.index_add_(0, eu, torch.ones(eu.numel(), device=device))
            counts = counts.clamp_min(1.0).unsqueeze(1)
            prefs = self.pref_W(summed / counts)
        prefs = torch.sigmoid(prefs)

        X = prefs.cpu().numpy()
        km = KMeans(n_clusters=self.n_envs, random_state=seed % (2**31 - 1), n_init=10)
        labels = km.fit_predict(X)
        self.user_env.copy_(torch.from_numpy(labels).long().to(device))

        # item inheritance: majority vote of interacting users' envs
        item_labels = np.zeros(self.n_items, dtype=np.int64)
        if len(train_edges):
            u_np = train_edges[:, 0].astype(np.int64)
            i_np = train_edges[:, 1].astype(np.int64)
            e_np = labels[u_np]
            votes = np.zeros((self.n_items, self.n_envs), dtype=np.int32)
            np.add.at(votes, (i_np, e_np), 1)
            item_labels = votes.argmax(axis=1).astype(np.int64)
        self.item_env.copy_(torch.from_numpy(item_labels).long().to(device))

        sizes = np.bincount(labels, minlength=self.n_envs).astype(np.float32)
        sizes = np.maximum(sizes, 1.0)
        self.env_size.copy_(torch.from_numpy(sizes).to(device))

        # env-specific noise: stronger for smaller envs
        eps = self.noise_eps / np.log1p(sizes)
        eps = eps * (self.noise_eps / (eps.mean() + 1e-8))  # keep mean ~ noise_eps
        self.env_eps.copy_(torch.from_numpy(eps.astype(np.float32)).to(device))

        if self.use_env_weights:
            w = 1.0 / np.log1p(sizes)
            w = w / w.sum()
        else:
            w = np.ones(self.n_envs, dtype=np.float32) / self.n_envs
        self.env_w.copy_(torch.from_numpy(w.astype(np.float32)).to(device))
        self._clustered = True

    def active_env_mask(self, epoch: int, total_epochs: int) -> torch.Tensor:
        """Prose-aligned curriculum: densest envs first, unlock sparser over Twarm.

        Uses rank-based unlock (more stable than a raw size threshold on imbalanced
        clusters). Starts with at least half of envs so BPR is not starved early.
        """
        if (not self.use_curriculum) or (not self.use_env):
            return torch.ones(self.n_envs, dtype=torch.bool, device=self.env_size.device)
        twarm = max(1, int(self.twarm_ratio * total_epochs))
        alpha = min(1.0, epoch / float(twarm))
        order = torch.argsort(self.env_size, descending=True)
        n_active = max(int(np.ceil(0.5 * self.n_envs)), int(np.ceil(alpha * self.n_envs)))
        n_active = min(self.n_envs, n_active)
        mask = torch.zeros(self.n_envs, dtype=torch.bool, device=self.env_size.device)
        mask[order[:n_active]] = True
        return mask

    def _add_env_noise(self, user_e: torch.Tensor, item_e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_noise:
            return user_e, item_e
        # per-node eps from its environment
        u_eps = self.env_eps[self.user_env].unsqueeze(1)
        i_eps = self.env_eps[self.item_env].unsqueeze(1)
        u_noise = torch.randn_like(user_e) * u_eps
        i_noise = torch.randn_like(item_e) * i_eps
        return user_e + u_noise, item_e + i_noise

    def _same_env_adj(self, adj: torch.Tensor) -> torch.Tensor:
        """Keep bipartite edges whose user_env == item_env."""
        if not self.use_env:
            return adj
        idx = adj.indices()
        val = adj.values()
        src, dst = idx[0], idx[1]
        n_users = self.n_users
        # undirected: user->item and item->user
        is_u2i = src < n_users
        u = torch.where(is_u2i, src, dst - n_users)
        i = torch.where(is_u2i, dst - n_users, src - n_users)
        keep = self.user_env[u] == self.item_env[i]
        if keep.sum() == 0:
            return adj
        return torch.sparse_coo_tensor(idx[:, keep], val[keep], adj.size()).coalesce()

    def contrastive_loss(
        self,
        adj: torch.Tensor,
        users_idx: torch.Tensor,
        items_idx: torch.Tensor,
        sample_weights_u: torch.Tensor | None = None,
        sample_weights_i: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # View 1: full LightGCN + env noise
        u1, i1 = self.propagate(adj)
        u1, i1 = self._add_env_noise(u1, i1)

        # View 2: edge dropout + same-env aggregation + same noise family
        adj_env = self._same_env_adj(adj)
        adj2 = dropout_adj(adj_env, self.drop_ratio)
        u2, i2 = self.propagate(adj2)
        u2, i2 = self._add_env_noise(u2, i2)

        nce = info_nce_paper_typo if self.info_nce_mode == "paper_typo" else info_nce

        # optional sample weights via repeating / scaled CE — use weighted mean of per-sample losses
        def weighted_nce(a, b, w):
            if w is None:
                return nce(a, b, self.tau)
            a = F.normalize(a, dim=1)
            b = F.normalize(b, dim=1)
            if self.info_nce_mode == "paper_typo":
                # fallback unweighted for typo ablation
                return nce(a, b, self.tau)
            logits = a @ b.t() / self.tau
            labels = torch.arange(a.size(0), device=a.device)
            per = F.cross_entropy(logits, labels, reduction="none")
            w = w / (w.sum() + 1e-8)
            return (per * w).sum()

        loss_u = weighted_nce(u1[users_idx], u2[users_idx], sample_weights_u)
        loss_i = weighted_nce(i1[items_idx], i2[items_idx], sample_weights_i)
        return 0.5 * (loss_u + loss_i)

    def sample_weights_for(self, users_idx: torch.Tensor, items_idx: torch.Tensor):
        if not (self.use_env and self.use_env_weights):
            return None, None
        wu = self.env_w[self.user_env[users_idx]]
        wi = self.env_w[self.item_env[items_idx]]
        return wu, wi
