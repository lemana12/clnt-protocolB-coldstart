"""GCLNT-X: Stage-A extensions over GCLNT++.

T1: annealable cold_noise_boost + tunable lambda_cl (via config)
T2: item-item co-occurrence propagation fused into item embeddings
T3: val-selected multi-signal blend (UI + II; optional pop prior)
T4: optional semantic fusion hook (Jiang-style; off by default)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .gclntpp import GCLNTPP
from .semantic import SemanticFusion


class GCLNTX(GCLNTPP):
    def __init__(
        self,
        *args,
        anneal_cold_noise: bool = False,
        anneal_start_boost: float | None = None,
        anneal_end_boost: float = 1.0,
        anneal_until_ratio: float = 0.5,
        use_ii: bool = False,
        ii_beta: float = 0.3,
        pop_prior: float = 0.0,
        use_semantic: bool = False,
        semantic_dim: int = 64,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.anneal_cold_noise = anneal_cold_noise
        self.base_cold_noise_boost = float(self.cold_noise_boost)
        self.anneal_start_boost = float(
            self.base_cold_noise_boost if anneal_start_boost is None else anneal_start_boost
        )
        self.anneal_end_boost = float(anneal_end_boost)
        self.anneal_until_ratio = float(anneal_until_ratio)
        self.use_ii = bool(use_ii)
        self.ii_beta = float(ii_beta)
        self.pop_prior = float(pop_prior)
        self.use_semantic = bool(use_semantic)
        self.semantic = SemanticFusion(self.embedding_dim, semantic_dim, enabled=use_semantic)
        self._epoch = 1
        self._max_epochs = 1000
        self.ii_adj: torch.Tensor | None = None

    def set_epoch(self, epoch: int, max_epochs: int) -> None:
        self._epoch = int(epoch)
        self._max_epochs = max(1, int(max_epochs))
        if self.anneal_cold_noise:
            t = min(1.0, (self._epoch - 1) / max(1.0, self.anneal_until_ratio * self._max_epochs))
            self.cold_noise_boost = (1.0 - t) * self.anneal_start_boost + t * self.anneal_end_boost
        else:
            self.cold_noise_boost = self.base_cold_noise_boost

    def set_ii_adj(self, ii_adj: torch.Tensor | None) -> None:
        self.ii_adj = ii_adj

    def propagate_ii_items(self) -> torch.Tensor:
        """Propagate item ego embeddings on II graph."""
        assert self.ii_adj is not None
        x = self.item_emb.weight
        outs = [x]
        for _ in range(self.n_layers):
            x = torch.sparse.mm(self.ii_adj, x)
            outs.append(x)
        return torch.stack(outs, dim=0).mean(0)

    def fuse_item_signals(self, i_ui: torch.Tensor) -> torch.Tensor:
        i = i_ui
        if self.use_ii and self.ii_adj is not None:
            i_ii = self.propagate_ii_items()
            b = self.ii_beta
            i = (1.0 - b) * i_ui + b * i_ii
        if self.pop_prior != 0.0:
            # mild additive prior in embedding space (degree-normalized direction)
            prior = torch.log1p(self.item_deg).unsqueeze(1)
            prior = prior / (prior.norm(dim=0, keepdim=True) + 1e-8)
            i = i + self.pop_prior * prior
        if self.use_semantic:
            i = self.semantic.fuse(i)
        return i

    def forward(self, adj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u, i = self.propagate(adj)
        i = self.fuse_item_signals(i)
        return u, i
