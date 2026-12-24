# -*- coding: utf-8 -*-
"""T4 semantic fusion stub (Jiang LLM-CR style) - prepared, not required for Stage A.

Later: load offline item embeddings from item_semantic.npy [n_items, d_sem]
and fuse with graph item reps via a small projection + gate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticFusion(nn.Module):
    """Offline semantic item embeddings fused into graph item space."""

    def __init__(self, embedding_dim: int, semantic_dim: int, enabled: bool = False):
        super().__init__()
        self.enabled = enabled
        self.proj = nn.Linear(semantic_dim, embedding_dim, bias=False)
        self.logit_gate = nn.Parameter(torch.tensor(-2.0))
        self.register_buffer("item_sem", torch.zeros(1, semantic_dim), persistent=False)
        self._loaded = False

    def load_numpy(self, path: str | Path, device: torch.device | str = "cpu") -> None:
        arr = np.load(path).astype(np.float32)
        t = torch.from_numpy(arr).to(device)
        # replace buffer so .to(device) / state_dict keep features
        if "item_sem" in dict(self.named_buffers()):
            self._buffers["item_sem"] = t
        else:
            self.register_buffer("item_sem", t)
        self._loaded = True
        self.enabled = True
        if t.size(1) != self.proj.in_features:
            raise ValueError(
                f"semantic dim {t.size(1)} != proj in_features {self.proj.in_features}"
            )

    def fuse(self, item_graph: torch.Tensor) -> torch.Tensor:
        if not (self.enabled and self._loaded):
            return item_graph
        if self.item_sem.size(0) != item_graph.size(0):
            raise ValueError(
                f"item_sem n={self.item_sem.size(0)} != item_graph n={item_graph.size(0)}"
            )
        sem = F.normalize(self.proj(self.item_sem), dim=1)
        g = torch.sigmoid(self.logit_gate)
        return (1.0 - g) * item_graph + g * sem
