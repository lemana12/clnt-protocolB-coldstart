"""BPR negative sampler."""

from __future__ import annotations

import numpy as np
import torch


class BPRSampler:
    def __init__(self, train_edges: np.ndarray, n_items: int, train_user_dict: dict[int, list[int]], seed: int = 0):
        self.train_edges = train_edges.astype(np.int64)
        self.n_items = n_items
        self.train_user_dict = {u: set(items) for u, items in train_user_dict.items()}
        self.rng = np.random.default_rng(seed)
        self.n = len(self.train_edges)

    def sample_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = self.rng.integers(0, self.n, size=batch_size)
        users = self.train_edges[idx, 0]
        pos = self.train_edges[idx, 1]
        neg = np.empty(batch_size, dtype=np.int64)
        for i in range(batch_size):
            seen = self.train_user_dict.get(int(users[i]), set())
            while True:
                j = int(self.rng.integers(0, self.n_items))
                if j not in seen:
                    neg[i] = j
                    break
        return (
            torch.from_numpy(users).long(),
            torch.from_numpy(pos).long(),
            torch.from_numpy(neg).long(),
        )
