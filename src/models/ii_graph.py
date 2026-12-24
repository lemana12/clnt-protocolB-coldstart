"""Item-item co-occurrence graph from train edges (Valdiviezo/Yang/Li, ID-only)."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch


def build_item_item_adj(
    train_edges: np.ndarray,
    n_items: int,
    *,
    max_neighbors: int = 20,
    min_count: int = 2,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Symmetric normalized II adjacency (sparse), top-k by co-occurrence count."""
    user_items: dict[int, list[int]] = defaultdict(list)
    for u, i in train_edges:
        user_items[int(u)].append(int(i))

    counts: dict[tuple[int, int], int] = defaultdict(int)
    for items in user_items.values():
        uniq = list(dict.fromkeys(items))
        if len(uniq) < 2:
            continue
        # cap pairs per user to avoid O(d^2) blow-up on hubs
        if len(uniq) > 40:
            uniq = uniq[:40]
        for a_i in range(len(uniq)):
            for b_i in range(a_i + 1, len(uniq)):
                a, b = uniq[a_i], uniq[b_i]
                if a > b:
                    a, b = b, a
                counts[(a, b)] += 1

    neigh: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for (a, b), c in counts.items():
        if c < min_count:
            continue
        w = float(c)
        neigh[a].append((b, w))
        neigh[b].append((a, w))

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for i, lst in neigh.items():
        lst.sort(key=lambda t: t[1], reverse=True)
        lst = lst[:max_neighbors]
        for j, w in lst:
            rows.append(i)
            cols.append(j)
            vals.append(w)

    if not rows:
        # identity fallback (no-op propagate)
        idx = torch.arange(n_items, dtype=torch.long)
        indices = torch.stack([idx, idx], dim=0)
        values = torch.ones(n_items, dtype=torch.float32)
        return torch.sparse_coo_tensor(indices, values, (n_items, n_items)).coalesce().to(device)

    src = np.asarray(rows, dtype=np.int64)
    dst = np.asarray(cols, dtype=np.int64)
    w = np.asarray(vals, dtype=np.float64)
    deg = np.bincount(src, weights=w, minlength=n_items).astype(np.float64)
    deg[deg == 0] = 1.0
    wn = (w / np.sqrt(deg[src] * deg[dst])).astype(np.float32)
    indices = torch.from_numpy(np.stack([src, dst], axis=0)).long()
    values = torch.from_numpy(wn)
    return torch.sparse_coo_tensor(indices, values, (n_items, n_items)).coalesce().to(device)
