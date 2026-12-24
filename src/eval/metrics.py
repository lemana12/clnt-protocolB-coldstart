"""Ranking metrics for all-rank recommendation evaluation."""

from __future__ import annotations

import numpy as np
import torch


def recall_at_k(ranked: torch.Tensor, ground_truth: list[set[int]], k: int) -> float:
    """
    ranked: [n_users, k] item ids
    ground_truth: list of sets of relevant item ids (same length)
    """
    assert ranked.size(0) == len(ground_truth)
    if ranked.size(0) == 0:
        return 0.0
    hits = 0.0
    denom = 0.0
    top = ranked[:, :k].cpu().numpy()
    for i, gt in enumerate(ground_truth):
        if not gt:
            continue
        denom += len(gt)
        hits += len(set(top[i].tolist()) & gt)
    return float(hits / denom) if denom > 0 else 0.0


def ndcg_at_k(ranked: torch.Tensor, ground_truth: list[set[int]], k: int) -> float:
    assert ranked.size(0) == len(ground_truth)
    if ranked.size(0) == 0:
        return 0.0
    top = ranked[:, :k].cpu().numpy()
    scores = []
    for i, gt in enumerate(ground_truth):
        if not gt:
            continue
        gains = [1.0 if int(item) in gt else 0.0 for item in top[i]]
        dcg = sum(g / np.log2(idx + 2) for idx, g in enumerate(gains))
        idcg = sum(1.0 / np.log2(idx + 2) for idx in range(min(len(gt), k)))
        scores.append(dcg / idcg if idcg > 0 else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def batch_metrics(
    ranked: torch.Tensor,
    ground_truth: list[set[int]],
    ks: list[int],
) -> dict[str, float]:
    max_k = max(ks)
    if ranked.size(1) < max_k:
        raise ValueError(f"ranked width {ranked.size(1)} < max k {max_k}")
    out = {}
    for k in ks:
        out[f"recall@{k}"] = recall_at_k(ranked, ground_truth, k)
        out[f"ndcg@{k}"] = ndcg_at_k(ranked, ground_truth, k)
    return out
