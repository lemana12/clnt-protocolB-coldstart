"""Chunked all-rank evaluator (8 GB VRAM safe)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch

from .metrics import batch_metrics


class Evaluator:
    def __init__(
        self,
        n_users: int,
        n_items: int,
        train_user_dict: dict[int, list[int]],
        ks: list[int] | None = None,
        user_chunk_size: int = 512,
        mask_extra: dict[int, list[int]] | None = None,
    ):
        self.n_users = n_users
        self.n_items = n_items
        self.train_user_dict = train_user_dict
        self.mask_extra = mask_extra or {}
        self.ks = ks or [10, 20, 50]
        self.user_chunk_size = user_chunk_size
        self.max_k = max(self.ks)

    @torch.no_grad()
    def evaluate(
        self,
        user_emb: torch.Tensor,
        item_emb: torch.Tensor,
        eval_user_dict: dict[int, list[int]],
    ) -> dict[str, float]:
        """All-rank metrics over users that have positives in eval_user_dict."""
        users = sorted(u for u, items in eval_user_dict.items() if items)
        if not users:
            return {f"{m}@{k}": 0.0 for k in self.ks for m in ("recall", "ndcg")}

        # accumulate metric numerators carefully via per-chunk then micro-average
        # We recompute via concatenating all ranked rows for users with gt.
        all_ranked = []
        all_gt: list[set[int]] = []

        device = user_emb.device
        for start in range(0, len(users), self.user_chunk_size):
            batch_users = users[start : start + self.user_chunk_size]
            u_idx = torch.tensor(batch_users, dtype=torch.long, device=device)
            scores = user_emb[u_idx] @ item_emb.t()  # [B, n_items]

            # mask train (+ optional extra) items
            for row, u in enumerate(batch_users):
                seen = self.train_user_dict.get(u, [])
                if seen:
                    scores[row, torch.tensor(seen, dtype=torch.long, device=device)] = -1e10
                extra = self.mask_extra.get(u, [])
                if extra:
                    scores[row, torch.tensor(extra, dtype=torch.long, device=device)] = -1e10

            _, topk = torch.topk(scores, k=self.max_k, dim=1)
            all_ranked.append(topk.cpu())
            for u in batch_users:
                all_gt.append(set(eval_user_dict[u]))

            del scores

        ranked = torch.cat(all_ranked, dim=0)
        return batch_metrics(ranked, all_gt, self.ks)

    @torch.no_grad()
    def evaluate_partitions(
        self,
        user_emb: torch.Tensor,
        item_emb: torch.Tensor,
        partition_dicts: dict[str, dict[int, list[int]]],
        overall_dict: dict[int, list[int]] | None = None,
    ) -> dict[str, dict[str, float]]:
        """
        Evaluate overall + each partition (P1..P4).
        Partition metrics only use that partition's positives as GT.
        """
        results: dict[str, dict[str, float]] = {}
        if overall_dict is not None:
            results["overall"] = self.evaluate(user_emb, item_emb, overall_dict)
        for name, udict in partition_dicts.items():
            results[name] = self.evaluate(user_emb, item_emb, udict)
        return results


def flatten_metrics(nested: dict[str, dict[str, float]], prefix: str = "") -> dict[str, float]:
    flat = {}
    for part, metrics in nested.items():
        for k, v in metrics.items():
            key = f"{prefix}{part}/{k}" if prefix else f"{part}/{k}"
            flat[key] = v
    return flat


def metrics_to_row(nested: dict[str, dict[str, float]], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    row = dict(extra or {})
    row.update(flatten_metrics(nested))
    return row
