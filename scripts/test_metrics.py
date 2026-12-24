"""Quick correctness check for Recall/NDCG helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import ndcg_at_k, recall_at_k


def main():
    # 2 users, ranked items
    ranked = torch.tensor([[0, 1, 2, 3], [5, 6, 7, 8]])
    gt = [{1, 9}, {5}]
    r2 = recall_at_k(ranked, gt, 2)
    # user0: hit 1 of 2 gt in top2 -> 1/2; user1: hit 1 of 1 -> 1; micro = 2/3
    assert abs(r2 - (2 / 3)) < 1e-6, r2
    n2 = ndcg_at_k(ranked, gt, 2)
    # user0: hit at rank2 only among top2 for {1,9}; dcg=1/log2(3), idcg=1+1/log2(3)
    # user1: hit at rank1; dcg=1, idcg=1
    import numpy as np

    dcg0 = 1.0 / np.log2(3)
    idcg0 = 1.0 + 1.0 / np.log2(3)
    expect = np.mean([dcg0 / idcg0, 1.0])
    assert abs(n2 - expect) < 1e-6, (n2, expect)
    print("metrics OK", {"recall@2": r2, "ndcg@2": n2})


if __name__ == "__main__":
    main()
