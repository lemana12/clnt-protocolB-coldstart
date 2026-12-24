"""Compare cold-start under original LightGCN train/test vs our 7:1:2."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import (
    cold_masks,
    degree_maps,
    interactions_from_dict,
    merge_splits,
    parse_ui_file,
    partition_edges,
)


def main():
    raw = ROOT / "data" / "raw"
    for name in ["gowalla", "yelp2018", "amazon-book"]:
        tr = parse_ui_file(raw / name / "train.txt")
        te = parse_ui_file(raw / name / "test.txt")
        train = interactions_from_dict(tr)
        test = interactions_from_dict(te)
        edges = interactions_from_dict(merge_splits(tr, te))
        n_users = int(edges[:, 0].max() + 1)
        n_items = int(edges[:, 1].max() + 1)
        u_deg, i_deg = degree_maps(train, n_users, n_items)
        new_u, new_i = cold_masks(u_deg, i_deg, 5)
        parts = partition_edges(test, new_u, new_i)
        u_all, i_all = degree_maps(edges, n_users, n_items)
        print(name)
        print("  original train/test/all", len(train), len(test), len(edges))
        print("  train new users/items (<=5)", int(new_u.sum()), int(new_i.sum()))
        pos = u_deg[u_deg > 0]
        print(
            "  min/median/max user train deg",
            int(pos.min()),
            int(np.median(pos)),
            int(u_deg.max()),
        )
        print("  users with train_deg==0", int((u_deg == 0).sum()))
        print("  test partitions", {k: int(len(v)) for k, v in parts.items()})
        print(
            "  full-graph users/items deg<=5",
            int((u_all <= 5).sum()),
            int((i_all <= 5).sum()),
        )
        print("  full-graph min user deg", int(u_all[u_all > 0].min()))


if __name__ == "__main__":
    main()
