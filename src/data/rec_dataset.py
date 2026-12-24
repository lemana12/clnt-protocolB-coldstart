"""In-memory recommendation graph for training/eval."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch


class RecDataset:
    """Loads processed splits + a cold-start protocol directory."""

    def __init__(
        self,
        name: str,
        processed_root: str | Path,
        protocol: str = "B",
        K: int = 5,
        device: torch.device | str = "cpu",
    ):
        self.name = name
        self.processed_root = Path(processed_root)
        self.base_dir = self.processed_root / name
        self.protocol = protocol
        self.K = K
        self.device = torch.device(device)

        if not self.base_dir.exists():
            raise FileNotFoundError(self.base_dir)

        self.protocol_dir = self._resolve_protocol_dir()
        self.n_users, self.n_items = self._infer_sizes()

        # Training edges depend on protocol
        if protocol.upper() == "B":
            self.train_edges = np.load(self.protocol_dir / "train.npy")
        else:
            # A and C use full 7:1:2 train
            full = self.base_dir / "train_full.npy"
            self.train_edges = np.load(full if full.exists() else self.base_dir / "train.npy")

        self.val_edges = np.load(self.base_dir / "val.npy")
        self.test_edges = np.load(self.base_dir / "test.npy")

        self.new_users = np.load(self.protocol_dir / "new_users.npy").astype(bool)
        self.new_items = np.load(self.protocol_dir / "new_items.npy").astype(bool)

        self.train_user_dict = self._edges_to_user_dict(self.train_edges)
        self.val_user_dict = self._edges_to_user_dict(self.val_edges)
        self.test_user_dict = self._edges_to_user_dict(self.test_edges)

        self.partitions = {}
        for split in ("val", "test"):
            self.partitions[split] = {}
            for pk in ("P1_ee", "P2_ne", "P3_en", "P4_nn"):
                path = self.protocol_dir / f"{split}_{pk}.npy"
                self.partitions[split][pk] = np.load(path) if path.exists() else np.zeros((0, 2), dtype=np.int64)

        meta_path = self.protocol_dir / "meta.json"
        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

        self.Graph = None  # lazy sparse adj on device

    def _resolve_protocol_dir(self) -> Path:
        p = self.protocol.upper()
        if p == "B":
            d = self.base_dir / "protocol_B" / f"K{self.K}"
        elif p == "A":
            d = self.base_dir / "protocol_A_longtail"
        elif p == "C":
            d = self.base_dir / "protocol_C_leq5"
        else:
            raise ValueError(f"Unknown protocol {self.protocol}")
        if not d.exists():
            raise FileNotFoundError(d)
        return d

    def _infer_sizes(self) -> tuple[int, int]:
        stats_path = self.base_dir / "stats.json"
        if stats_path.exists():
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            return int(stats["n_users"]), int(stats["n_items"])
        # fallback
        train = np.load(self.base_dir / "train.npy")
        return int(train[:, 0].max() + 1), int(train[:, 1].max() + 1)

    @staticmethod
    def _edges_to_user_dict(edges: np.ndarray) -> dict[int, list[int]]:
        d: dict[int, list[int]] = defaultdict(list)
        for u, i in edges:
            d[int(u)].append(int(i))
        return {u: list(dict.fromkeys(v)) for u, v in d.items()}

    def get_norm_adj(self, device: torch.device | None = None) -> torch.Tensor:
        """Symmetric normalized bipartite adjacency (LightGCN). Cached."""
        if self.Graph is not None and (device is None or self.Graph.device == device):
            return self.Graph
        device = device or self.device
        u = self.train_edges[:, 0].astype(np.int64)
        i = self.train_edges[:, 1].astype(np.int64) + self.n_users
        src = np.concatenate([u, i])
        dst = np.concatenate([i, u])
        n = self.n_users + self.n_items
        deg = np.bincount(src, minlength=n).astype(np.float64)
        deg[deg == 0] = 1.0
        w = (1.0 / np.sqrt(deg[src] * deg[dst])).astype(np.float32)
        idx = torch.from_numpy(np.stack([src, dst], axis=0)).long()
        val = torch.from_numpy(w)
        adj = torch.sparse_coo_tensor(idx, val, (n, n)).coalesce().to(device)
        self.Graph = adj
        self.device = device
        return adj

    def user_dict_for_split(self, split: str) -> dict[int, list[int]]:
        if split == "train":
            return self.train_user_dict
        if split == "val":
            return self.val_user_dict
        if split == "test":
            return self.test_user_dict
        raise ValueError(split)

    def partition_user_dict(self, split: str, part: str) -> dict[int, list[int]]:
        return self._edges_to_user_dict(self.partitions[split][part])

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "protocol": self.protocol,
            "K": self.K if self.protocol.upper() == "B" else None,
            "n_users": self.n_users,
            "n_items": self.n_items,
            "n_train": int(len(self.train_edges)),
            "n_val": int(len(self.val_edges)),
            "n_test": int(len(self.test_edges)),
            "n_cold_users": int(self.new_users.sum()),
            "n_cold_items": int(self.new_items.sum()),
            "test_partitions": {k: int(len(v)) for k, v in self.partitions["test"].items()},
            "protocol_dir": str(self.protocol_dir),
        }
