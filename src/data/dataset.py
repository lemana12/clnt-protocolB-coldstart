"""Load, split, and cold-start-partition recommendation datasets.

Protocols (validated):
  B (primary): simulated cold-start — designate warm entities as cold and
               keep only K train interactions for them.
  A (secondary): long-tail — bottom quantile by train degree (no masking).
  C (appendix only): literal train-deg <=5 (often empty new-user sets).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


PAPER_STATS = {
    "yelp2018": {"users": 31668, "items": 38048, "interactions": 1561406, "density": 0.00130},
    "amazon-book": {"users": 52643, "items": 91599, "interactions": 2984108, "density": 0.00062},
    "gowalla": {"users": 29858, "items": 40981, "interactions": 1027370, "density": 0.00084},
}


def parse_ui_file(path: Path) -> dict[int, list[int]]:
    """Parse LightGCN-style train/test: `uid item1 item2 ...` per line."""
    user_items: dict[int, list[int]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.replace(",", " ").split()
            u = int(parts[0])
            items = [int(x) for x in parts[1:]]
            user_items[u] = items
    return user_items


def interactions_from_dict(user_items: dict[int, list[int]]) -> np.ndarray:
    pairs = [(u, i) for u, items in user_items.items() for i in items]
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(pairs, dtype=np.int64)


def merge_splits(*dicts: dict[int, list[int]]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = defaultdict(list)
    for d in dicts:
        for u, items in d.items():
            out[u].extend(items)
    return {u: list(dict.fromkeys(items)) for u, items in out.items()}


def split_interactions_7_1_2(
    edges: np.ndarray,
    seed: int = 2020,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random interaction split 7:1:2 (SGL-style)."""
    rng = np.random.default_rng(seed)
    n = len(edges)
    perm = rng.permutation(n)
    n_train = int(n * 0.7)
    n_val = int(n * 0.1)
    train = edges[perm[:n_train]]
    val = edges[perm[n_train : n_train + n_val]]
    test = edges[perm[n_train + n_val :]]
    return train, val, test


def write_ui_file(path: Path, edges: np.ndarray) -> None:
    user_items: dict[int, list[int]] = defaultdict(list)
    for u, i in edges:
        user_items[int(u)].append(int(i))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for u in sorted(user_items):
            items = " ".join(str(i) for i in user_items[u])
            f.write(f"{u} {items}\n")


def degree_maps(edges: np.ndarray, n_users: int, n_items: int) -> tuple[np.ndarray, np.ndarray]:
    if len(edges) == 0:
        return np.zeros(n_users, dtype=np.int64), np.zeros(n_items, dtype=np.int64)
    u_deg = np.bincount(edges[:, 0], minlength=n_users)
    i_deg = np.bincount(edges[:, 1], minlength=n_items)
    return u_deg, i_deg


def cold_masks(u_deg: np.ndarray, i_deg: np.ndarray, threshold: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Protocol C: True = new/cold (deg <= threshold)."""
    return u_deg <= threshold, i_deg <= threshold


def longtail_masks(
    u_deg: np.ndarray,
    i_deg: np.ndarray,
    quantile: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Protocol A: bottom `quantile` by positive train degree (long-tail)."""
    assert 0.0 < quantile < 0.5
    u_pos = u_deg[u_deg > 0]
    i_pos = i_deg[i_deg > 0]
    u_thr = float(np.quantile(u_pos, quantile)) if len(u_pos) else 0.0
    i_thr = float(np.quantile(i_pos, quantile)) if len(i_pos) else 0.0
    # include zeros as long-tail as well
    new_u = (u_deg > 0) & (u_deg <= u_thr)
    new_i = (i_deg > 0) & (i_deg <= i_thr)
    meta = {"user_degree_threshold": u_thr, "item_degree_threshold": i_thr, "quantile": quantile}
    return new_u, new_i, meta


def partition_edges(
    edges: np.ndarray,
    new_users: np.ndarray,
    new_items: np.ndarray,
) -> dict[str, np.ndarray]:
    """Four partitions: P1 existing-existing, P2 new-item, P3 new-user, P4 new-new."""
    empty = np.zeros((0, 2), dtype=np.int64)
    keys = ("P1_ee", "P2_ne", "P3_en", "P4_nn")
    if len(edges) == 0:
        return {k: empty.copy() for k in keys}
    u_new = new_users[edges[:, 0]]
    i_new = new_items[edges[:, 1]]
    return {
        "P1_ee": edges[(~u_new) & (~i_new)],
        "P2_ne": edges[(~u_new) & i_new],
        "P3_en": edges[u_new & (~i_new)],
        "P4_nn": edges[u_new & i_new],
    }


def assert_no_leakage(train: np.ndarray, val: np.ndarray, test: np.ndarray) -> dict[str, Any]:
    def keyset(arr: np.ndarray) -> set[tuple[int, int]]:
        return {(int(a), int(b)) for a, b in arr}

    tr, va, te = keyset(train), keyset(val), keyset(test)
    return {
        "train_val_overlap": len(tr & va),
        "train_test_overlap": len(tr & te),
        "val_test_overlap": len(va & te),
        "ok": len(tr & va) == 0 and len(tr & te) == 0 and len(va & te) == 0,
    }


def _edges_by_user(edges: np.ndarray) -> dict[int, list[int]]:
    d: dict[int, list[int]] = defaultdict(list)
    for u, i in edges:
        d[int(u)].append(int(i))
    return d


def _drop_to_k_for_nodes(
    edges: np.ndarray,
    cold_users: np.ndarray,
    cold_items: np.ndarray,
    K: int,
    seed: int,
) -> np.ndarray:
    """
    Keep all warm-warm edges. For cold users, keep at most K train edges.
    Then for cold items, keep at most K train edges among what remains.
    """
    rng = np.random.default_rng(seed)
    by_u = _edges_by_user(edges)
    kept_pairs: set[tuple[int, int]] = set()

    cold_u_set = set(np.where(cold_users)[0].tolist())
    cold_i_set = set(np.where(cold_items)[0].tolist())

    for u, items in by_u.items():
        items = list(items)
        if u in cold_u_set and len(items) > K:
            choose = rng.choice(len(items), size=K, replace=False)
            items = [items[j] for j in choose]
        for i in items:
            kept_pairs.add((u, i))

    # re-group by item and clip cold items
    by_i: dict[int, list[int]] = defaultdict(list)
    for u, i in kept_pairs:
        by_i[i].append(u)

    final: list[tuple[int, int]] = []
    for i, users in by_i.items():
        users = list(users)
        if i in cold_i_set and len(users) > K:
            choose = rng.choice(len(users), size=K, replace=False)
            users = [users[j] for j in choose]
        for u in users:
            final.append((u, i))

    if not final:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(final, dtype=np.int64)


def simulate_cold_entities(
    train: np.ndarray,
    n_users: int,
    n_items: int,
    K: int = 5,
    cold_user_frac: float = 0.20,
    cold_item_frac: float = 0.20,
    seed: int = 2020,
    min_deg: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Protocol B: designate cold users/items among sufficiently warm entities,
    sparsify their train history to K interactions.

    Returns: train_sparse, cold_user_mask, cold_item_mask, meta
    """
    if min_deg is None:
        min_deg = max(10, K + 5)
    rng = np.random.default_rng(seed + 17 * K)
    u_deg, i_deg = degree_maps(train, n_users, n_items)

    eligible_u = np.where(u_deg >= min_deg)[0]
    eligible_i = np.where(i_deg >= min_deg)[0]
    n_cu = max(1, int(round(len(eligible_u) * cold_user_frac)))
    n_ci = max(1, int(round(len(eligible_i) * cold_item_frac)))
    n_cu = min(n_cu, len(eligible_u))
    n_ci = min(n_ci, len(eligible_i))

    cold_u_ids = rng.choice(eligible_u, size=n_cu, replace=False)
    cold_i_ids = rng.choice(eligible_i, size=n_ci, replace=False)
    cold_users = np.zeros(n_users, dtype=bool)
    cold_items = np.zeros(n_items, dtype=bool)
    cold_users[cold_u_ids] = True
    cold_items[cold_i_ids] = True

    train_sparse = _drop_to_k_for_nodes(train, cold_users, cold_items, K=K, seed=seed + 101 * K)
    meta = {
        "K": K,
        "min_deg": min_deg,
        "cold_user_frac": cold_user_frac,
        "cold_item_frac": cold_item_frac,
        "n_eligible_users": int(len(eligible_u)),
        "n_eligible_items": int(len(eligible_i)),
        "n_cold_users": int(n_cu),
        "n_cold_items": int(n_ci),
        "n_train_full": int(len(train)),
        "n_train_sparse": int(len(train_sparse)),
        "edges_removed": int(len(train) - len(train_sparse)),
    }
    return train_sparse, cold_users, cold_items, meta


def _save_protocol_dir(
    out: Path,
    train: np.ndarray,
    val: np.ndarray,
    test: np.ndarray,
    cold_users: np.ndarray,
    cold_items: np.ndarray,
    meta: dict[str, Any],
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    write_ui_file(out / "train.txt", train)
    np.save(out / "train.npy", train)
    np.save(out / "new_users.npy", cold_users.astype(np.bool_))
    np.save(out / "new_items.npy", cold_items.astype(np.bool_))
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    part_stats = {}
    for split_name, split_edges in (("val", val), ("test", test)):
        parts = partition_edges(split_edges, cold_users, cold_items)
        part_stats[split_name] = {k: int(len(v)) for k, v in parts.items()}
        for pk, pe in parts.items():
            np.save(out / f"{split_name}_{pk}.npy", pe)
    meta = dict(meta)
    meta["val_partitions"] = part_stats["val"]
    meta["test_partitions"] = part_stats["test"]
    # re-write meta with partition counts
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_or_build_base_split(
    name: str,
    raw_dir: Path,
    out_dir: Path,
    split_seed: int = 2020,
) -> dict[str, Any]:
    """Build shared 7:1:2 split once under out_dir (full train, no cold masking)."""
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_p, val_p, test_p = raw_dir / "train.txt", raw_dir / "val.txt", raw_dir / "test.txt"
    if val_p.exists() and train_p.exists() and test_p.exists():
        train_ui = parse_ui_file(train_p)
        val_ui = parse_ui_file(val_p)
        test_ui = parse_ui_file(test_p)
        train = interactions_from_dict(train_ui)
        val = interactions_from_dict(val_ui)
        test = interactions_from_dict(test_ui)
        edges_all = interactions_from_dict(merge_splits(train_ui, val_ui, test_ui))
        split_mode = "existing_train_val_test"
    elif train_p.exists() and test_p.exists():
        train_ui = parse_ui_file(train_p)
        test_ui = parse_ui_file(test_p)
        edges_all = interactions_from_dict(merge_splits(train_ui, test_ui))
        train, val, test = split_interactions_7_1_2(edges_all, seed=split_seed)
        split_mode = "merged_then_7_1_2"
    else:
        raise FileNotFoundError(f"Need train.txt(+test.txt) under {raw_dir}")

    n_users = int(edges_all[:, 0].max() + 1)
    n_items = int(edges_all[:, 1].max() + 1)
    u_deg, i_deg = degree_maps(train, n_users, n_items)

    write_ui_file(out_dir / "train.txt", train)
    write_ui_file(out_dir / "val.txt", val)
    write_ui_file(out_dir / "test.txt", test)
    np.save(out_dir / "train.npy", train)
    np.save(out_dir / "val.npy", val)
    np.save(out_dir / "test.npy", test)
    np.save(out_dir / "user_deg_train.npy", u_deg)
    np.save(out_dir / "item_deg_train.npy", i_deg)
    np.save(out_dir / "train_full.npy", train)

    paper = PAPER_STATS.get(name, {})
    dens = len(edges_all) / (n_users * n_items)
    leakage = assert_no_leakage(train, val, test)
    base = {
        "name": name,
        "split_mode": split_mode,
        "split_seed": split_seed,
        "n_users": n_users,
        "n_items": n_items,
        "n_interactions_all": int(len(edges_all)),
        "density": dens,
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_test": int(len(test)),
        "paper": paper,
        "vs_paper": {
            "users_delta": n_users - paper.get("users", n_users),
            "items_delta": n_items - paper.get("items", n_items),
            "interactions_delta": int(len(edges_all)) - paper.get("interactions", len(edges_all)),
        },
        "leakage": leakage,
        "raw_dir": str(raw_dir),
        "out_dir": str(out_dir),
    }
    return {
        "base": base,
        "train": train,
        "val": val,
        "test": test,
        "n_users": n_users,
        "n_items": n_items,
        "u_deg": u_deg,
        "i_deg": i_deg,
    }


def process_raw_dataset(
    name: str,
    raw_dir: Path,
    out_dir: Path,
    split_seed: int = 2020,
    Ks: tuple[int, ...] = (1, 3, 5),
    longtail_quantile: float = 0.10,
    cold_user_frac: float = 0.20,
    cold_item_frac: float = 0.20,
) -> dict[str, Any]:
    """Build base 7:1:2 + protocol B (per K) + protocol A + appendix protocol C."""
    bundle = load_or_build_base_split(name, raw_dir, out_dir, split_seed=split_seed)
    train, val, test = bundle["train"], bundle["val"], bundle["test"]
    n_users, n_items = bundle["n_users"], bundle["n_items"]
    u_deg, i_deg = bundle["u_deg"], bundle["i_deg"]
    stats: dict[str, Any] = dict(bundle["base"])
    stats["protocols"] = {}

    # --- Protocol B (primary): simulated cold ---
    stats["protocols"]["B_simulated"] = {}
    for K in Ks:
        train_s, cu, ci, meta = simulate_cold_entities(
            train,
            n_users,
            n_items,
            K=K,
            cold_user_frac=cold_user_frac,
            cold_item_frac=cold_item_frac,
            seed=split_seed,
        )
        # leakage of sparse train vs val/test
        meta["leakage_sparse"] = assert_no_leakage(train_s, val, test)
        # sparse train should be subset of full train
        full_set = {(int(a), int(b)) for a, b in train}
        sparse_set = {(int(a), int(b)) for a, b in train_s}
        meta["sparse_subset_of_full_train"] = sparse_set.issubset(full_set)
        out_b = Path(out_dir) / "protocol_B" / f"K{K}"
        meta = _save_protocol_dir(out_b, train_s, val, test, cu, ci, meta)
        stats["protocols"]["B_simulated"][f"K{K}"] = meta

    # --- Protocol A (secondary): long-tail ---
    cu_a, ci_a, meta_a = longtail_masks(u_deg, i_deg, quantile=longtail_quantile)
    meta_a.update(
        {
            "n_cold_users": int(cu_a.sum()),
            "n_cold_items": int(ci_a.sum()),
            "n_train": int(len(train)),
            "note": "long-tail labels only; train graph unchanged (train_full)",
        }
    )
    out_a = Path(out_dir) / "protocol_A_longtail"
    # train unchanged
    meta_a = _save_protocol_dir(out_a, train, val, test, cu_a, ci_a, meta_a)
    # also copy full train pointer already in parent
    stats["protocols"]["A_longtail"] = meta_a

    # --- Protocol C (appendix): literal <=5 ---
    cu_c, ci_c = cold_masks(u_deg, i_deg, threshold=5)
    meta_c = {
        "threshold": 5,
        "n_cold_users": int(cu_c.sum()),
        "n_cold_items": int(ci_c.sum()),
        "note": "literal paper <=5; often empty new-user partitions on k-core dumps",
    }
    out_c = Path(out_dir) / "protocol_C_leq5"
    meta_c = _save_protocol_dir(out_c, train, val, test, cu_c, ci_c, meta_c)
    stats["protocols"]["C_leq5"] = meta_c

    (Path(out_dir) / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
