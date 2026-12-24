"""Paired user-level statistics on Gowalla Protocol B K=5 from stored top-50 rankings.

For each comparison A - B (seed-matched; seeds averaged per user before resampling):
  * Recall@20 (micro: total hits / total relevant) and NDCG@20 (per-user mean), same as result.json.
  * 95% percentile CI from a paired bootstrap over users (B resamples, same users for A and B).
  * Two-sided paired sign-flip permutation p-value on per-user differences; Holm-adjusted over the family.

Partitions: overall, P1_ee..P4_nn (protocol files), and the natural-sparse partition
NS = test edges (warm user, warm item with 1..5 train edges), i.e. sparse items NOT designated cold.

Usage: python paired_stats.py [--boot 10000] [--perm 10000]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RANK = HERE / "per_user"
PDIR = Path(__file__).resolve().parents[1] / "data" / "processed" / "gowalla" / "protocol_B" / "K5"
BASE = Path(__file__).resolve().parents[1] / "data" / "processed" / "gowalla"
K = 20
SEEDS3 = (42, 123, 456)

GROUPS = {
    "SimGCL": "simgcl_gowalla_B5_seed{s}",
    "LightGCN": "lightgcn_gowalla_B5_seed{s}",
    "GCLNT++ b2.0": "gclntpp_gowalla_B5_seed{s}",
    "T1 b1.0": "gclntx_t1_b10_l10_gowalla_B5_seed{s}",
    "T1 b1.5": "gclntx_t1_b15_l10_gowalla_B5_seed{s}",
    "T2+T3 b1.0": "gclntx_t2t3_b10_l10_gowalla_B5_seed{s}",
    "T2+T3 b1.5": "gclntx_t2t3_b15_l10_gowalla_B5_seed{s}",
    "GCLNT++ b2.0 degmask": "gclntpp_degmask_gowalla_B5_seed{s}",
    "T2+T3 b1.5 degmask": "gclntx_t2t3_b15_l10_degmask_gowalla_B5_seed{s}",
    "ItemKNN": "itemknn_gowalla_B5",
}

COMPARISONS = [
    ("T2+T3 b1.5", "SimGCL"),
    ("T2+T3 b1.0", "SimGCL"),
    ("GCLNT++ b2.0", "SimGCL"),
    ("T1 b1.0", "SimGCL"),
    ("T2+T3 b1.5", "T2+T3 b1.0"),
    ("GCLNT++ b2.0", "T1 b1.0"),
    ("T1 b1.5", "T1 b1.0"),
    ("SimGCL", "LightGCN"),
    ("GCLNT++ b2.0 degmask", "T1 b1.0"),
    ("GCLNT++ b2.0 degmask", "GCLNT++ b2.0"),
    ("GCLNT++ b2.0 degmask", "SimGCL"),
    ("T2+T3 b1.5 degmask", "T2+T3 b1.0"),
    ("T2+T3 b1.5 degmask", "T2+T3 b1.5"),
    ("T2+T3 b1.5 degmask", "SimGCL"),
    ("T2+T3 b1.0", "T1 b1.0"),
    ("ItemKNN", "SimGCL"),
    ("ItemKNN", "GCLNT++ b2.0 degmask"),
]

PARTS = ("overall", "P1_ee", "P2_ne", "P3_en", "P4_nn", "NS_sparse_warm")


def load_partitions(users: np.ndarray) -> dict[str, list[set[int]]]:
    """Ground-truth sets aligned to the stored user order (users with >=1 test positive)."""
    train = np.load(PDIR / "train.npy")
    test = np.load(BASE / "test.npy")
    new_u = np.load(PDIR / "new_users.npy").astype(bool)
    new_i = np.load(PDIR / "new_items.npy").astype(bool)
    i_deg = np.bincount(train[:, 1], minlength=len(new_i))
    edges = {"overall": test}
    for p in ("P1_ee", "P2_ne", "P3_en", "P4_nn"):
        edges[p] = np.load(PDIR / f"test_{p}.npy")
    ns = (~new_u[test[:, 0]]) & (~new_i[test[:, 1]]) & (i_deg[test[:, 1]] >= 1) & (i_deg[test[:, 1]] <= 5)
    edges["NS_sparse_warm"] = test[ns]
    pos = {int(u): r for r, u in enumerate(users)}
    out = {}
    for name, e in edges.items():
        gt: list[set[int]] = [set() for _ in users]
        for u, i in e:
            gt[pos[int(u)]].add(int(i))
        out[name] = gt
    info = {
        "NS_edges": int(ns.sum()),
        "NS_items": int(len(np.unique(test[ns, 1]))),
        "warm_items_deg1to5": int(((~new_i) & (i_deg >= 1) & (i_deg <= 5)).sum()),
        "cold_items": int(new_i.sum()),
        "P2_edges": int(len(edges["P2_ne"])),
    }
    return out, info


def per_user(top: np.ndarray, gt: list[set[int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    disc = 1.0 / np.log2(np.arange(K) + 2)
    idcg = np.cumsum(disc)
    n = len(gt)
    hits = np.zeros(n)
    rel = np.zeros(n)
    nd = np.full(n, np.nan)
    for r, g in enumerate(gt):
        if not g:
            continue
        h = np.fromiter((int(x) in g for x in top[r, :K]), dtype=bool, count=K)
        hits[r] = h.sum()
        rel[r] = len(g)
        nd[r] = (h * disc).sum() / idcg[min(len(g), K) - 1]
    return hits, rel, nd


def group_stats(name: str, seeds, gts, users_ref):
    """Seed-averaged per-user hits and ndcg per partition; None if any run is missing."""
    acc = {p: [np.zeros(len(users_ref)), None, np.zeros(len(users_ref))] for p in PARTS}
    for s in seeds:
        f = RANK / f"{GROUPS[name].format(s=s)}.npz"
        if not f.exists():
            return None
        z = np.load(f)
        assert np.array_equal(z["users"], users_ref)
        for p in PARTS:
            h, rel, nd = per_user(z["top50"], gts[p])
            acc[p][0] += h / len(seeds)
            acc[p][1] = rel
            acc[p][2] += np.nan_to_num(nd) / len(seeds)
    return acc


def compare(a, b, rel, boot, perm, rng):
    m = rel > 0
    dh = (a[0] - b[0])[m]
    dn = (a[2] - b[2])[m]
    r = rel[m]
    n = m.sum()
    est = {"recall": dh.sum() / r.sum(), "ndcg": dn.mean()}
    lo_hi = {}
    for key in est:
        vals = np.empty(boot)
        for s in range(0, boot, 250):
            idx = rng.integers(0, n, size=(min(250, boot - s), n))
            if key == "recall":
                vals[s : s + idx.shape[0]] = dh[idx].sum(1) / r[idx].sum(1)
            else:
                vals[s : s + idx.shape[0]] = dn[idx].mean(1)
        lo_hi[key] = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))
    pv = {}
    for key, d in (("recall", dh), ("ndcg", dn)):
        obs = abs(d.sum())
        cnt = 0
        for s in range(0, perm, 250):
            sg = rng.choice((-1.0, 1.0), size=(min(250, perm - s), n))
            cnt += int((np.abs((sg * d).sum(1)) >= obs - 1e-12).sum())
        pv[key] = (cnt + 1) / (perm + 1)
    return est, lo_hi, pv, int(n)


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj.tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--perm", type=int, default=10000)
    args = ap.parse_args()
    rng = np.random.default_rng(2026)

    users = np.load(RANK / "simgcl_gowalla_B5_seed42.npz")["users"]
    gts, info = load_partitions(users)
    print("partition info:", info)

    cache = {}
    rows = []
    for a_name, b_name in COMPARISONS:
        seeds = SEEDS3
        for nm in (a_name, b_name):
            if nm not in cache:
                cache[nm] = group_stats(nm, SEEDS3, gts, users)
        a, b = cache[a_name], cache[b_name]
        if a is None or b is None:
            seeds = (42,)
            a = group_stats(a_name, seeds, gts, users)
            b = group_stats(b_name, seeds, gts, users)
            if a is None or b is None:
                print(f"skip {a_name} vs {b_name}: runs missing")
                continue
        for p in PARTS:
            rel = a[p][1]
            est, ci, pv, n = compare(a[p], b[p], rel, args.boot, args.perm, rng)
            mA = {"recall": a[p][0][rel > 0].sum() / rel.sum(), "ndcg": a[p][2][rel > 0].mean()}
            mB = {"recall": b[p][0][rel > 0].sum() / rel.sum(), "ndcg": b[p][2][rel > 0].mean()}
            for key in ("recall", "ndcg"):
                rows.append({
                    "A": a_name, "B": b_name, "seeds": "/".join(map(str, seeds)), "partition": p,
                    "metric": f"{key}@20", "n_users": n, "A_value": mA[key], "B_value": mB[key],
                    "diff": est[key], "ci_lo": ci[key][0], "ci_hi": ci[key][1],
                    "ci_excludes_0": not (ci[key][0] <= 0 <= ci[key][1]), "p_perm": pv[key],
                })
        print(f"done {a_name} vs {b_name} (seeds {seeds})", flush=True)

    for r, ph in zip(rows, holm([r["p_perm"] for r in rows])):
        r["p_holm"] = ph
    out = HERE / "paired_stats_gowalla_B5.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (HERE / "paired_stats_info.json").write_text(
        json.dumps({**info, "boot": args.boot, "perm": args.perm, "rng_seed": 2026,
                    "n_tests_holm": len(rows)}, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
