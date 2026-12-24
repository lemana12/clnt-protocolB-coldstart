"""Seed-mean Recall@20 / NDCG@20 per partition (incl. natural-sparse) for every group with stored rankings."""

from __future__ import annotations

import csv

import numpy as np

from paired_stats import GROUPS, HERE, PARTS, RANK, SEEDS3, load_partitions, per_user

EXTRA = {"MostPop": "mostpop_gowalla_B5", "ItemKNN": "itemknn_gowalla_B5"}


def main() -> None:
    users = np.load(RANK / "simgcl_gowalla_B5_seed42.npz")["users"]
    gts, _ = load_partitions(users)
    rows = []
    entries = [(g, [GROUPS[g].format(s=s) for s in SEEDS3]) for g in GROUPS]
    entries += [(g, [f]) for g, f in EXTRA.items()]
    for name, files in entries:
        files = [f for f in files if (RANK / f"{f}.npz").exists()]
        if not files:
            continue
        row = {"method": name, "n_runs": len(files)}
        for p in PARTS:
            rec, nd = [], []
            for f in files:
                h, rel, n = per_user(np.load(RANK / f"{f}.npz")["top50"], gts[p])
                rec.append(h.sum() / rel.sum())
                nd.append(np.nanmean(n))
            row[f"{p}_R20"] = np.mean(rec)
            row[f"{p}_R20_sd"] = np.std(rec, ddof=1) if len(rec) > 1 else np.nan
            row[f"{p}_N20"] = np.mean(nd)
        rows.append(row)
        print(name, len(files), {p: round(row[f"{p}_R20"], 5) for p in PARTS}, flush=True)
    with (HERE / "partition_table_gowalla_B5.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
