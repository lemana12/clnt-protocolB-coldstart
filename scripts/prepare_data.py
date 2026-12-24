"""M1b: process datasets with protocol B (primary) + A (secondary) + C appendix."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import PAPER_STATS, process_raw_dataset


def main():
    raw_root = ROOT / "data" / "raw"
    out_root = ROOT / "data" / "processed"
    names = ["gowalla", "yelp2018", "amazon-book"]
    all_stats = {}

    for name in names:
        print(f"\n=== Processing {name} ===")
        stats = process_raw_dataset(
            name=name,
            raw_dir=raw_root / name,
            out_dir=out_root / name,
            split_seed=2020,
            Ks=(1, 3, 5),
            longtail_quantile=0.10,
            cold_user_frac=0.20,
            cold_item_frac=0.20,
        )
        all_stats[name] = stats
        paper = PAPER_STATS[name]
        print(
            f"base: users={stats['n_users']} items={stats['n_items']} "
            f"inter={stats['n_interactions_all']} "
            f"deltas=({stats['vs_paper']['users_delta']},"
            f"{stats['vs_paper']['items_delta']},"
            f"{stats['vs_paper']['interactions_delta']}) "
            f"leakage={stats['leakage']['ok']}"
        )
        for K in (1, 3, 5):
            m = stats["protocols"]["B_simulated"][f"K{K}"]
            tp = m["test_partitions"]
            print(
                f"  B K={K}: cold_u={m['n_cold_users']} cold_i={m['n_cold_items']} "
                f"train {m['n_train_full']}->{m['n_train_sparse']} "
                f"test P1={tp['P1_ee']} P2={tp['P2_ne']} P3={tp['P3_en']} P4={tp['P4_nn']} "
                f"subset={m['sparse_subset_of_full_train']} leak={m['leakage_sparse']['ok']}"
            )
        a = stats["protocols"]["A_longtail"]
        print(
            f"  A longtail q=0.1: cold_u={a['n_cold_users']} cold_i={a['n_cold_items']} "
            f"thr_u={a['user_degree_threshold']} thr_i={a['item_degree_threshold']} "
            f"test {a['test_partitions']}"
        )
        c = stats["protocols"]["C_leq5"]
        print(
            f"  C <=5: cold_u={c['n_cold_users']} cold_i={c['n_cold_items']} "
            f"test {c['test_partitions']}"
        )

    summary_path = out_root / "m1_stats.json"
    summary_path.write_text(json.dumps(all_stats, indent=2), encoding="utf-8")

    # CSV for protocol B default K=5
    table_path = ROOT / "results" / "tables" / "m1b_protocol_stats.csv"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "dataset,protocol,param,users,items,interactions,train_edges,cold_users,cold_items,"
        "P1,P2,P3,P4,leakage_ok"
    ]
    for name, s in all_stats.items():
        for K in (1, 3, 5):
            m = s["protocols"]["B_simulated"][f"K{K}"]
            tp = m["test_partitions"]
            lines.append(
                f"{name},B_simulated,K{K},{s['n_users']},{s['n_items']},{s['n_interactions_all']},"
                f"{m['n_train_sparse']},{m['n_cold_users']},{m['n_cold_items']},"
                f"{tp['P1_ee']},{tp['P2_ne']},{tp['P3_en']},{tp['P4_nn']},{m['leakage_sparse']['ok']}"
            )
        a = s["protocols"]["A_longtail"]
        tp = a["test_partitions"]
        lines.append(
            f"{name},A_longtail,q0.10,{s['n_users']},{s['n_items']},{s['n_interactions_all']},"
            f"{a['n_train']},{a['n_cold_users']},{a['n_cold_items']},"
            f"{tp['P1_ee']},{tp['P2_ne']},{tp['P3_en']},{tp['P4_nn']},True"
        )
        c = s["protocols"]["C_leq5"]
        tp = c["test_partitions"]
        lines.append(
            f"{name},C_leq5,t5,{s['n_users']},{s['n_items']},{s['n_interactions_all']},"
            f"{s['n_train']},{c['n_cold_users']},{c['n_cold_items']},"
            f"{tp['P1_ee']},{tp['P2_ne']},{tp['P3_en']},{tp['P4_nn']},True"
        )
    table_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {summary_path}")
    print(f"Wrote {table_path}")
    print("Primary for experiments: protocol_B/K5 (sensitivity K1,K3). Secondary: protocol_A_longtail.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
