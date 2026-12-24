"""Aggregate result.json files under results/checkpoints into a CSV table."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = []
    for path in sorted((ROOT / "results" / "checkpoints").glob("*/result.json")):
        if "smoke" in path.parent.name:
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        ds = r.get("dataset", {})
        row = {
            "run": path.parent.name,
            "method": r.get("method"),
            "dataset": ds.get("name"),
            "protocol": ds.get("protocol"),
            "K": ds.get("K"),
            "best_epoch": r.get("best_epoch"),
            "best_val_ndcg20": r.get("best_val_primary"),
            "wall_s": r.get("wall_seconds"),
            "peak_vram_mb": r.get("peak_vram_mb"),
        }
        for part in ("overall", "P1_ee", "P2_ne", "P3_en", "P4_nn"):
            m = r.get("test", {}).get(part, {})
            for metric in ("recall@20", "ndcg@20", "recall@10", "ndcg@10", "recall@50", "ndcg@50"):
                row[f"test_{part}_{metric}"] = m.get(metric)
        rows.append(row)

    out = ROOT / "results" / "tables" / "m3_baselines.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        print("No results yet")
        return 1
    fields = list(rows[0].keys())
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out} ({len(rows)} runs)")
    for row in rows:
        print(
            f"{row['run']}: overall R@20={row['test_overall_recall@20']:.4f} "
            f"N@20={row['test_overall_ndcg@20']:.4f} "
            f"P1={row['test_P1_ee_recall@20']:.4f} P2={row['test_P2_ne_recall@20']:.4f} "
            f"P3={row['test_P3_en_recall@20']:.4f} P4={row['test_P4_nn_recall@20']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
