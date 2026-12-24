"""Mean and sample SD over seeds for the manuscript headline table (Gowalla, Protocol B, K=5)."""

from __future__ import annotations

import json

import numpy as np

from paired_stats import HERE, RANK, SEEDS3, load_partitions, per_user

ROWS = [
    ("MostPop", ["mostpop_gowalla_B5"]),
    ("ItemKNN", ["itemknn_gowalla_B5"]),
    ("LightGCN", [f"lightgcn_gowalla_B5_seed{s}" for s in SEEDS3]),
    ("SimGCL", [f"simgcl_gowalla_B5_seed{s}" for s in SEEDS3]),
    ("GCLNT++ b2.0 degree", [f"gclntpp_degmask_gowalla_B5_seed{s}" for s in SEEDS3]),
    ("GCLNT++ b2.0 designated", [f"gclntpp_gowalla_B5_seed{s}" for s in SEEDS3]),
    ("T1 b1.0", [f"gclntx_t1_b10_l10_gowalla_B5_seed{s}" for s in SEEDS3]),
    ("T1 b1.5 designated", [f"gclntx_t1_b15_l10_gowalla_B5_seed{s}" for s in SEEDS3]),
    ("T2+T3 b1.0", [f"gclntx_t2t3_b10_l10_gowalla_B5_seed{s}" for s in SEEDS3]),
    ("T2+T3 b1.5 degree", [f"gclntx_t2t3_b15_l10_degmask_gowalla_B5_seed{s}" for s in SEEDS3]),
    ("T2+T3 b1.5 designated", [f"gclntx_t2t3_b15_l10_gowalla_B5_seed{s}" for s in SEEDS3]),
]
COLS = [("overall", "R"), ("overall", "N"), ("P2_ne", "R"), ("P2_ne", "N"), ("P4_nn", "R"), ("NS_sparse_warm", "R")]


def main() -> None:
    users = np.load(RANK / "simgcl_gowalla_B5_seed42.npz")["users"]
    gts, _ = load_partitions(users)
    out = {}
    for name, files in ROWS:
        vals = {f"{p}_{m}": [] for p, m in COLS}
        for f in files:
            top = np.load(RANK / f"{f}.npz")["top50"]
            for p, m in COLS:
                h, rel, nd = per_user(top, gts[p])
                vals[f"{p}_{m}"].append(h.sum() / rel.sum() if m == "R" else float(np.nanmean(nd)))
        out[name] = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                         "per_seed": [float(x) for x in v]} for k, v in vals.items()}
        print(name, " ".join(f"{k}={out[name][k]['mean']:.4f}" + (f" sd {out[name][k]['sd']:.4f}" if out[name][k]['sd'] is not None else "") for k in vals))
    (HERE / "manuscript_numbers.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
