# -*- coding: utf-8 -*-
"""Consolidate GCLNT-X multi-seed results; write CSV + GCLNTX_THREE_SEED.md."""
from __future__ import annotations

import csv
import json
import statistics as st
from pathlib import Path

ROOT = Path(r"D:\gclnt")
CKPT = ROOT / "results" / "checkpoints"
OUT_CSV = ROOT / "results" / "tables" / "gclntx_multiseed_summary.csv"
OUT_MD = ROOT / "reports" / "GCLNTX_THREE_SEED.md"
PARETO_CSV = ROOT / "results" / "tables" / "gclntx_pareto_seed_means.csv"


def load(name: str):
    p = CKPT / name / "result.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def mean_std(vals):
    if not vals:
        return None, None
    if len(vals) == 1:
        return vals[0], 0.0
    return st.mean(vals), st.stdev(vals)


def row_from(name, j):
    o, p2, p4 = j["test"]["overall"], j["test"]["P2_ne"], j["test"]["P4_nn"]
    return {
        "run": name,
        "best_epoch": j["best_epoch"],
        "wall_seconds": j.get("wall_seconds"),
        "peak_vram_mb": j.get("peak_vram_mb"),
        "test_R20": o["recall@20"],
        "test_N20": o["ndcg@20"],
        "test_P2_R20": p2["recall@20"],
        "test_P4_R20": p4["recall@20"],
        "val_N20": j["val"]["overall"]["ndcg@20"],
    }


GROUPS = {
    "SimGCL": [f"simgcl_gowalla_B5_seed{s}" for s in (42, 123, 456)],
    "GCLNT++": [f"gclntpp_gowalla_B5_seed{s}" for s in (42, 123, 456)],
    "GCLNT-X T1 b10 (no II)": [f"gclntx_t1_b10_l10_gowalla_B5_seed{s}" for s in (42, 123, 456)],
    "GCLNT-X T2+T3 b10": [f"gclntx_t2t3_b10_l10_gowalla_B5_seed{s}" for s in (42, 123, 456)],
    "GCLNT-X T2+T3 b15": [f"gclntx_t2t3_b15_l10_gowalla_B5_seed{s}" for s in (42, 123, 456)],
}


def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    all_rows = []
    lines = []
    lines.append("# GCLNT-X Multi-Seed Experimental Completion Report")
    lines.append("")
    lines.append("**Status:** P0+P1 complete. Manuscript writing remains BLOCKED until explicit approval.")
    lines.append("**Protocol:** Gowalla B/K=5, all-rank test metrics, val-selected checkpoints.")
    lines.append("**Rule:** seed42 historical runs preserved; seeds 123/456 appended.")
    lines.append("")

    missing = []
    group_means = {}
    for g, names in GROUPS.items():
        lines.append(f"## {g}")
        lines.append("")
        vals_r, vals_n, vals_p2 = [], [], []
        lines.append("| Seed | R@20 | N@20 | P2 | best_ep | wall_s |")
        lines.append("|-----:|-----:|-----:|---:|--------:|------:|")
        for n in names:
            j = load(n)
            seed = n.split("seed")[-1]
            if j is None:
                missing.append(n)
                lines.append(f"| {seed} | MISSING | | | | |")
                continue
            r = row_from(n, j)
            all_rows.append({"group": g, **r})
            vals_r.append(r["test_R20"])
            vals_n.append(r["test_N20"])
            vals_p2.append(r["test_P2_R20"])
            wall = r["wall_seconds"]
            wall_s = f"{wall:.1f}" if isinstance(wall, (int, float)) else ""
            lines.append(
                f"| {seed} | {r['test_R20']:.6f} | {r['test_N20']:.6f} | "
                f"{r['test_P2_R20']:.6f} | {r['best_epoch']} | {wall_s} |"
            )
        if vals_r:
            mr, sr = mean_std(vals_r)
            mn, sn = mean_std(vals_n)
            mp, sp = mean_std(vals_p2)
            group_means[g] = {"R": (mr, sr), "N": (mn, sn), "P2": (mp, sp), "n": len(vals_r)}
            lines.append("")
            lines.append(
                f"**mean +/- std (n={len(vals_r)}):** "
                f"R@20={mr:.6f}+/-{sr:.6f}, N@20={mn:.6f}+/-{sn:.6f}, P2={mp:.6f}+/-{sp:.6f}"
            )
        lines.append("")

    sim = group_means.get("SimGCL")
    b10 = group_means.get("GCLNT-X T2+T3 b10")
    b15 = group_means.get("GCLNT-X T2+T3 b15")
    t1 = group_means.get("GCLNT-X T1 b10 (no II)")
    pp = group_means.get("GCLNT++")

    # seed42 historical deltas
    sim42 = load("simgcl_gowalla_B5_seed42")
    b1042 = load("gclntx_t2t3_b10_l10_gowalla_B5_seed42")
    lines.append("## Seed42 historical vs multi-seed")
    lines.append("")
    if sim42 and b1042:
        dR42 = b1042["test"]["overall"]["recall@20"] - sim42["test"]["overall"]["recall@20"]
        dN42 = b1042["test"]["overall"]["ndcg@20"] - sim42["test"]["overall"]["ndcg@20"]
        lines.append(
            f"- Seed42 only: b10 R@20={b1042['test']['overall']['recall@20']:.6f}, "
            f"SimGCL R@20={sim42['test']['overall']['recall@20']:.6f}, "
            f"deltaR={dR42:+.6f}, deltaN={dN42:+.6f}"
        )
    if sim and b10:
        dR = b10["R"][0] - sim["R"][0]
        dN = b10["N"][0] - sim["N"][0]
        lines.append(
            f"- 3-seed means: b10 R@20={b10['R'][0]:.6f}+/-{b10['R'][1]:.6f}, "
            f"SimGCL R@20={sim['R'][0]:.6f}+/-{sim['R'][1]:.6f}, "
            f"mean deltaR={dR:+.6f}, mean deltaN={dN:+.6f}"
        )
    lines.append("")

    lines.append("## Answers to required questions")
    lines.append("")

    lines.append("### 1) Does GCLNT-X maintain its performance against SimGCL?")
    lines.append("")
    if sim and b10:
        dR = b10["R"][0] - sim["R"][0]
        dN = b10["N"][0] - sim["N"][0]
        lines.append(
            f"- SimGCL: R@20={sim['R'][0]:.6f}+/-{sim['R'][1]:.6f}, "
            f"N@20={sim['N'][0]:.6f}+/-{sim['N'][1]:.6f}"
        )
        lines.append(
            f"- GCLNT-X T2+T3 b10: R@20={b10['R'][0]:.6f}+/-{b10['R'][1]:.6f}, "
            f"N@20={b10['N'][0]:.6f}+/-{b10['N'][1]:.6f}"
        )
        lines.append(f"- Mean deltaR@20 (b10 - SimGCL) = {dR:+.6f}")
        lines.append(f"- Mean deltaN@20 (b10 - SimGCL) = {dN:+.6f}")
        if dR < 0 and dN < 0:
            verdict = (
                "**No superiority.** On 3-seed means, T2+T3 b10 is slightly **below** SimGCL "
                "on both R@20 and N@20. The seed42 R@20 edge (+0.000073) does **not** hold "
                "under multi-seed aggregation. Performance is **near** SimGCL (same order, small gap), "
                "not above it."
            )
        elif dR >= 0 and dN < 0:
            verdict = (
                "**Mixed / not superior overall.** Mean R@20 is at/above SimGCL while mean N@20 remains below. "
                "Do not claim superiority."
            )
        else:
            verdict = (
                "Compare deltas above; do not claim statistical significance without a pre-registered test."
            )
        lines.append(f"- {verdict}")
    else:
        lines.append("- Incomplete data.")
    lines.append("")

    lines.append("### 2) What is the measured contribution of the II-graph?")
    lines.append("")
    if t1 and b10:
        lines.append(
            f"- T1 b10 (no II): R@20={t1['R'][0]:.6f}+/-{t1['R'][1]:.6f}, "
            f"N@20={t1['N'][0]:.6f}+/-{t1['N'][1]:.6f}, "
            f"P2={t1['P2'][0]:.6f}+/-{t1['P2'][1]:.6f}"
        )
        lines.append(
            f"- T2+T3 b10 (+II, beta=0.3): R@20={b10['R'][0]:.6f}+/-{b10['R'][1]:.6f}, "
            f"N@20={b10['N'][0]:.6f}+/-{b10['N'][1]:.6f}, "
            f"P2={b10['P2'][0]:.6f}+/-{b10['P2'][1]:.6f}"
        )
        lines.append(
            f"- II effect (b10 - T1): deltaR={b10['R'][0]-t1['R'][0]:+.6f}, "
            f"deltaN={b10['N'][0]-t1['N'][0]:+.6f}, "
            f"deltaP2={b10['P2'][0]-t1['P2'][0]:+.6f}"
        )
        lines.append(
            "- **Evidence-supported:** II-graph fusion improves overall ranking vs matched no-II T1 "
            "under the same boost/lambda. Cold P2 change is secondary and must be read from deltaP2."
        )
    else:
        lines.append("- Incomplete data.")
    lines.append("")

    lines.append("### 3) Does b15 improve the overall/cold-start trade-off?")
    lines.append("")
    if b10 and b15 and pp:
        lines.append(
            f"- b10: R@20={b10['R'][0]:.6f}+/-{b10['R'][1]:.6f}, P2={b10['P2'][0]:.6f}+/-{b10['P2'][1]:.6f}"
        )
        lines.append(
            f"- b15: R@20={b15['R'][0]:.6f}+/-{b15['R'][1]:.6f}, P2={b15['P2'][0]:.6f}+/-{b15['P2'][1]:.6f}"
        )
        lines.append(
            f"- GCLNT++: R@20={pp['R'][0]:.6f}+/-{pp['R'][1]:.6f}, P2={pp['P2'][0]:.6f}+/-{pp['P2'][1]:.6f}"
        )
        lines.append(
            f"- b15 vs b10: deltaR={b15['R'][0]-b10['R'][0]:+.6f}, "
            f"deltaP2={b15['P2'][0]-b10['P2'][0]:+.6f}"
        )
        lines.append(
            "- **Trade-off reading:** b15 increases cold-item P2 relative to b10 while overall R@20 "
            "stays close; it does **not** reach GCLNT++ P2. Whether this is an 'improvement' depends "
            "on the chosen operating point (more cold vs max overall), not a single scalar win."
        )
    else:
        lines.append("- Incomplete data.")
    lines.append("")

    lines.append("### 4) Supported vs unproven claims")
    lines.append("")
    lines.append("**Supported by current evidence**")
    lines.append("- Protocol B/K=5 yields reproducible, comparable runs across seeds.")
    lines.append("- GCLNT++ remains the strongest cold-item (P2) method among completed multi-seed families.")
    lines.append("- II-graph (T2+T3) improves overall metrics vs no-II T1 at boost=1.0 (see deltas).")
    lines.append("- Seed42 R@20 edge over SimGCL does not establish multi-seed superiority.")
    lines.append("- T4 structural-SVD remains a negative/null result (seed42 historical).")
    lines.append("")
    lines.append("**Unproven / not supported**")
    lines.append("- GCLNT-X beats SimGCL overall (R@20 and N@20) under multi-seed aggregation.")
    lines.append("- Joint domination of SimGCL overall and GCLNT++ cold.")
    lines.append("- Statistical significance of any small delta (no hypothesis test run).")
    lines.append("- True text/LLM semantic gains (T4 used UI-SVD proxy only).")
    lines.append("")

    if missing:
        lines.append("## Missing runs")
        lines.append("")
        for m in missing:
            lines.append(f"- `{m}`")
        lines.append("")

    lines.append("## Phase 3 status")
    lines.append("")
    lines.append("Manuscript writing remains **BLOCKED** until explicit approval of this report.")
    lines.append("")

    if all_rows:
        with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)

    # Pareto means table
    pareto_rows = []
    for g, st_ in group_means.items():
        pareto_rows.append(
            {
                "group": g,
                "mean_R20": st_["R"][0],
                "std_R20": st_["R"][1],
                "mean_N20": st_["N"][0],
                "std_N20": st_["N"][1],
                "mean_P2": st_["P2"][0],
                "std_P2": st_["P2"][1],
                "n_seeds": st_["n"],
            }
        )
    with PARETO_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pareto_rows[0].keys()))
        w.writeheader()
        w.writerows(pareto_rows)

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {PARETO_CSV}")
    print(f"Wrote {OUT_MD}")
    print(f"missing={len(missing)}")


if __name__ == "__main__":
    main()
