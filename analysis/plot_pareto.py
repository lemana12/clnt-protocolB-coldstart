"""Grayscale-safe overall vs P2 plot (3-seed means, sample-SD error bars) from manuscript_numbers.json."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
TARGETS = [HERE / "fig_pareto.png"]

# name in json, label, marker, filled (True = no privileged label used)
POINTS = [
    ("SimGCL", "SimGCL", "s", True),
    ("T1 b1.0", "T1 b=1.0", "v", True),
    ("T2+T3 b1.0", "T2+T3 b=1.0", "^", True),
    ("T2+T3 b1.5 degree", "T2+T3 b=1.5 (degree)", "D", True),
    ("GCLNT++ b2.0 degree", "GCLNT++ (degree)", "o", True),
    ("T1 b1.5 designated", "T1 b=1.5 (designated)", "v", False),
    ("T2+T3 b1.5 designated", "T2+T3 b=1.5 (designated)", "D", False),
    ("GCLNT++ b2.0 designated", "GCLNT++ (designated)", "o", False),
]


def main() -> None:
    d = json.loads((HERE / "manuscript_numbers.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 8})
    fig, ax = plt.subplots(figsize=(4.6, 2.7), dpi=300)
    for key, label, mk, filled in POINTS:
        x, y = d[key]["overall_R"], d[key]["P2_ne_R"]
        ax.errorbar(x["mean"], y["mean"], xerr=x["sd"], yerr=y["sd"], fmt=mk, ms=5, color="black",
                    mfc="black" if filled else "white", mec="black", ecolor="0.45", elinewidth=0.7, capsize=2,
                    label=label)
    knn = d["ItemKNN"]
    ky = knn["P2_ne_R"]["mean"]
    ax.axhline(ky, ls=":", lw=0.9, color="0.3", zorder=0)
    ax.text(0.1299, ky + 0.0004, f"ItemKNN P2 = {ky:.4f} (overall {knn['overall_R']['mean']:.4f}, off scale)",
            fontsize=6.5, ha="right", va="bottom")
    ax.set_xlim(0.1255, 0.1300)
    ax.set_ylim(0.0, 0.0240)
    ax.set_xlabel("Overall Recall@20")
    ax.set_ylabel("P2 Recall@20 (cold items)")
    ax.grid(True, lw=0.3, color="0.85")
    ax.legend(fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), handletextpad=0.3)
    fig.tight_layout()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for png in TARGETS:
        for t in (png, png.with_suffix(".pdf")):
            if t.exists() and not list(t.parent.glob(f"fig_pareto_before_review_*{t.suffix}")):
                shutil.copy2(t, t.with_name(f"fig_pareto_before_review_{stamp}{t.suffix}"))
            fig.savefig(t, dpi=300, bbox_inches="tight")
            print("wrote", t)


if __name__ == "__main__":
    main()
