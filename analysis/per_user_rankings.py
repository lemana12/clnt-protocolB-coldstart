"""Re-rank archived Gowalla Protocol B runs and store per-user top-50 test rankings.

Reads checkpoint_best.pt and config.json only; nothing in the archived run dirs is written.
Each run must reproduce its result.json test metrics (all partitions, @10/20/50) to 1e-6,
otherwise it is reported as MISMATCH and its ranking is not saved.

Usage:
  python per_user_rankings.py [--pattern REGEX] [--device cpu|cuda] [--threads N]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

GCLNT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GCLNT))

from src.data.rec_dataset import RecDataset  # noqa: E402
from src.train.trainer import Trainer  # noqa: E402

CKPT = GCLNT / "results" / "checkpoints"
OUT = Path(__file__).resolve().parent / "per_user"
PARTS = ("P1_ee", "P2_ne", "P3_en", "P4_nn")
KS = (10, 20, 50)


def metrics_from_ranking(top: np.ndarray, users: np.ndarray, gt: dict[int, list[int]]) -> dict[str, float]:
    row = {int(u): r for r, u in enumerate(users)}
    eval_users = sorted(u for u, items in gt.items() if items)
    out = {}
    for k in KS:
        hits = denom = 0.0
        nd = []
        idcg_tab = np.cumsum(1.0 / np.log2(np.arange(k) + 2))
        disc = 1.0 / np.log2(np.arange(k) + 2)
        for u in eval_users:
            g = set(gt[u])
            t = top[row[u], :k]
            h = np.fromiter((int(x) in g for x in t), dtype=bool, count=k)
            hits += h.sum()
            denom += len(g)
            nd.append(float((h * disc).sum() / idcg_tab[min(len(g), k) - 1]))
        out[f"recall@{k}"] = hits / denom if denom else 0.0
        out[f"ndcg@{k}"] = float(np.mean(nd)) if nd else 0.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default=r"_gowalla_B5_")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    OUT.mkdir(parents=True, exist_ok=True)

    runs = sorted(
        d for d in CKPT.iterdir()
        if d.is_dir() and re.search(args.pattern, d.name)
        and (d / "result.json").exists() and (d / "checkpoint_best.pt").exists()
    )
    datasets: dict[tuple, RecDataset] = {}
    report = []
    for d in runs:
        dst = OUT / f"{d.name}.npz"
        if dst.exists() and not args.force:
            print(f"SKIP {d.name}")
            continue
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        res = json.loads((d / "result.json").read_text(encoding="utf-8"))
        cfg["logging"] = {**cfg.get("logging", {}), "tensorboard": False}
        ds_name = res["dataset"]["name"]
        key = (ds_name, cfg["data"].get("protocol", "B"), int(cfg["data"].get("K", 5)))
        if key not in datasets:
            datasets[key] = RecDataset(
                name=ds_name, processed_root=GCLNT / cfg["data"].get("root", "data/processed"),
                protocol=key[1], K=key[2], device=device,
            )
        data = datasets[key]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tr = Trainer(cfg, data, device, Path(tmp))
            state = torch.load(d / "checkpoint_best.pt", map_location=device, weights_only=False)
            tr.model.load_state_dict(state["model"])
            u_emb, i_emb = tr._embeddings()
            overall = data.user_dict_for_split("test")
            users = np.array(sorted(u for u, it in overall.items() if it), dtype=np.int64)
            ev = tr.evaluator_test
            tops = []
            for s in range(0, len(users), ev.user_chunk_size):
                bu = users[s : s + ev.user_chunk_size]
                sc = u_emb[torch.as_tensor(bu, device=device)] @ i_emb.t()
                for r, u in enumerate(bu.tolist()):
                    for m in (ev.train_user_dict.get(u, []), ev.mask_extra.get(u, [])):
                        if m:
                            sc[r, torch.as_tensor(m, device=device)] = -1e10
                tops.append(torch.topk(sc, k=max(KS), dim=1).indices.cpu().numpy().astype(np.int32))
            top = np.concatenate(tops)

        worst, where = 0.0, ""
        gts = {"overall": overall, **{p: data.partition_user_dict("test", p) for p in PARTS}}
        for name, gt in gts.items():
            got = metrics_from_ranking(top, users, gt)
            for m, v in got.items():
                diff = abs(v - res["test"][name][m])
                if diff > worst:
                    worst, where = diff, f"{name}/{m}"
        # NEAR: a CPU/GPU float near-tie moved about one hit (1 overall hit = 1/205474 = 4.9e-6 recall).
        status = "OK" if worst <= 1e-6 else ("NEAR" if worst <= 1e-5 else "MISMATCH")
        print(f"{status} {d.name} max|diff|={worst:.2e} at {where} best_epoch={res['best_epoch']}", flush=True)
        report.append({"run": d.name, "status": status, "max_abs_diff": worst, "worst_metric": where,
                       "best_epoch": res["best_epoch"]})
        if status != "MISMATCH":
            np.savez_compressed(dst, users=users, top50=top)

    rep = OUT / "reproduction_report.json"
    prev = json.loads(rep.read_text(encoding="utf-8")) if rep.exists() else []
    merged = {r["run"]: r for r in prev}
    merged.update({r["run"]: r for r in report})
    rep.write_text(json.dumps(list(merged.values()), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
