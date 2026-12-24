"""M2 smoke test: load Gowalla protocol B/K5, random embeddings, run all-rank eval."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.rec_dataset import RecDataset
from src.eval.evaluator import Evaluator, flatten_metrics
from src.utils.device import get_peak_vram_mb, reset_peak_vram, setup_device
from src.utils.seed import set_seed


def main():
    set_seed(42)
    info = setup_device(prefer_cuda=True, amp=False, tf32=True)
    device = info.device
    print(f"device={device} gpu={info.name}")

    data = RecDataset(
        name="gowalla",
        processed_root=ROOT / "data" / "processed",
        protocol="B",
        K=5,
        device=device,
    )
    print("dataset:", json.dumps(data.summary(), indent=2))

    # Build adj to ensure graph loads
    adj = data.get_norm_adj(device)
    print(f"adj nnz={adj._nnz()} shape={tuple(adj.shape)}")

    dim = 64
    # random unit-ish embeddings (untrained baseline for harness check)
    user_emb = torch.randn(data.n_users, dim, device=device)
    item_emb = torch.randn(data.n_items, dim, device=device)
    user_emb = torch.nn.functional.normalize(user_emb, dim=1)
    item_emb = torch.nn.functional.normalize(item_emb, dim=1)

    mask_extra = data.val_user_dict  # mask val when testing
    evaluator = Evaluator(
        n_users=data.n_users,
        n_items=data.n_items,
        train_user_dict=data.train_user_dict,
        ks=[10, 20, 50],
        user_chunk_size=512,
        mask_extra=mask_extra,
    )

    reset_peak_vram()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    part_dicts = {
        k: data.partition_user_dict("test", k) for k in ("P1_ee", "P2_ne", "P3_en", "P4_nn")
    }
    results = evaluator.evaluate_partitions(
        user_emb,
        item_emb,
        partition_dicts=part_dicts,
        overall_dict=data.test_user_dict,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak = get_peak_vram_mb()

    flat = flatten_metrics(results)
    report = {
        "device": str(device),
        "gpu": info.name,
        "dataset": data.summary(),
        "eval_seconds": dt,
        "peak_vram_mb": peak,
        "user_chunk_size": 512,
        "metrics_random_emb": flat,
        "note": "Random embeddings — metrics should be near chance; harness validity check only.",
    }
    out = ROOT / "results" / "tables" / "m2_smoke_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
