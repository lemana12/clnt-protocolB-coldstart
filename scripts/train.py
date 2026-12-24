"""Train LightGCN / SGL (resumable).

Example:
  python scripts/train.py --config configs/lightgcn.yaml --dataset gowalla --seed 42
  python scripts/train.py --config configs/sgl.yaml --dataset gowalla --seed 42 --resume
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.rec_dataset import RecDataset
from src.train.trainer import Trainer
from src.utils.config import load_config
from src.utils.device import reset_peak_vram, setup_device
from src.utils.seed import set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--dataset", type=str, default="gowalla")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--protocol", type=str, default=None)
    ap.add_argument("--K", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--run-name", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override config epochs")
    ap.add_argument(
        "--set",
        action="append",
        default=[],
        help="dotted override e.g. gclntpp.cold_noise_boost=1.5 gclnt.lambda_cl=0.05",
    )
    args = ap.parse_args()

    cfg = load_config(ROOT / args.config)
    cfg["seed"] = args.seed
    if args.protocol:
        cfg.setdefault("data", {})["protocol"] = args.protocol
    if args.K is not None:
        cfg.setdefault("data", {})["K"] = args.K
    if args.epochs is not None:
        cfg.setdefault("train", {})["epochs"] = args.epochs
    for item in args.set:
        if "=" not in item:
            raise SystemExit(f"Bad --set {item!r}; expected key=value")
        key, raw = item.split("=", 1)
        # parse bool/int/float/str
        if raw.lower() in ("true", "false"):
            val: object = raw.lower() == "true"
        else:
            try:
                val = int(raw) if raw.isdigit() or (raw.startswith("-") and raw[1:].isdigit()) else float(raw)
            except ValueError:
                val = raw
        cur = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = val
        print(f"override {key}={val}")

    set_seed(args.seed)
    info = setup_device(
        prefer_cuda=cfg.get("device", "cuda") == "cuda",
        amp=bool(cfg.get("amp", False)),
        tf32=bool(cfg.get("tf32", True)),
    )
    reset_peak_vram()
    print(f"device={info.device} gpu={info.name} torch_cuda={info.device.type=='cuda'}")

    protocol = str(cfg.get("data", {}).get("protocol", "B"))
    K = int(cfg.get("data", {}).get("K", 5))
    data = RecDataset(
        name=args.dataset,
        processed_root=ROOT / cfg.get("data", {}).get("root", "data/processed"),
        protocol=protocol,
        K=K,
        device=info.device,
    )
    print("data:", data.summary())

    method = cfg.get("method", "lightgcn")
    run_name = args.run_name or f"{method}_{args.dataset}_B{K}_seed{args.seed}"
    run_dir = ROOT / "results" / "checkpoints" / run_name

    trainer = Trainer(cfg, data, info.device, run_dir)
    result = trainer.fit(resume=args.resume)
    print("DONE best_epoch", result["best_epoch"], "val", result["best_val_primary"])
    test = result["test"]["overall"]
    print("TEST overall", {k: test[k] for k in test})


if __name__ == "__main__":
    main()
