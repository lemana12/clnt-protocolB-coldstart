"""CSV + TensorBoard helpers (no W&B)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


class CSVLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fieldnames: list[str] | None = None

    def log(self, row: dict[str, Any]) -> None:
        write_header = not self.path.exists()
        if self._fieldnames is None:
            self._fieldnames = list(row.keys())
        else:
            # extend columns if new keys appear
            for k in row:
                if k not in self._fieldnames:
                    self._fieldnames.append(k)
        with self.path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(row)


def make_tb_writer(log_dir: str | Path, run_name: str):
    from torch.utils.tensorboard import SummaryWriter

    path = Path(log_dir) / run_name
    path.mkdir(parents=True, exist_ok=True)
    return SummaryWriter(log_dir=str(path))
