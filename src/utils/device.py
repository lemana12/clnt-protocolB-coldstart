"""Device / AMP / TF32 / VRAM helpers for RTX 3070 Laptop (8 GB)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DeviceInfo:
    device: "torch.device"
    amp: bool
    tf32: bool
    name: str


def setup_device(prefer_cuda: bool = True, amp: bool = True, tf32: bool = True) -> DeviceInfo:
    import torch

    use_cuda = prefer_cuda and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    name = torch.cuda.get_device_name(0) if use_cuda else "cpu"

    if use_cuda and tf32:
        # TF32 APIs exist from torch 1.7+; matmul precision helper is torch>=2.0
        if hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass

    amp = bool(amp and use_cuda)
    return DeviceInfo(device=device, amp=amp, tf32=tf32 and use_cuda, name=name)


def get_peak_vram_mb() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024**2)


def reset_peak_vram() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
