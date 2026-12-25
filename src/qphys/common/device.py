"""CPU or GPU: one place that decides where a network is trained.

==============  ==============================================================
``cpu``         the CPU (default)
``auto``        an NVIDIA GPU that passes a self-test, else the CPU
``cuda[:N]``    that NVIDIA GPU, else the CPU with a warning
==============  ==============================================================

QPHYS_DEVICE overrides the choice without touching code. The networks work in float64, which Apple
GPUs do not have, so only NVIDIA ones are offered. CPU and GPU runs agree
closely, not to the 1e-9 that `qphys verify` asks for.
"""

from __future__ import annotations

import os
import warnings

import torch

ENV = "QPHYS_DEVICE"
_GPU_OK: dict[str, bool] = {}


def gpu_ok(name: str) -> bool:
    """True if `name` is present and a small forward and backward pass on it
    agrees with the CPU. Cached per process. A driver can report a GPU that
    then fails, or a torch build can be too old for it."""
    if name not in _GPU_OK:
        ok = False
        try:
            present = name.startswith("cuda") and torch.cuda.is_available()
            if present:
                a = torch.randn(64, 64, generator=torch.Generator().manual_seed(0))
                x = a.to(name).requires_grad_(True)
                y = torch.tanh(x @ x).sum()
                y.backward()
                ref = torch.tanh(a @ a).sum().item()
                finite = x.grad is not None and bool(torch.isfinite(x.grad).all())
                ok = finite and abs(y.item() - ref) < 1e-3 * (1 + abs(ref))
        except Exception:  # any failure means: do not use it
            ok = False
        _GPU_OK[name] = ok
    return _GPU_OK[name]


def pick_device(name: str | torch.device = "cpu") -> torch.device:
    """The device for a request (see the table above); QPHYS_DEVICE
    overrides `name`."""
    name = (os.environ.get(ENV) or str(name)).lower()
    if name.split(":")[0] not in ("auto", "cuda", "cpu"):
        raise ValueError(f"unknown device {name!r}: use auto, cuda, cuda:N or cpu")
    if name == "auto":
        return torch.device("cuda" if gpu_ok("cuda") else "cpu")
    if name != "cpu" and not gpu_ok(name):
        warnings.warn(
            f"{name} is not available or not working; using the CPU", stacklevel=2
        )
        return torch.device("cpu")
    return torch.device(name)
