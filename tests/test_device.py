"""Where the law networks train, and that asking for a GPU is always safe."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from qphys.common import device  # noqa: E402
from qphys.lawlearn import lawnet as L  # noqa: E402


@pytest.fixture(autouse=True)
def no_override(monkeypatch):
    monkeypatch.delenv(device.ENV, raising=False)


def test_cpu_is_the_default_even_with_a_gpu(monkeypatch):
    monkeypatch.setattr(device, "gpu_ok", lambda n: True)
    assert device.pick_device().type == "cpu"
    assert device.pick_device("auto").type == "cuda"


def test_missing_gpu_warns_and_the_fit_still_runs(monkeypatch):
    monkeypatch.setattr(device, "gpu_ok", lambda n: False)
    monkeypatch.setenv(device.ENV, "cuda")
    x, v, a = L.relativistic_samples(64, 0.5, seed=0)
    with pytest.warns(UserWarning, match="using the CPU"):
        fit = L.train(x, v, a, steps=2)
    assert next(fit["net"].parameters()).device.type == "cpu"


def test_apple_gpus_are_refused_because_they_lack_float64():
    with pytest.raises(ValueError, match="unknown device"):
        device.pick_device("mps")
