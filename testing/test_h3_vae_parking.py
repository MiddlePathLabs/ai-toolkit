"""MiniMax-H3 sampling: the VAE leaves the gpu for denoising only when VRAM is tight."""
from types import SimpleNamespace

import pytest
import torch

from extensions_built_in.diffusion_models.minimax_h3 import minimax_h3 as h3

GB = 1024**3


class _Vae:
    def __init__(self, device):
        self.device = torch.device(device)

    def to(self, device):
        self.device = torch.device(device)


def _park(monkeypatch, *, free_gb, rows=7500, low_vram=False, device="cuda:0"):
    monkeypatch.setattr(h3, "flush", lambda: None)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda _d=None: (int(free_gb * GB), 32 * GB)
    )
    model = SimpleNamespace(low_vram=low_vram, vae=_Vae(device))
    model._denoise_needs_vae_room = (
        lambda n: h3.MinimaxH3Model._denoise_needs_vae_room(model, n)
    )
    h3.MinimaxH3Model._park_vae_for_denoise(model, rows)
    return model.vae.device.type


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        (dict(free_gb=2.9), "cpu"),  # 5090 holding the int8 DiT and the VAE
        (dict(free_gb=60), "cuda"),  # roomy card: no pointless round trip
        (dict(free_gb=12), "cuda"),
        (dict(free_gb=12, rows=20000), "cpu"),  # longer clip, same card
        (dict(free_gb=60, low_vram=True), "cpu"),
        (dict(free_gb=2.9, device="cpu"), "cpu"),
    ],
)
def test_vae_parking(monkeypatch, kwargs, expected):
    assert _park(monkeypatch, **kwargs) == expected
