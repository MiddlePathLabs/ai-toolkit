import json
import os
import sys

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from lora_profile import main, profile  # noqa: E402
from toolkit.lora_svd import dense_delta, find_modules, module_singular_values  # noqa: E402


def test_lokr_singular_values_match_dense():
    g = torch.Generator().manual_seed(5)
    s = "lycoris_x"
    sd = {f"{s}.lokr_w1": torch.randn(3, 4, generator=g),
          f"{s}.lokr_w2_a": torch.randn(5, 2, generator=g),
          f"{s}.lokr_w2_b": torch.randn(2, 6, generator=g),
          f"{s}.alpha": torch.tensor(1.0)}
    (mod,) = find_modules(sd.keys())
    fast = module_singular_values(sd.get, mod)
    ref = torch.linalg.svdvals(dense_delta(sd.get, mod))
    assert torch.allclose(fast[: ref.numel()], ref, atol=1e-4)


def test_profile_shares_and_ranks(tmp_path):
    g = torch.Generator().manual_seed(6)
    sd = {}
    # block 0: rank-1 change, large; block 1: rank-4 change, small
    sd["m.blocks.0.attn.q.lora_A.weight"] = torch.randn(4, 16, generator=g)
    B0 = torch.zeros(12, 4)
    B0[:, 0] = 10 * torch.randn(12, generator=g)
    sd["m.blocks.0.attn.q.lora_B.weight"] = B0
    sd["m.blocks.1.mlp.fc1.lora_A.weight"] = torch.randn(4, 16, generator=g)
    sd["m.blocks.1.mlp.fc1.lora_B.weight"] = 0.1 * torch.randn(12, 4, generator=g)
    path = tmp_path / "l.safetensors"
    save_file(sd, str(path))

    p = profile(str(path))
    assert p["modules"] == 2
    assert list(p["blocks"]) == ["blocks.0", "blocks.1"]
    assert p["blocks"]["blocks.0"]["share"] > 0.95
    assert sum(b["share"] for b in p["blocks"].values()) == pytest.approx(1.0)
    assert p["blocks"]["blocks.0"]["retained"][1] == pytest.approx(1.0, abs=1e-6)
    assert p["max_rank"] == 4
    assert p["rank_for"]["0.9"] == 1
    assert p["module_rank_for"]["0.99"]["max"] >= 2
    assert set(p["types"]) == {"attn.q", "mlp.fc1"}


def test_main_writes_reports(tmp_path, capsys):
    g = torch.Generator().manual_seed(7)
    sd = {"lora_unet_blocks_0_q.lora_down.weight": torch.randn(2, 8, generator=g),
          "lora_unet_blocks_0_q.lora_up.weight": torch.randn(8, 2, generator=g),
          "lora_unet_blocks_0_q.alpha": torch.tensor(1.0)}
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    save_file(sd, str(a))
    save_file(sd, str(b))
    out = tmp_path / "rep"
    main([str(a), str(b), "--out", str(out)])
    data = json.loads((tmp_path / "rep.json").read_text(encoding="utf-8"))
    assert len(data) == 2 and data[0]["blocks"]["blocks.0"]["share"] == pytest.approx(1.0)
    page = (tmp_path / "rep.html").read_text(encoding="utf-8")
    assert "a.safetensors" in page and "b.safetensors" in page
    assert "rank for 95%" in capsys.readouterr().out
