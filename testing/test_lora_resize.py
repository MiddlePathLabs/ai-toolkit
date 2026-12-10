import os
import sys

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from lora_resize import resize  # noqa: E402
from toolkit.lora_svd import (  # noqa: E402
    block_id,
    dense_delta,
    energy_at,
    find_modules,
    module_leaf,
    pair_svd,
)


def _delta(sd, stem, down="lora_A", up="lora_B"):
    A = sd[f"{stem}.{down}.weight"].float()
    B = sd[f"{stem}.{up}.weight"].float()
    r = A.shape[0]
    alpha = sd.get(f"{stem}.alpha")
    scale = 1.0 if alpha is None else float(alpha) / r
    return scale * (B.reshape(B.shape[0], -1) @ A.reshape(r, -1))


def _low_rank_lora(path, stems, r=16, out=64, inn=48, style=("lora_A", "lora_B"), alpha=None, true_rank=None):
    g = torch.Generator().manual_seed(0)
    sd = {}
    for s in stems:
        A = torch.randn(r, inn, generator=g)
        B = torch.randn(out, r, generator=g)
        if true_rank is not None:
            B[:, true_rank:] = 0
        sd[f"{s}.{style[0]}.weight"] = A
        sd[f"{s}.{style[1]}.weight"] = B
        if alpha is not None:
            sd[f"{s}.alpha"] = torch.tensor(float(alpha))
    save_file(sd, str(path), metadata={"ss_network_dim": str(r), "sshs_model_hash": "x"})
    return sd


def test_pair_svd_is_exact():
    g = torch.Generator().manual_seed(1)
    A, B = torch.randn(8, 30, generator=g), torch.randn(20, 8, generator=g)
    U, S, Vh = pair_svd(A, B, 0.5)
    assert torch.allclose((U * S) @ Vh, 0.5 * B @ A, atol=1e-4)
    ref = torch.linalg.svdvals(0.5 * B @ A)[:8]
    assert torch.allclose(S, ref, atol=1e-4)


def test_resize_to_true_rank_is_lossless(tmp_path):
    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    sd = _low_rank_lora(src, ["diffusion_model.blocks.0.attn.q", "diffusion_model.blocks.1.mlp.fc1"], true_rank=6)
    summary = resize(str(src), str(dst), rank=6, log=lambda *_: None)
    out = load_file(str(dst))
    assert out["diffusion_model.blocks.0.attn.q.lora_A.weight"].shape == (6, 48)
    assert "diffusion_model.blocks.0.attn.q.alpha" not in out  # source had none: scale stays 1
    for s in ["diffusion_model.blocks.0.attn.q", "diffusion_model.blocks.1.mlp.fc1"]:
        assert torch.allclose(_delta(out, s), _delta(sd, s), atol=1e-3, rtol=1e-3)
    assert summary["mean_energy"] > 0.999999
    with safe_open(str(dst), "pt") as f:
        meta = f.metadata()
    assert meta["ss_network_dim"] == "6"
    assert "sshs_model_hash" not in meta


def test_truncation_matches_best_rank_k(tmp_path):
    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    sd = _low_rank_lora(src, ["lora_unet_blocks_3_attn_qkv"], style=("lora_down", "lora_up"), alpha=8)
    resize(str(src), str(dst), rank=4, log=lambda *_: None)
    out = load_file(str(dst))
    s = "lora_unet_blocks_3_attn_qkv"
    assert float(out[f"{s}.alpha"]) == 4.0
    U, S, Vh = torch.linalg.svd(_delta(sd, s, "lora_down", "lora_up"))
    best = (U[:, :4] * S[:4]) @ Vh[:4]
    assert torch.allclose(_delta(out, s, "lora_down", "lora_up"), best, atol=1e-3, rtol=1e-3)


def test_rank_for_scale_and_drop(tmp_path):
    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    stems = ["m.blocks.0.attn.q", "m.blocks.1.attn.q", "m.blocks.2.adaln.proj"]
    sd = _low_rank_lora(src, stems, true_rank=8)
    resize(str(src), str(dst), rank=2, rank_for=[r"blocks\.1\.=8"],
           scale=[r"blocks\.1\.=0.5"], drop=["adaln"], log=lambda *_: None)
    out = load_file(str(dst))
    assert out["m.blocks.0.attn.q.lora_A.weight"].shape[0] == 2
    assert out["m.blocks.1.attn.q.lora_A.weight"].shape[0] == 8
    assert not any(k.startswith("m.blocks.2.") for k in out)
    assert torch.allclose(_delta(out, "m.blocks.1.attn.q"), 0.5 * _delta(sd, "m.blocks.1.attn.q"), atol=1e-3, rtol=1e-3)


def test_negative_scale_flips_sign(tmp_path):
    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    sd = _low_rank_lora(src, ["m.blocks.0.q"], true_rank=4)
    resize(str(src), str(dst), rank=4, scale=[r"q=-1"], log=lambda *_: None)
    out = load_file(str(dst))
    assert torch.allclose(_delta(out, "m.blocks.0.q"), -_delta(sd, "m.blocks.0.q"), atol=1e-3, rtol=1e-3)


def test_min_energy_picks_smaller_rank(tmp_path):
    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    _low_rank_lora(src, ["m.blocks.0.q"], true_rank=3)
    resize(str(src), str(dst), rank=16, min_energy=0.999999, log=lambda *_: None)
    assert load_file(str(dst))["m.blocks.0.q.lora_A.weight"].shape[0] <= 3


def test_conv_pair_shapes_round_trip(tmp_path):
    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    g = torch.Generator().manual_seed(2)
    sd = {
        "lora_unet_conv.lora_down.weight": torch.randn(8, 4, 3, 3, generator=g),
        "lora_unet_conv.lora_up.weight": torch.randn(6, 8, 1, 1, generator=g),
        "lora_unet_conv.alpha": torch.tensor(8.0),
    }
    save_file(sd, str(src))
    resize(str(src), str(dst), rank=8, log=lambda *_: None)
    out = load_file(str(dst))
    # the change has rank <= min(out=6, r=8): the extra 2 components were zero
    assert out["lora_unet_conv.lora_down.weight"].shape == (6, 4, 3, 3)
    assert out["lora_unet_conv.lora_up.weight"].shape == (6, 6, 1, 1)
    assert torch.allclose(_delta(out, "lora_unet_conv", "lora_down", "lora_up"),
                          _delta(sd, "lora_unet_conv", "lora_down", "lora_up"), atol=1e-3, rtol=1e-3)


def test_lokr_converts_to_lora(tmp_path):
    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    g = torch.Generator().manual_seed(3)
    sd = {
        "lycoris_blocks_0_attn_q.lokr_w1": torch.randn(4, 4, generator=g),
        "lycoris_blocks_0_attn_q.lokr_w2_a": torch.randn(8, 2, generator=g),
        "lycoris_blocks_0_attn_q.lokr_w2_b": torch.randn(2, 6, generator=g),
        "lycoris_blocks_0_attn_q.alpha": torch.tensor(1.0),
    }
    save_file(sd, str(src))
    mods = find_modules(sd.keys())
    assert [m.kind for m in mods] == ["lokr"]
    get = sd.get
    dW = dense_delta(get, mods[0])
    expected = torch.kron(sd["lycoris_blocks_0_attn_q.lokr_w1"],
                          sd["lycoris_blocks_0_attn_q.lokr_w2_a"] @ sd["lycoris_blocks_0_attn_q.lokr_w2_b"]) * 0.5
    assert torch.allclose(dW, expected, atol=1e-5)
    resize(str(src), str(dst), rank=8, log=lambda *_: None)  # kron of rank 4 x rank 2 = rank 8: lossless
    out = load_file(str(dst))
    assert torch.allclose(_delta(out, "lycoris_blocks_0_attn_q", "lora_down", "lora_up"), expected, atol=1e-3, rtol=1e-3)


def test_loha_delta():
    g = torch.Generator().manual_seed(4)
    s = "x"
    sd = {f"{s}.hada_w1_a": torch.randn(5, 2, generator=g), f"{s}.hada_w1_b": torch.randn(2, 7, generator=g),
          f"{s}.hada_w2_a": torch.randn(5, 2, generator=g), f"{s}.hada_w2_b": torch.randn(2, 7, generator=g),
          f"{s}.alpha": torch.tensor(4.0)}
    (mod,) = find_modules(sd.keys())
    expected = (sd[f"{s}.hada_w1_a"] @ sd[f"{s}.hada_w1_b"]) * (sd[f"{s}.hada_w2_a"] @ sd[f"{s}.hada_w2_b"]) * 2.0
    assert torch.allclose(dense_delta(sd.get, mod), expected, atol=1e-5)


def test_module_key_grouping_does_not_leak_between_nested_stems():
    keys = ["a.attn.lora_A.weight", "a.attn.lora_B.weight",
            "a.attn.q.lora_A.weight", "a.attn.q.lora_B.weight", "a.attn.q.alpha"]
    mods = {m.stem: m for m in find_modules(keys)}
    assert sorted(mods["a.attn"].keys) == ["a.attn.lora_A.weight", "a.attn.lora_B.weight"]
    assert "a.attn.q.alpha" in mods["a.attn.q"].keys


def test_block_helpers():
    assert block_id("diffusion_model.blocks.12.attn.q") == "blocks.12"
    assert block_id("lora_unet_single_transformer_blocks_3_proj") == "single_transformer_blocks.3"
    assert block_id("diffusion_model.final_layer.linear") == "other"
    assert module_leaf("diffusion_model.blocks.12.attn.q") == "attn.q"
    e = energy_at(torch.tensor([3.0, 4.0]), [1, 2, 8])
    assert e[1] == pytest.approx(9 / 25) and e[2] == pytest.approx(1.0) and e[8] == pytest.approx(1.0)


def test_unsupported_module_is_copied_unchanged(tmp_path):
    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    g = torch.Generator().manual_seed(9)
    sd = {
        "m.a.lora_A.weight": torch.randn(4, 8, generator=g),
        "m.a.lora_B.weight": torch.randn(8, 4, generator=g),
        "m.t.lokr_w1": torch.randn(2, 2, generator=g),
        "m.t.lokr_w2_a": torch.randn(4, 2, generator=g),
        "m.t.lokr_w2_b": torch.randn(2, 4, generator=g),
        "m.t.lokr_t2": torch.randn(2, 2, 3, 3, generator=g),
    }
    save_file(sd, str(src))
    summary = resize(str(src), str(dst), rank=2, log=lambda *_: None)
    out = load_file(str(dst))
    assert summary["skipped"] and summary["skipped"][0][0] == "m.t"
    for k in ("m.t.lokr_w1", "m.t.lokr_w2_a", "m.t.lokr_w2_b", "m.t.lokr_t2"):
        assert torch.equal(out[k], sd[k])


def test_loha_with_tucker_core_is_flagged_and_copied(tmp_path):
    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    g = torch.Generator().manual_seed(11)
    s = "m.h"
    sd = {
        "m.a.lora_A.weight": torch.randn(4, 8, generator=g),
        "m.a.lora_B.weight": torch.randn(8, 4, generator=g),
        f"{s}.hada_w1_a": torch.randn(2, 5, generator=g), f"{s}.hada_w1_b": torch.randn(2, 7, generator=g),
        f"{s}.hada_w2_a": torch.randn(2, 5, generator=g), f"{s}.hada_w2_b": torch.randn(2, 7, generator=g),
        f"{s}.hada_t1": torch.randn(2, 2, 3, 3, generator=g), f"{s}.hada_t2": torch.randn(2, 2, 3, 3, generator=g),
    }
    mods = {m.stem: m for m in find_modules(sd)}
    assert mods[s].note and "LoHa" in mods[s].note
    save_file(sd, str(src))
    summary = resize(str(src), str(dst), rank=2, log=lambda *_: None)
    out = load_file(str(dst))
    assert [stem for stem, _ in summary["skipped"]] == [s]
    for k in sd:
        if k.startswith(s):
            assert torch.equal(out[k], sd[k])


def _lokr_file(path, meta):
    g = torch.Generator().manual_seed(12)
    sd = {
        "m.k.lokr_w1": torch.randn(2, 2, generator=g),
        "m.k.lokr_w2": torch.randn(4, 3, generator=g),
        "m.k.alpha": torch.tensor(4.0),
    }
    save_file(sd, str(path), metadata=meta)


def test_converted_output_metadata_says_lora(tmp_path):
    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    _lokr_file(src, {
        "ss_network_module": "lycoris.kohya",
        "ss_network_args": '{"algo": "lokr", "factor": 4, "dropout": 0.1}',
        "modelspec.architecture": "flux-1-dev/lycoris",
    })
    resize(str(src), str(dst), rank=2, log=lambda *_: None)
    with safe_open(str(dst), "pt") as f:
        meta = f.metadata()
    assert meta["ss_network_module"] == "networks.lora"
    assert meta["ss_network_args"] == '{"dropout": 0.1}'
    assert meta["modelspec.architecture"] == "flux-1-dev/lora"
    assert meta["ss_network_dim"] == "2"


def test_converted_output_drops_args_that_were_only_lycoris(tmp_path):
    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    _lokr_file(src, {"ss_network_module": "lycoris.kohya", "ss_network_args": '{"algo": "lokr"}'})
    resize(str(src), str(dst), rank=2, log=lambda *_: None)
    with safe_open(str(dst), "pt") as f:
        meta = f.metadata()
    assert "ss_network_args" not in meta
    assert meta["ss_network_module"] == "networks.lora"


def test_plain_lora_metadata_left_alone(tmp_path):
    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    g = torch.Generator().manual_seed(13)
    save_file({"m.a.lora_down.weight": torch.randn(4, 8, generator=g),
               "m.a.lora_up.weight": torch.randn(8, 4, generator=g)}, str(src),
              metadata={"ss_network_module": "networks.lora", "ss_network_args": '{"conv_dim": 4}'})
    resize(str(src), str(dst), rank=2, log=lambda *_: None)
    with safe_open(str(dst), "pt") as f:
        meta = f.metadata()
    assert meta["ss_network_args"] == '{"conv_dim": 4}'


def test_cli_refuses_to_overwrite_without_force(tmp_path):
    from lora_resize import main

    src, dst = tmp_path / "in.safetensors", tmp_path / "out.safetensors"
    g = torch.Generator().manual_seed(14)
    save_file({"m.a.lora_A.weight": torch.randn(4, 8, generator=g),
               "m.a.lora_B.weight": torch.randn(8, 4, generator=g)}, str(src))
    dst.write_bytes(b"keep me")
    with pytest.raises(SystemExit):
        main([str(src), str(dst), "--rank", "2"])
    assert dst.read_bytes() == b"keep me"
    main([str(src), str(dst), "--rank", "2", "--force"])
    assert set(load_file(str(dst))) == {"m.a.lora_A.weight", "m.a.lora_B.weight"}
