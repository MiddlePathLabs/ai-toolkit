"""Partial gradient checkpointing (``train.gradient_checkpointing_skip_blocks``).

The krea2 and H3 trunk forwards checkpoint block ``i`` of ``total`` only while
``block_is_checkpointed(i, total, skip)`` (kohya-ss sd-scripts #2485 /
musubi-tuner port; see toolkit/util/partial_checkpointing.py). Covers: the
TrainConfig validation matrix, the validate_configs guards, the gating truth
table, gradient parity between checkpointed and direct (skipped) execution, and
the setter contract on the real transformer classes.
"""

import copy
import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from toolkit.config_modules import (
    ModelConfig,
    SaveConfig,
    TrainConfig,
    validate_configs,
)
from toolkit.util.partial_checkpointing import block_is_checkpointed, validate_skip

REPO = Path(__file__).resolve().parents[1]


def _load_module(name: str, relpath: str):
    # the vendored model sources are loaded by file path (they sit under
    # extension dirs whose package __init__ chains pull in model holders)
    spec = importlib.util.spec_from_file_location(name, REPO / relpath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- config knob


def test_train_config_validation_matrix():
    assert TrainConfig().gradient_checkpointing_skip_blocks == 0
    assert (
        TrainConfig(gradient_checkpointing_skip_blocks=8).gradient_checkpointing_skip_blocks
        == 8
    )
    # UI-saved configs can carry an explicit null; treat it as the default
    assert (
        TrainConfig(gradient_checkpointing_skip_blocks=None).gradient_checkpointing_skip_blocks
        == 0
    )
    for bad in (True, -1, 1.5, "abc", [8]):
        with pytest.raises(ValueError):
            TrainConfig(gradient_checkpointing_skip_blocks=bad)


def _configs(skip, gradient_checkpointing=True, layer_offloading=False, offload_percent=1.0):
    train = TrainConfig(
        gradient_checkpointing=gradient_checkpointing,
        gradient_checkpointing_skip_blocks=skip,
    )
    model = ModelConfig(
        name_or_path="test",
        layer_offloading=layer_offloading,
        layer_offloading_transformer_percent=offload_percent,
    )
    return train, model


def test_validate_configs_allows_supported_combinations():
    validate_configs(*_configs(8), SaveConfig(), [])
    # layer_offloading with 0% transformer offload bounces nothing
    validate_configs(*_configs(8, layer_offloading=True, offload_percent=0.0), SaveConfig(), [])
    # skip 0 is a no-op even in nonsensical configs
    validate_configs(*_configs(0, gradient_checkpointing=False, layer_offloading=True), SaveConfig(), [])


def test_validate_configs_requires_checkpointing():
    train, model = _configs(8, gradient_checkpointing=False)
    with pytest.raises(ValueError, match="gradient_checkpointing_skip_blocks needs"):
        validate_configs(train, model, SaveConfig(), [])


def test_validate_configs_refuses_layer_offloading():
    train, model = _configs(8, layer_offloading=True)
    with pytest.raises(ValueError, match="layer_offloading"):
        validate_configs(train, model, SaveConfig(), [])


# ------------------------------------------------------------------- helpers


def test_block_is_checkpointed_truth_table():
    total = 10
    # skip=0: every block recomputes (unchanged default behavior)
    assert all(block_is_checkpointed(i, total, 0) for i in range(total))
    # skip=3: the LAST 3 blocks (forward order) keep their activations
    assert [block_is_checkpointed(i, total, 3) for i in range(total)] == [True] * 7 + [False] * 3
    # boundary lands exactly at total - skip
    assert block_is_checkpointed(total - 4, total, 3)
    assert not block_is_checkpointed(total - 3, total, 3)
    # skip=total: checkpointing fully off
    assert not any(block_is_checkpointed(i, total, total) for i in range(total))


def test_validate_skip_bounds():
    assert validate_skip(0, 50, "Model") == 0
    assert validate_skip(49, 50, "Model") == 49  # all-but-one is the ceiling
    assert validate_skip(None, 50, "Model") == 0
    # skip == total would silently disable trunk checkpointing while the
    # compile path still sees "checkpointing on" -- rejected, use
    # gradient_checkpointing: false for that
    with pytest.raises(ValueError, match="0 to 49"):
        validate_skip(50, 50, "Model")
    with pytest.raises(ValueError, match="0 to 49"):
        validate_skip(51, 50, "Model")
    with pytest.raises(ValueError):
        validate_skip(-1, 50, "Model")


# --------------------------------------------------- gradient parity (toy trunk)


class _ToyTrunk(nn.Module):
    """Replicates the krea2/H3 trunk loop shape: enumerate + gated checkpoint,
    direct call as the skipped-block branch."""

    def __init__(self, n=6, d=16):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Linear(d, d) for _ in range(n))
        self.gradient_checkpointing = False
        self.gradient_checkpointing_skip_blocks = 0
        self.checkpointed_calls = 0

    def set_gradient_checkpointing_skip_blocks(self, n):
        self.gradient_checkpointing_skip_blocks = validate_skip(
            n, len(self.blocks), type(self).__name__
        )

    def forward(self, x):
        for i, block in enumerate(self.blocks):
            if (
                torch.is_grad_enabled()
                and self.gradient_checkpointing
                and block_is_checkpointed(
                    i, len(self.blocks), self.gradient_checkpointing_skip_blocks
                )
            ):
                self.checkpointed_calls += 1
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return x


def test_skip_blocks_gradient_parity_and_gating():
    torch.manual_seed(0)
    base = _ToyTrunk()
    full = copy.deepcopy(base)
    partial = copy.deepcopy(base)
    for model in (full, partial):
        model.gradient_checkpointing = True
    partial.set_gradient_checkpointing_skip_blocks(3)

    torch.manual_seed(123)
    x = torch.randn(2, 8, 16)
    loss_full = full(x).square().mean()
    loss_full.backward()
    loss_partial = partial(x).square().mean()
    loss_partial.backward()

    # musubi's contract: gradients are the same as with full checkpointing;
    # only memory and time change
    assert torch.allclose(loss_full, loss_partial)
    for (name, p_full), (_, p_partial) in zip(
        full.named_parameters(), partial.named_parameters()
    ):
        assert torch.allclose(p_full.grad, p_partial.grad), name

    # 6 blocks, 3 skipped -> exactly 3 checkpointed calls
    assert full.checkpointed_calls == 6
    assert partial.checkpointed_calls == 3

    # eval / no-grad never checkpoints regardless of skip (sampling path)
    with torch.no_grad():
        full(x)
    assert full.checkpointed_calls == 6


# --------------------------------------------- setter contract on the real archs


def test_h3_transformer_skip_blocks_contract():
    transformer_mod = _load_module(
        "aitk_test_h3_transformer",
        "extensions_built_in/diffusion_models/minimax_h3/src/transformer.py",
    )
    p = transformer_mod.MiniMaxH3TransformerParams(
        hidden_size=64,
        num_layers=4,
        token_refiner_num_layers=2,
        num_attention_heads=4,
        attention_head_dim=16,
        ffn_hidden_size=128,
        latents_dim=8,
        audio_latents_dim=8,
        text_dim=32,
        timestep_input_dim=16,
        time_embed_hidden_size=64,
        time_embed_dim=32,
        rope_inv_freq_len=8,
    )
    t = transformer_mod.MiniMaxH3Transformer(p)
    assert t.gradient_checkpointing_skip_blocks == 0
    t.set_gradient_checkpointing_skip_blocks(3)
    assert t.gradient_checkpointing_skip_blocks == 3
    with pytest.raises(ValueError, match="0 to 3"):
        t.set_gradient_checkpointing_skip_blocks(4)
    # the token refiner is not part of the count (always checkpointed)
    assert len(t.token_refiner.blocks) == 2
    # NOTE: no real-forward parity test here on purpose -- MiniMaxH3Transformer
    # .forward needs a fully fabricated packed video/audio/adaln/rope input
    # set; the gate line is the shared block_is_checkpointed helper already
    # exercised end-to-end on the real krea2 arch below.


def _tiny_krea2(mmdit_mod):
    config = mmdit_mod.SingleMMDiTConfig(
        features=32,
        tdim=8,
        txtdim=24,
        heads=2,
        multiplier=2,
        layers=4,
        patch=2,
        channels=8,
        txtlayers=1,
        txtheads=4,
        txtkvheads=4,
    )
    return mmdit_mod.SingleStreamDiT(config)


def test_krea2_dit_skip_blocks_contract():
    mmdit_mod = _load_module(
        "aitk_test_krea2_mmdit",
        "extensions_built_in/diffusion_models/krea2/src/mmdit.py",
    )
    dit = _tiny_krea2(mmdit_mod)
    assert dit.gradient_checkpointing_skip_blocks == 0
    dit.set_gradient_checkpointing_skip_blocks(3)
    assert dit.gradient_checkpointing_skip_blocks == 3
    with pytest.raises(ValueError, match="0 to 3"):
        dit.set_gradient_checkpointing_skip_blocks(4)
    # text fusion blocks are never checkpointed and not part of the count
    # (TextFusionTransformer keeps a minimum of 2 layerwise blocks)
    assert len(dit.txtfusion.layerwise_blocks) >= 1


def test_krea2_dit_forward_backward_parity_and_checkpoint_count(monkeypatch):
    """The real gated loop, not a replica: forward+backward on the tiny real
    SingleStreamDiT with the module-level checkpoint monkeypatched to count,
    asserting gradient parity skip=0 vs skip=2 and that exactly
    len(blocks) - skip blocks go through torch.utils.checkpoint."""
    mmdit_mod = _load_module(
        "aitk_test_krea2_mmdit",
        "extensions_built_in/diffusion_models/krea2/src/mmdit.py",
    )
    torch.manual_seed(0)
    base = _tiny_krea2(mmdit_mod)
    full = copy.deepcopy(base)
    partial = copy.deepcopy(base)
    for model in (full, partial):
        model.gradient_checkpointing = True
    partial.set_gradient_checkpointing_skip_blocks(2)

    real_checkpoint = mmdit_mod.checkpoint
    counted = {"calls": 0}

    def counting_checkpoint(fn, *args, **kwargs):
        counted["calls"] += 1
        return real_checkpoint(fn, *args, **kwargs)

    monkeypatch.setattr(mmdit_mod, "checkpoint", counting_checkpoint)

    torch.manual_seed(123)
    batch, txt_tokens, img_tokens = 2, 6, 8
    img = torch.randn(batch, img_tokens, 8 * 2 * 2)  # channels * patch**2
    context = torch.randn(batch, txt_tokens, 1, 24)  # (tokens, encoder layers, txtdim)
    t = torch.rand(batch) * 1000.0  # per-sample timesteps
    pos = torch.rand(batch, txt_tokens + img_tokens, 3)  # joint-sequence rope axes
    mask = torch.ones(batch, txt_tokens + img_tokens, dtype=torch.bool)

    def run(model):
        counted["calls"] = 0
        out = model(img, context, t, pos, mask)
        loss = out.square().mean()
        loss.backward()
        return loss, counted["calls"]

    loss_full, calls_full = run(full)
    loss_partial, calls_partial = run(partial)

    # gradients are the same as with full checkpointing; only memory/time change
    assert torch.allclose(loss_full, loss_partial)
    for (name, p_full), (_, p_partial) in zip(
        full.named_parameters(), partial.named_parameters()
    ):
        assert torch.allclose(p_full.grad, p_partial.grad), name

    assert len(full.blocks) == 4
    assert calls_full == 4
    assert calls_partial == 2  # last 2 of 4 blocks keep their activations


# ------------------------------------------------- trainer fail-fast contract


def test_apply_skip_blocks_helper_contract():
    # imported here: jobs.process.BaseSDTrainProcess is a heavy module and the
    # rest of this file must not pay its import cost
    from jobs.process.BaseSDTrainProcess import (
        _apply_gradient_checkpointing_skip_blocks,
    )

    class _WithSetter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.recorded = None

        def set_gradient_checkpointing_skip_blocks(self, n):
            self.recorded = n

    with_setter = _WithSetter()
    _apply_gradient_checkpointing_skip_blocks(
        with_setter, TrainConfig(gradient_checkpointing_skip_blocks=8)
    )
    assert with_setter.recorded == 8

    # skip=0 is a no-op and must not require the contract
    _apply_gradient_checkpointing_skip_blocks(torch.nn.Linear(4, 4), TrainConfig())

    # skip>0 on an arch without the contract fails fast
    with pytest.raises(ValueError, match="does not implement partial checkpointing"):
        _apply_gradient_checkpointing_skip_blocks(
            torch.nn.Linear(4, 4), TrainConfig(gradient_checkpointing_skip_blocks=8)
        )
