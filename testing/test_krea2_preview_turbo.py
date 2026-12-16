"""Krea 2 ``model.preview_lora_path``: a frozen sampling-only turbo LoRA in its
own slot, so it runs beside a merged training adapter (assistant_lora_path) —
on a toy transformer with Krea-style module names."""
import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from extensions_built_in.diffusion_models.krea2.krea2 import Krea2Model
from toolkit.admission import RULE_PREVIEW_LORA, collect_admission_diagnostics
from toolkit.config_modules import ModelConfig

W = 8


class _Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.wq = nn.Linear(W, W, bias=False)


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = _Attn()

    def forward(self, x):
        return x + self.attn.wq(x)


class ToyKreaTransformer(nn.Module):
    def __init__(self, n=2):
        super().__init__()
        self.first = nn.Linear(W, W)
        self.blocks = nn.ModuleList([_Block() for _ in range(n)])

    def forward(self, x):
        x = self.first(x)
        for block in self.blocks:
            x = block(x)
        return x


def _pair(sd, path, names, rank=2):
    sd[f"diffusion_model.{path}.{names[0]}.weight"] = torch.randn(rank, W) * 0.1
    sd[f"diffusion_model.{path}.{names[1]}.weight"] = torch.randn(W, rank) * 0.1


@pytest.fixture
def turbo_file(tmp_path):
    torch.manual_seed(0)
    sd = {}
    for path in ("first", "blocks.0.attn.wq", "blocks.1.attn.wq"):
        _pair(sd, path, ("lora_down", "lora_up"))
    sd["diffusion_model.first.diff_b"] = torch.full((W,), 0.25)
    path = tmp_path / "krea2_turbo.safetensors"
    save_file(sd, str(path))
    return str(path)


@pytest.fixture
def assistant_file(tmp_path):
    torch.manual_seed(1)
    sd = {}
    for path in ("blocks.0.attn.wq", "blocks.1.attn.wq"):
        _pair(sd, path, ("lora_A", "lora_B"))
    path = tmp_path / "training_adapter.safetensors"
    save_file(sd, str(path))
    return str(path)


def _transformer():
    torch.manual_seed(2)
    transformer = ToyKreaTransformer()
    transformer.requires_grad_(False)
    return transformer


def _bare_model(transformer, **model_config_kwargs):
    model = object.__new__(Krea2Model)
    model.model_config = ModelConfig(name_or_path="x", arch="krea2", **model_config_kwargs)
    model.device_torch = torch.device("cpu")
    model.torch_dtype = torch.float32
    model.target_lora_modules = ["ToyKreaTransformer"]
    model.model = transformer
    model.preview_turbo = None
    model._turbo_cfg_notice = False
    model._status_update_hooks = []
    model.assistant_lora = None
    model.invert_assistant_lora = False
    return model


# ---------------------------------------------------------------- config gates
def test_config_accepts_krea2_with_and_without_a_training_adapter():
    config = ModelConfig(
        name_or_path="x", arch="krea2",
        preview_lora_path="p.safetensors", assistant_lora_path="a.safetensors",
    )
    assert config.preview_lora_schedule == "auto"
    ModelConfig(
        name_or_path="x", arch="krea2:o_edit",
        preview_lora_path="p.safetensors", preview_lora_schedule="turbo",
    )


def test_config_rejects_other_archs_recipes_and_both_turbo_keys():
    with pytest.raises(ValueError, match="preview_lora_schedule must be one of"):
        ModelConfig(
            name_or_path="x", arch="krea2",
            preview_lora_path="p.safetensors", preview_lora_schedule="viggle",
        )
    with pytest.raises(ValueError, match="cannot both be set"):
        ModelConfig(
            name_or_path="x", arch="krea2",
            preview_lora_path="p.safetensors", inference_lora_path="i.safetensors",
        )


def test_admission_defers_the_file_check_and_raises_no_error():
    process = {
        "model": {
            "name_or_path": "x", "arch": "krea2",
            "preview_lora_path": "p.safetensors", "assistant_lora_path": "a.safetensors",
        },
        "train": {"optimizer": "adamw"},
        "datasets": [{"dataset_path": "not-present"}],
    }
    result = collect_admission_diagnostics({"process": [process]})
    found = [d for d in result["deferred"] if d["rule_id"] == RULE_PREVIEW_LORA]
    assert len(found) == 1
    assert not any(d["rule_id"] == RULE_PREVIEW_LORA for d in result["diagnostics"])


# ---------------------------------------------------------------- adapter slot
def test_preview_turbo_only_contributes_inside_a_sample_round(turbo_file):
    transformer = _transformer()
    x = torch.randn(2, W)
    base_out = transformer(x)
    base_bias = transformer.first.bias.detach().clone()

    model = _bare_model(transformer, preview_lora_path=turbo_file)
    model.load_preview_turbo(transformer)
    turbo = model.preview_turbo
    assert turbo.report.matched == 3 and turbo.report.weight_diffs == 1
    assert turbo.report.skipped == []
    assert all(not p.requires_grad for p in turbo.network.parameters())
    assert torch.equal(transformer(x), base_out)

    model._enter_generate_adapters()
    assert not torch.allclose(transformer(x), base_out)
    assert torch.allclose(transformer.first.bias, base_bias + 0.25)

    model._exit_generate_adapters()
    assert torch.equal(transformer.first.bias, base_bias)
    assert torch.equal(transformer(x), base_out)


def test_preview_turbo_runs_beside_the_merged_training_adapter(turbo_file, assistant_file):
    """Training sees base + adapter. A sample round sees base + turbo: the
    adapter is subtracted again while the turbo is on."""
    x = torch.randn(2, W)

    reference = _transformer()
    base_out = reference(x)
    turbo_only = _bare_model(reference, preview_lora_path=turbo_file)
    turbo_only.load_preview_turbo(reference)
    turbo_only._enter_generate_adapters()
    base_plus_turbo = reference(x)

    transformer = _transformer()
    model = _bare_model(
        transformer, preview_lora_path=turbo_file, assistant_lora_path=assistant_file
    )
    model.load_training_adapter(transformer)
    model.load_preview_turbo(transformer)
    train_out = transformer(x)
    assert not torch.allclose(train_out, base_out, atol=1e-4)

    model._enter_generate_adapters()
    assert model.assistant_lora.is_active and model.preview_turbo.network.is_active
    assert torch.allclose(transformer(x), base_plus_turbo, atol=1e-5)

    model._exit_generate_adapters()
    assert not model.assistant_lora.is_active
    assert not model.preview_turbo.network.is_active
    assert torch.equal(transformer(x), train_out)


def test_without_a_preview_lora_the_hooks_are_inert():
    transformer = _transformer()
    x = torch.randn(2, W)
    base_out = transformer(x)
    model = _bare_model(transformer)
    model._enter_generate_adapters()
    assert torch.equal(transformer(x), base_out)
    model._exit_generate_adapters()
    assert model._preview_guidance_scale(4.5) == 4.5


def test_turbo_previews_force_guidance_to_one_and_say_so_once():
    model = _bare_model(_transformer())
    model.preview_turbo = object()
    notices = []
    model._status_update_hooks = [notices.append]
    assert model._preview_guidance_scale(4.5) == 1.0
    assert model._preview_guidance_scale(4.5) == 1.0
    assert model._preview_guidance_scale(1.0) == 1.0
    assert model._turbo_cfg_notice and len(notices) == 1


@pytest.mark.parametrize("ranks", [(2, 2, 2), (4, 2, 1)])
def test_renders_like_inference_lora_path_without_bias_deltas(tmp_path, ranks):
    torch.manual_seed(3)
    sd = {}
    for path, rank in zip(("blocks.0.attn.wq", "blocks.1.attn.wq", "first"), ranks):
        _pair(sd, path, ("lora_A", "lora_B"), rank=rank)
    file = str(tmp_path / "turbo.safetensors")
    save_file(sd, file)
    x = torch.randn(2, W)

    old_transformer = _transformer()
    old = _bare_model(old_transformer, inference_lora_path=file)
    old.load_inference_adapter(old_transformer)
    old._enter_generate_adapters()

    new_transformer = _transformer()
    new = _bare_model(new_transformer, preview_lora_path=file)
    new.load_preview_turbo(new_transformer)
    new._enter_generate_adapters()

    assert not torch.allclose(new_transformer(x), _transformer()(x), atol=1e-4)
    assert torch.allclose(new_transformer(x), old_transformer(x), atol=1e-6)
