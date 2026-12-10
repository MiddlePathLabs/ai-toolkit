import pytest
import torch

from toolkit.util.compile_hints import (
    SEQ_MODE,
    attach_seq_dynamic_hook,
    normalize_compile_dynamic,
    seq_dynamic_pre_hook,
    torch_compile_dynamic_arg,
)


def _weak_dims(t):
    return set(getattr(t, "_dynamo_weak_dynamic_indices", set()))


@pytest.mark.parametrize(
    "value,expected",
    [(True, True), (False, False), (None, True), ("seq", SEQ_MODE),
     ("SEQ", SEQ_MODE), ("false", False), ("true", True)],
)
def test_normalize(value, expected):
    assert normalize_compile_dynamic(value) == expected


def test_normalize_rejects_unknown():
    with pytest.raises(ValueError):
        normalize_compile_dynamic("sometimes")


def test_torch_arg():
    assert torch_compile_dynamic_arg(SEQ_MODE) is None
    assert torch_compile_dynamic_arg(True) is True
    assert torch_compile_dynamic_arg(False) is False


def test_hook_marks_every_axis_carrying_sequence_length():
    x = torch.zeros(2, 77, 32)            # [B, L, D]
    rope = torch.zeros(1, 77, 16, 2)      # sequence on dim 1
    mask = torch.zeros(2, 1, 77, 77)      # sequence on dims 2 and 3
    temb = torch.zeros(2, 32)             # no sequence axis
    seq_dynamic_pre_hook(None, (x, rope), {"mask": mask, "temb": temb})
    assert _weak_dims(x) == {1}
    assert _weak_dims(rope) == {1}
    assert _weak_dims(mask) == {2, 3}
    assert _weak_dims(temb) == set()


def test_hook_uses_kwargs_when_no_positional_tensor():
    x = torch.zeros(1, 40, 8)
    seq_dynamic_pre_hook(None, (), {"hidden_states": x})
    assert _weak_dims(x) == {1}


def test_hook_ignores_non_sequence_first_input():
    img = torch.zeros(1, 4, 8, 8)
    seq_dynamic_pre_hook(None, (img,), {})
    assert _weak_dims(img) == set()


def test_hook_scans_past_leading_non_sequence_tensor():
    temb = torch.zeros(2, 32)             # conditioning embedding first
    x = torch.zeros(2, 77, 32)            # the [B, L, D] input comes second
    seq_dynamic_pre_hook(None, (temb, x), {})
    assert _weak_dims(x) == {1}
    assert _weak_dims(temb) == set()


def test_attached_hook_runs_and_preserves_output():
    class Block(torch.nn.Module):
        def forward(self, x, scale=1.0):
            return x * scale

    block = Block()
    attach_seq_dynamic_hook(block)
    x = torch.ones(1, 5, 3)
    out = block(x, scale=2.0)
    assert torch.equal(out, x * 2.0)
    assert _weak_dims(x) == {1}


def test_model_config_accepts_seq():
    from toolkit.config_modules import ModelConfig

    cfg = ModelConfig(name_or_path="x", compile_dynamic="seq")
    assert cfg.compile_dynamic == SEQ_MODE
    assert ModelConfig(name_or_path="x").compile_dynamic is True


@pytest.mark.parametrize("value", ["sequence", "seq_len", "Seq"])
def test_normalize_seq_aliases(value):
    assert normalize_compile_dynamic(value) == SEQ_MODE


@pytest.mark.parametrize("value,expected", [("yes", True), ("1", True), ("no", False), ("0", False)])
def test_normalize_bool_aliases(value, expected):
    assert normalize_compile_dynamic(value) is expected


def test_hook_never_marks_batch_axis():
    x = torch.zeros(7, 7, 16)             # batch size equals sequence length
    seq_dynamic_pre_hook(None, (x,), {})
    assert _weak_dims(x) == {1}


def test_hook_skips_length_one_sequences():
    x = torch.zeros(2, 1, 16)             # a length-1 axis must stay static (it would specialize anyway)
    pooled = torch.zeros(2, 1)
    seq_dynamic_pre_hook(None, (x, pooled), {})
    assert _weak_dims(x) == set()
    assert _weak_dims(pooled) == set()


def test_attach_fails_fast_without_maybe_mark_dynamic(monkeypatch):
    import torch._dynamo
    monkeypatch.delattr(torch._dynamo, "maybe_mark_dynamic")
    with pytest.raises(RuntimeError, match="maybe_mark_dynamic"):
        attach_seq_dynamic_hook(torch.nn.Identity())
