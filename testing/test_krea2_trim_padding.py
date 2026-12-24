"""Krea 2 without its 256-token padding and attention mask when no token is padding."""
import pytest
import torch

from extensions_built_in.diffusion_models.krea2.src.mmdit import SingleMMDiTConfig, SingleStreamDiT
from extensions_built_in.diffusion_models.krea2.src.pipeline import predict_velocity
from toolkit.token_thinning import plan_background_keep, step_generator


@pytest.fixture
def dit():
    torch.manual_seed(0)
    model = SingleStreamDiT(SingleMMDiTConfig(
        features=64, tdim=16, txtdim=32, heads=2, kvheads=1, multiplier=2, layers=2, patch=2,
        channels=4, txtlayers=1, txtheads=2, txtkvheads=2,
    )).eval()
    for block in model.blocks:  # zero-initialised modulation would hide the blocks
        torch.nn.init.normal_(block.mod.lin, std=0.5)
    return model


def _run(dit, trim, *, lengths=(7,), refs=None, **kwargs):
    """(velocity, [(sequence length, attention mask given)] per block call)"""
    seen = []
    hooks = [
        block.register_forward_pre_hook(
            lambda _m, args, kw: seen.append((args[0].shape[1], args[3] is not None)), with_kwargs=True)
        for block in dit.blocks
    ]
    dit.trim_padding = trim
    torch.manual_seed(1)
    batch, longest = len(lengths), max(lengths)
    latents = torch.randn(batch, 4, 32, 32, requires_grad=True)
    context = torch.randn(batch, longest, 32)
    text_mask = torch.stack([(torch.arange(longest) < n).long() for n in lengths])
    if refs is not None:
        refs = [[torch.randn(4, size, size)] if size else [] for size in refs]
    try:
        out = predict_velocity(dit, latents, torch.full((batch,), 0.6), context, text_mask,
                               ref_latents=refs, **kwargs)
    finally:
        for hook in hooks:
            hook.remove()
    return out, latents, seen


@pytest.mark.parametrize("lengths,refs", [((7,), None), ((9, 9), None), ((7,), (16,)), ((5, 5), (16, 16))])
def test_trimmed_run_matches_the_padded_one(dit, lengths, refs):
    padded, x_padded, seen_padded = _run(dit, False, lengths=lengths, refs=refs)
    trimmed, x_trimmed, seen = _run(dit, True, lengths=lengths, refs=refs)
    total = max(lengths) + 256 + (64 if refs else 0)
    assert seen_padded == [(512, True)] * 2
    assert seen == [(total, False)] * 2
    torch.testing.assert_close(trimmed, padded, rtol=1e-4, atol=1e-5)
    padded.square().mean().backward()
    trimmed.square().mean().backward()
    torch.testing.assert_close(x_trimmed.grad, x_padded.grad, rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize("kwargs", [
    dict(lengths=(4, 9)),                                       # captions of different lengths
    dict(lengths=(7, 7), refs=(16, 8)),                         # references of different sizes
    dict(lengths=(7,), refs=(16,), isolate_refs=True),          # asymmetric reference attention
])
def test_padding_and_mask_stay_where_they_are_needed(dit, kwargs):
    out, _, seen = _run(dit, True, **kwargs)
    assert seen == [(512, True)] * 2
    torch.testing.assert_close(out, _run(dit, False, **kwargs)[0], rtol=0, atol=0)


def test_cached_references_keep_the_mask(dit):
    cache = {"kv": None, "mask": None}
    first, _, seen_capture = _run(dit, True, refs=(16,), isolate_refs=True, ref_kv_cache=cache)
    second, _, seen_reuse = _run(dit, True, refs=(16,), isolate_refs=True, ref_kv_cache=cache)
    assert all(masked for _, masked in seen_capture + seen_reuse)
    torch.testing.assert_close(first, second, rtol=1e-4, atol=1e-5)


def test_thinned_background_is_not_rounded_up_to_the_padding(dit):
    person = torch.zeros(32, 32)
    person[8:16, 8:16] = 1.0
    plan = plan_background_keep(person, (32, 32), 2, 0.25, step_generator(0, 1))
    _, _, seen = _run(dit, True, token_keep=plan)
    assert plan.keep is not None and seen == [(plan.keep.numel() + 7, False)] * 2
    assert seen[0][0] % 32 == 0 and seen[0][0] < 256


@pytest.mark.parametrize("compile_on,dynamic,trims", [
    (False, False, True), (True, True, True), (True, "seq", True), (True, False, False),
])
def test_fixed_shape_compile_keeps_the_padding(monkeypatch, compile_on, dynamic, trims):
    from types import SimpleNamespace
    from extensions_built_in.diffusion_models.krea2 import krea2

    loaded = SimpleNamespace()
    monkeypatch.setattr(krea2, "_load_mmdit_state_dict", lambda *_a: {})
    monkeypatch.setattr(krea2.SingleStreamDiT, "load_from_state_dict", lambda *_a, **_k: loaded)
    holder = SimpleNamespace(
        torch_dtype=torch.float32, print_and_status_update=lambda *_a: None,
        model_config=SimpleNamespace(model_kwargs={}, name_or_path="x", compile=compile_on, compile_dynamic=dynamic),
    )
    model_class = next(c for c in vars(krea2).values()
                       if isinstance(c, type) and "_load_transformer" in vars(c))
    assert model_class._load_transformer(holder).trim_padding is trims
