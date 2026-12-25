"""model.convrot8_backward: w8a8_cuda (toolkit/util/convrot_w8a8_cuda.py)."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from test_convrot_kitchen import _linear, _metrics

import toolkit.util.convrot_quant as cq
import toolkit.util.convrot_w8a8_cuda as wc
from toolkit.config_modules import ModelConfig, validate_block_compile_under_checkpointing

needs_kernels = pytest.mark.skipif(
    not (torch.cuda.is_available() and wc.load("cuda")), reason="requires the CUDA kernels"
)


@pytest.fixture(autouse=True)
def _restore():
    yield
    cq.set_w8a8_backward(False)
    wc._nonfinite = None


def _truth(dy, module):
    q = module.cr8_qdata.double()
    s = module.cr8_scales.view(torch.float32).double()
    g = (dy.double() @ (q * s[:, None])).view(dy.shape[0], -1, 256)
    return (g @ cq.regular_hadamard(256, dy.device, torch.float64)).flatten(1)


def _grad(m, n, outliers=0):
    torch.manual_seed(5)
    dy = torch.randn(m, n, device="cuda") * 0.05
    dy[:, torch.randperm(n)[:outliers]] *= 80.0
    return dy.to(torch.bfloat16)


@needs_kernels
@pytest.mark.parametrize("outliers", [0, 64])
@pytest.mark.parametrize("in_f,out_f", [(6144, 6144), (6144, 1536), (6144, 16384), (16384, 6144)])
@pytest.mark.parametrize("rows", [1024, 1301, 4352])
def test_matches_the_exact_gradient(in_f, out_f, rows, outliers):
    module = _linear(in_f, out_f, device="cuda", dtype=torch.bfloat16, seed=17)
    dy = _grad(rows, out_f, outliers)
    got = _metrics(wc.input_grad(dy, module.cr8_qdata, module.cr8_scales), _truth(dy, module))
    assert got["nrms"] <= 0.02 and got["cosine"] >= 0.9995, got


@needs_kernels
def test_outlier_channels_do_not_cost_the_others_their_precision():
    module = _linear(6144, 6144, device="cuda", dtype=torch.bfloat16, seed=3)
    dy = _grad(2048, 6144, outliers=64)
    small = dy.float().abs().amax(0) < 1.0  # every other channel's contribution alone
    big = torch.where(small, 0.0, dy.float()).to(dy.dtype)
    rest = torch.where(small, dy.float(), 0.0).to(dy.dtype)
    got = wc.input_grad(dy, module.cr8_qdata, module.cr8_scales).double() - _truth(big, module)
    # one int8 scale per row would leave these about 30% off
    assert _metrics(got, _truth(rest, module))["nrms"] <= 0.2


@needs_kernels
def test_short_sequences_and_odd_layouts():
    module = _linear(6144, 6144, device="cuda", dtype=torch.bfloat16, seed=3)
    q, s = module.cr8_qdata, module.cr8_scales
    for dy in (_grad(77, 6144), _grad(0, 6144)):
        w = q.to(dy.dtype) * s.view(torch.float32).to(dy.dtype).unsqueeze(1)
        assert torch.equal(wc.input_grad(dy, q, s), cq.rotate(dy @ w, 256))
    dy = _grad(1100, 12288)
    assert torch.equal(wc.input_grad(dy[:, ::2], q, s), wc.input_grad(dy[:, ::2].contiguous(), q, s))


@needs_kernels
@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_nonfinite_gradients_stay_visible(bad):
    module = _linear(6144, 6144, device="cuda", dtype=torch.bfloat16, seed=3)
    dy = _grad(1024, 6144)
    dy[3, 5] = bad
    out = wc.input_grad(dy, module.cr8_qdata, module.cr8_scales)
    assert not torch.isfinite(out[3]).all()
    assert torch.isfinite(out[4]).all()


@needs_kernels
def test_layer_forward_is_unchanged_and_repeatable():
    module = _linear(6144, 1536, device="cuda", dtype=torch.bfloat16, seed=9)
    torch.manual_seed(1)
    x = torch.randn(1, 1200, 6144, device="cuda", dtype=torch.bfloat16)
    seen = []
    for mode in ("native", "w8a8_cuda", "w8a8_cuda"):
        cq.resolve_w8a8_backward(mode)
        leaf = x.clone().requires_grad_(True)
        out = module(leaf)
        out.float().square().mean().backward()
        seen.append((out.detach(), leaf.grad))
    assert torch.equal(seen[0][0], seen[1][0])
    assert torch.equal(seen[1][1], seen[2][1])
    assert _metrics(seen[1][1], seen[0][1])["nrms"] <= 0.03


@needs_kernels
def test_block_compile_under_checkpointing():
    class Block(torch.nn.Module):
        def __init__(self, seed):
            super().__init__()
            self.base = _linear(6144, 6144, device="cuda", dtype=torch.bfloat16, seed=seed)
            self.down = torch.nn.Linear(6144, 8, bias=False, device="cuda", dtype=torch.bfloat16)

        def forward(self, x):
            return x + torch.nn.functional.silu(self.base(x) + self.down(x).repeat(1, 1, 768))

    cq.resolve_w8a8_backward("w8a8_cuda")
    torch.manual_seed(0)
    blocks = [Block(i) for i in range(2)]
    grads = []
    for compiled in (False, True):
        run = [torch.compile(b, dynamic=True) if compiled else b for b in blocks]
        for rows in (1024, 1300):
            torch.manual_seed(rows)
            x = torch.randn(1, rows, 6144, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            for b in run:
                x = checkpoint(b, x, use_reentrant=False)
            x.float().square().mean().backward()
        grads.append(torch.cat([b.down.weight.grad.flatten() for b in blocks]))
        for b in blocks:
            b.down.weight.grad = None
    assert _metrics(grads[1], grads[0])["nrms"] <= 0.02


def test_config_and_mode_switching():
    def config(**kw):
        return ModelConfig(**{**dict(name_or_path="x", arch="krea2", quantize=True, qtype="convrot8",
                                     convrot8_backward="w8a8_cuda"), **kw})

    validate_block_compile_under_checkpointing(config(compile=True), True)
    for kw in (dict(arch="flux"), dict(qtype="qfloat8"), dict(convrot8_backend="comfy_kitchen")):
        with pytest.raises(ValueError, match="w8a8_cuda"):
            config(**kw)
    assert cq.resolve_w8a8_backward("w8a8_cuda") == (True, "config")
    assert cq._INT8_W8A8_CUDA_BACKWARD and not cq.w8a8_backward_enabled()
    cq.resolve_w8a8_backward("native")
    assert not cq._INT8_W8A8_CUDA_BACKWARD
