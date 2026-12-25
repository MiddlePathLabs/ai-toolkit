"""CUDA kernels for the input gradient of a frozen convrot8 linear
(``model.convrot8_backward: w8a8_cuda``).

The gradient is quantized to int8 per row, multiplied by the int8 weight as it
is stored, rescaled, and rotated by ConvRot's 256-wide Hadamard, in two kernels
(convrot_w8a8_cuda.cu). The ``w8a8`` backward does the same maths in separate
passes with a transposed copy of the weight.

Real gradients have a few output channels far larger than the rest (row max up
to 80-100x the row RMS on Krea 2, against ~4x for Gaussian data). One int8 scale
per row then leaves little precision for everything else, and the error grows
through the blocks: measured on real latents, the LoRA gradient was 14-58% off
the bf16 one. So the ``EXACT_COLS`` strongest channels skip the quantizer and go
through a small bf16 matmul that the kernel adds to its output, and short
sequences (caption-only layers, where int8 saves nothing) keep the bf16 path.
That brings the LoRA gradient to 2-6%.

Compiled at first use with the NVRTC that ships with PyTorch. Everything runs
inside opaque custom ops, so torch.compile never traces a kernel launch.

Adapted from ZenTrainer (engine/zentrainer/harness/kernels/w8a8_cuda.py),
Copyright (c) 2026 Nynxz, MIT: docs/licenses/ZenTrainer-MIT.txt.
"""

import contextlib
import threading
from pathlib import Path

import torch

from toolkit.print import print_acc

ROT = 256
EXACT_COLS = 512  # output channels kept in bf16; 256 left some layers 30% off
MIN_ROWS = 1024  # shorter sequences use the dequant backward

# dynamic shared memory of each GEMM variant, in bytes
_SMEM_3_STAGE = 3 * (128 * 64 + 64 * 256)
_SMEM_4_STAGE = 4 * (128 * 64 + 64 * 256)
_SMEM_BM64 = 2 * (64 * 64 + 64 * 256)

_NAMES = (
    "zt_quantize_rows", "zt_quantize_rows_2k", "zt_quantize_rows_4k",
    "zt_quantize_rows_8k", "zt_quantize_rows_16k",
    "zt_w8a8_gemm_rot", "zt_w8a8_gemm_sk_rot", "zt_w8a8_gemm64_rot",
)

_lock = threading.Lock()
_loaded: dict = {}  # device index -> _Kernels, or None when they cannot load
_arrivals: dict = {}  # (device index, stream) -> zeroed Stream-K counters
_nonfinite = None
_warned = False


class _Kernels:
    def __init__(self, module, sms: int, smem: int):
        self.module, self.sms, self.smem = module, sms, smem


@contextlib.contextmanager
def _without_cuda_home():
    """PyTorch's NVRTC helper asks for the CUDA toolkit's include folder and
    raises when CUDA_HOME is unset. The source includes nothing, so an empty
    list does when there is no toolkit."""
    import torch.utils.cpp_extension as ext

    original = ext.include_paths

    def include_paths(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except OSError:
            return []

    ext.include_paths = include_paths
    try:
        yield
    finally:
        ext.include_paths = original


def _index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def load(device) -> bool:
    """Compile the kernels for ``device`` once; whether they are available."""
    device = torch.device(device)
    if device.type != "cuda" or torch.version.hip:
        return False
    idx = _index(device)
    with _lock:
        if idx in _loaded:
            return _loaded[idx] is not None
        _loaded[idx] = None
        try:
            major, minor = torch.cuda.get_device_capability(idx)
            if (major, minor) < (8, 0):
                return False
            from torch.cuda._utils import _cuda_load_module, _nvrtc_compile

            props = torch.cuda.get_device_properties(idx)
            optin = getattr(
                props, "shared_memory_per_block_optin", props.shared_memory_per_block
            )
            # 256 bytes of headroom for the Stream-K kernels' static shared memory
            four = optin >= _SMEM_4_STAGE + 256
            smem = _SMEM_4_STAGE if four else _SMEM_3_STAGE
            source = Path(__file__).with_suffix(".cu").read_text(encoding="utf-8")
            with torch.cuda.device(idx), _without_cuda_home():
                binary, _ = _nvrtc_compile(
                    source, _NAMES[0], f"{major}{minor}", None,
                    ["-std=c++17", f"-DZT_STAGES={4 if four else 3}"],
                )
                module = _cuda_load_module(binary, list(_NAMES))
                module["zt_w8a8_gemm_rot"].set_shared_memory_config(smem)
                module["zt_w8a8_gemm_sk_rot"].set_shared_memory_config(smem)
                module["zt_w8a8_gemm64_rot"].set_shared_memory_config(_SMEM_BM64)
            _loaded[idx] = _Kernels(module, props.multi_processor_count, smem)
        except Exception as e:  # noqa: BLE001 - private PyTorch helpers, any driver
            print_acc(f"ConvRot: the w8a8_cuda kernels did not load ({e})")
        return _loaded[idx] is not None


def eligible(qdata: torch.Tensor, rot: int, dtype: torch.dtype) -> bool:
    """Whether a layer can use the kernels. Reads only static properties, so
    both checkpoint passes and a compiled trace decide alike."""
    out_f, in_f = qdata.shape
    return (
        rot == ROT
        and dtype == torch.bfloat16
        and qdata.dtype == torch.int8
        and in_f % ROT == 0
        and out_f % 64 == 0
    )


def _dequantized(grad, qdata, scales):
    from toolkit.util.convrot_quant import rotate

    w = qdata.to(grad.dtype) * scales.to(grad.dtype).unsqueeze(1)
    return rotate(grad @ w, ROT)


def _launch(k: _Kernels, idx: int, grad, qdata, scales) -> torch.Tensor:
    global _nonfinite
    from toolkit.util.convrot_quant import rotate

    m, n = grad.shape
    in_f = qdata.shape[1]
    dev = grad.device
    stream = torch.cuda.current_stream(dev)
    # the strongest channels, exactly; a zero scale drops them from the int8 part
    weighted = torch.linalg.vector_norm(grad, dim=0, dtype=torch.float32) * scales
    cols = weighted.topk(min(EXACT_COLS, n // 4)).indices
    exact_w = qdata[cols].to(grad.dtype) * scales[cols].to(grad.dtype).unsqueeze(1)
    exact = rotate(grad[:, cols] @ exact_w, ROT)
    scales = scales.index_fill(0, cols, 0.0)

    gq = torch.empty((m, n), device=dev, dtype=torch.int8)
    steps = torch.empty((m,), device=dev, dtype=torch.float32)
    out = torch.empty((m, in_f), device=dev, dtype=torch.bfloat16)

    if n <= 2048:
        name, threads = "zt_quantize_rows_2k", 128
    elif n <= 4096:
        name, threads = "zt_quantize_rows_4k", 256
    elif n <= 8192:
        name, threads = "zt_quantize_rows_8k", 256
    elif n <= 16384:
        name, threads = "zt_quantize_rows_16k", 512
    else:
        name, threads = "zt_quantize_rows", 256
    k.module[name](
        grid=(m, 1, 1), block=(threads, 1, 1),
        args=[grad, scales, gq, steps, n, grad.stride(0)], stream=stream,
    )
    # an inf in a row leaves its scale non-finite: counted on the device, read
    # by the trainer now and then (convrot_quant.drain_w8a8_nonfinite)
    bad = (~torch.isfinite(steps)).sum()
    if _nonfinite is not None and _nonfinite.device == bad.device:
        bad = bad + _nonfinite
    _nonfinite = bad

    col_tiles = in_f // ROT
    tiles = col_tiles * ((m + 127) // 128)
    waves = -(-tiles // k.sms)
    args = [gq, qdata, steps, out, exact, 1, m, n, in_f]
    whole = max(0, tiles // k.sms - 1) * k.sms
    split = tiles - whole
    if (
        tiles / (waves * k.sms) < 0.88
        and n // 64 >= 48
        and split * (n // 64) >= k.sms
        and m >= 512
    ):
        # Stream-K: share the tiles of a mostly empty last wave among all SMs
        key = (idx, stream.cuda_stream)
        done = _arrivals.get(key)
        if done is None or done.shape[0] < split:
            done = torch.zeros(max(split, 512), device=dev, dtype=torch.int32)
            _arrivals[key] = done
        partials = torch.empty((k.sms * 2 * 32768,), device=dev, dtype=torch.int32)
        k.module["zt_w8a8_gemm_sk_rot"](
            grid=(k.sms, 1, 1), block=(256, 1, 1),
            args=[*args, partials, done, whole], shared_mem=k.smem, stream=stream,
        )
    elif tiles < k.sms * 2 and m <= 2048:
        k.module["zt_w8a8_gemm64_rot"](
            grid=(col_tiles * ((m + 63) // 64), 1, 1), block=(128, 1, 1),
            args=args, shared_mem=_SMEM_BM64, stream=stream,
        )
    else:
        k.module["zt_w8a8_gemm_rot"](
            grid=(tiles, 1, 1), block=(256, 1, 1),
            args=args, shared_mem=k.smem, stream=stream,
        )
    return out


@torch.library.custom_op("ostris::convrot_w8a8_cuda_input_grad", mutates_args=())
def input_grad(
    grad: torch.Tensor, qdata: torch.Tensor, w_scales_u8: torch.Tensor
) -> torch.Tensor:
    """d loss / d x of a rotated int8 linear: rotate((grad * scale) @ qdata)."""
    global _warned
    scales = w_scales_u8.view(torch.float32)
    if (
        grad.shape[0] >= MIN_ROWS
        and qdata.shape[0] >= 1024
        and grad.is_cuda
        and grad.dtype == torch.bfloat16
        and load(grad.device)
    ):
        if grad.stride(1) != 1 or grad.stride(0) % 8 or grad.data_ptr() % 16:
            grad = grad.contiguous().clone()
        if not qdata.is_contiguous() or qdata.data_ptr() % 16:
            qdata = qdata.contiguous().clone()
        if not scales.is_contiguous() or scales.data_ptr() % 16:
            scales = scales.contiguous().clone()
        idx = _index(grad.device)
        try:
            return _launch(_loaded[idx], idx, grad, qdata, scales)
        except torch.OutOfMemoryError:
            raise
        except Exception as e:  # noqa: BLE001
            _loaded[idx] = None
            if not _warned:
                _warned = True
                print_acc(
                    f"ConvRot: the w8a8_cuda backward failed ({e}); "
                    "using the dequant backward for the rest of the run"
                )
    return _dequantized(grad, qdata, scales)


@input_grad.register_fake
def _input_grad_fake(grad, qdata, w_scales_u8):
    return grad.new_empty((grad.shape[0], qdata.shape[1]))


@torch.library.custom_op("ostris::convrot_int8_rot_linear_ste", mutates_args=())
def linear_ste(
    x2d: torch.Tensor,
    qdata: torch.Tensor,
    w_scales_u8: torch.Tensor,
    bias: torch.Tensor | None,
    act_qmax: int,
    out_dtype: str,
) -> torch.Tensor:
    """The native int8 training forward, with the rotation inside the op
    because the backward kernel applies its transpose."""
    from toolkit.util.convrot_quant import _int8_linear_ste_op, rotate

    return _int8_linear_ste_op(
        rotate(x2d, ROT), qdata, w_scales_u8, bias, act_qmax, out_dtype
    )


@linear_ste.register_fake
def _linear_ste_fake(x2d, qdata, w_scales_u8, bias, act_qmax, out_dtype):
    return torch.empty(
        x2d.shape[0], qdata.shape[0], device=x2d.device, dtype=getattr(torch, out_dtype)
    )


def _setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[1], inputs[2])


def _backward(ctx, grad):
    qdata, w_scales_u8 = ctx.saved_tensors
    return input_grad(grad, qdata, w_scales_u8), None, None, None, None, None


linear_ste.register_autograd(_backward, setup_context=_setup)


def drain_nonfinite() -> int:
    """Return and reset the count of rows with a non-finite scale (one sync)."""
    global _nonfinite
    if _nonfinite is None:
        return 0
    count = int(_nonfinite.item())
    _nonfinite = None
    return count
