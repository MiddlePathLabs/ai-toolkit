"""Compile hints for per-block torch.compile.

``compile_dynamic: "seq"`` compiles each transformer block with Dynamo's
automatic dynamic shapes (``dynamic=None``) and marks only the sequence axis
as dynamic up front, from a forward pre-hook that runs eagerly before the
compiled graph. Every other size (batch, hidden width, heads) stays static, so
kernels keep their static-shape tuning, while a new bucket size or caption
length no longer triggers a recompile.

Without the hint, automatic dynamic shapes only learn that the sequence length
varies after a recompile, and a run that alternates passes (DOP with and
without the LoRA, trigger-free captions of another length) can keep it from
settling. Fizgig measured this on MOSS-Image with 25 picture sizes: 81
recompiles in the first 26 steps fell to 4 for a whole 2-epoch test (Fizgig
v9.3.0 release notes; idea ported from fizgig/families/compile.py, Apache-2.0,
Copyright 2026 Peter Neill; see docs/licenses/Fizgig-NOTICE.txt).

``compile_dynamic: true`` (our default) already treats every size as dynamic
and does not need this hint: a toy-block GPU check over 10 sequence lengths
with grad and no-grad passes compiled 2 graphs with or without it, against
4 -> 2 for dynamic=None and 8 -> 2 for dynamic=False.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple, Union

import torch

SEQ_MODE = "seq"


def normalize_compile_dynamic(value: Any) -> Union[bool, str]:
    """Config value -> True, False or "seq". Raises ValueError for anything else."""
    if isinstance(value, bool):
        return value
    if value is None:
        return True
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "yes", "1"):
            return True
        if v in ("false", "no", "0"):
            return False
        if v in (SEQ_MODE, "sequence", "seq_len"):
            return SEQ_MODE
    raise ValueError(
        f"Invalid compile_dynamic {value!r}: expected true, false or \"seq\"."
    )


def torch_compile_dynamic_arg(mode: Union[bool, str]) -> Optional[bool]:
    """The ``dynamic=`` argument for torch.compile for a normalized mode."""
    if mode == SEQ_MODE:
        return None  # automatic dynamic shapes; the pre-hook marks the sequence axis
    return bool(mode)


def _sequence_reference(args: Tuple[Any, ...], kwargs: dict) -> Optional[torch.Tensor]:
    """The block's main [B, L, D] input: the first 3-D tensor positional arg,
    else the first 3-D tensor keyword arg."""
    for a in args:
        if torch.is_tensor(a) and a.dim() == 3:
            return a
    for v in kwargs.values():
        if torch.is_tensor(v) and v.dim() == 3:
            return v
    return None


def _mark(t: Any, n: int) -> None:
    if not torch.is_tensor(t):
        return
    for d in range(1, t.dim()):
        if t.shape[d] == n and n > 1:
            torch._dynamo.maybe_mark_dynamic(t, d)


def seq_dynamic_pre_hook(_module, args, kwargs):
    """Forward pre-hook (with_kwargs=True): mark every axis (beyond batch) of
    every tensor input that carries the main input's sequence length as
    dynamic. One input left static (a RoPE table, an attention mask) would pin
    the main input's length too, so all of them are marked."""
    x = _sequence_reference(args, kwargs)
    if x is None:
        return None
    n = int(x.shape[1])
    for t in args:
        _mark(t, n)
    for t in kwargs.values():
        _mark(t, n)
    return None


def attach_seq_dynamic_hook(module: torch.nn.Module):
    """Register the hook on a (compiled) block; returns the hook handle."""
    dynamo = getattr(torch, "_dynamo", None)
    if not callable(getattr(dynamo, "maybe_mark_dynamic", None)):
        # fail at setup, not as an AttributeError on the first training forward
        raise RuntimeError(
            f"compile_dynamic: \"seq\" needs torch._dynamo.maybe_mark_dynamic, which torch {torch.__version__} "
            f"does not provide; use compile_dynamic true or false."
        )
    return module.register_forward_pre_hook(seq_dynamic_pre_hook, with_kwargs=True)
