"""Partial gradient checkpointing: keep activations for the last N trunk blocks.

With gradient checkpointing every transformer block recomputes its forward in
the backward pass. ``train.gradient_checkpointing_skip_blocks: N`` leaves the
last N trunk blocks (in forward order) out of that recomputation, so spare VRAM
buys step speed; gradients are unchanged, only memory and time differ (kohya-ss
sd-scripts #2485, musubi-tuner training/partial_checkpointing.py).

Per-arch contract: the model exposes ``set_gradient_checkpointing_skip_blocks(n)``
(validating ``0..len(trunk blocks) - 1``) and its trunk forward checkpoints block
``i`` of ``total`` only while ``block_is_checkpointed(i, total, n)``. Blocks this
fork never checkpoints (H3 token refiner, krea2 text fusion) are excluded from
the count. The trainer fails fast on archs without the contract rather than
silently ignoring the setting.

Refused with ``model.layer_offloading``: a skipped block keeps its saved tensors
(inputs and weights) for the backward pass, which a block whose weights bounce
CPU<->GPU must not.

NOT ported from musubi: ``separate_shared_parameters``. The krea2 and H3 loaders
assign whole tensors, so no trainable parameter shares storage with another;
that fix would only matter for architectures whose loaders split fused weights
into views (``toolkit/util/comfy_quant_import.py: split_fused_quantized_keys``:
flux3, z_image, moss_image) if this knob is ever extended to them.
"""


def block_is_checkpointed(index: int, total: int, skip: int) -> bool:
    """Whether block ``index`` (0-based, forward order) of ``total`` checkpointed
    trunk blocks recomputes its forward in the backward pass."""
    return index < total - skip


def validate_skip(skip: int, total: int, model_name: str) -> int:
    """Validate a ``gradient_checkpointing_skip_blocks`` value for a model that
    checkpoints ``total`` trunk blocks. ``total - 1`` (all but one block direct)
    is the ceiling: with every trunk block skipped the compile path still sees
    "checkpointing on" and picks its guarded configuration, so disabling trunk
    checkpointing entirely should go through ``gradient_checkpointing: false``."""
    skip = int(skip or 0)
    if skip < 0 or skip >= total:
        raise ValueError(
            f"{model_name}: gradient_checkpointing_skip_blocks must be 0 to {total - 1} "
            f"(of {total} trunk blocks; to disable trunk checkpointing entirely set "
            f"gradient_checkpointing: false), got {skip}"
        )
    return skip
