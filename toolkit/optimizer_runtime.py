"""Transient optimizer runtime windows for step-scale and active-param masks.

Owns no optimizer state. Window context is never written into ``state_dict``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Literal, Optional

import torch

from toolkit.accelerator import unwrap_model
from toolkit.h3_modality_routing import uses_modality_block_routing

UpdatePhase = Literal["step", "backward"]
StepScaleStrategy = Literal["group_lr", "native", "unsupported"]
MaskStrategy = Literal["grad_none", "native", "unsupported"]

_NATIVE_ATTR = "_runtime_step_scale"
_NATIVE_MASK_ATTR = "_runtime_active_params"

_AUTOMAGIC_GROUP_VOTE_REASON = (
    "pools one group-lr vote across every parameter; masking a subset either "
    "mutates inactive internal LR state or desynchronises the controller. "
    "Use rose, adamw, automagic, automagic2, or adamconvrot for modality routing."
)



def unwrap_optimizer(optimizer: Any) -> Any:
    """Reach the real torch optimizer through Accelerate / compiled wrappers."""
    inner = optimizer
    seen: set[int] = set()
    while inner is not None:
        ident = id(inner)
        if ident in seen:
            break
        seen.add(ident)
        nxt = getattr(inner, "optimizer", None)
        if nxt is None or nxt is inner:
            break
        inner = nxt
    try:
        inner = unwrap_model(inner)
    except Exception:
        pass
    return inner


def uses_adaptive_lr_step_scale(train_config: Any) -> bool:
    """True when watcher multipliers must be applied as an optimizer step scale."""
    if train_config is None:
        return False
    if getattr(train_config, "per_image_adaptive_lr_stats_only", False):
        return False
    if not getattr(train_config, "per_image_adaptive_lr", False):
        return False
    mode = getattr(train_config, "per_image_adaptive_lr_mode", "loss") or "loss"
    return str(mode).lower() == "lr"


def mean_window_scale(members: dict[str, float] | Iterable[float]) -> float:
    """Arithmetic mean of contributing file-item multipliers, each item once.

    A dict is keyed by item identity (path): a repeated image in the window
    contributes several gradient samples but one mean entry (last multiplier
    wins). Regularisation items that appear in the window are contributing
    members — they dilute the mean if their multiplier is 1.0. That is the
    Workstream 0 contract, not an accident. Empty → 1.0.
    """
    if isinstance(members, dict):
        values = list(members.values())
    else:
        values = list(members)
    if not values:
        return 1.0
    return float(sum(values) / len(values))

def window_sample_coefficients(sample_counts: Iterable[int]) -> tuple[float, ...]:
    """Return the exact per-microbatch coefficients for one update window.

    A microbatch containing ``B_j`` samples contributes ``B_j / sum(B_j)``.
    This is deliberately independent of the number of microbatches so unequal
    partitions remain equivalent to one combined batch.
    """
    counts = tuple(int(count) for count in sample_counts)
    if any(count < 0 for count in counts):
        raise ValueError(f"sample counts must be nonnegative, got {counts!r}")
    total = sum(counts)
    if total <= 0:
        return tuple(0.0 for _ in counts)
    return tuple(count / total for count in counts)


def _optimizer_parameters(optimizer: Any) -> Iterable[Any]:
    for group in getattr(unwrap_optimizer(optimizer), "param_groups", ()):
        yield from group.get("params", ())


def materialize_private_gradients(optimizer: Any) -> int:
    """Move low-precision hook buffers into ``param.grad`` exactly once.

    Adam8bit/Prodigy8bit stochastic accumulation stores the authoritative
    gradient in ``_accum_grad`` while leaving ``.grad`` empty.  Clipping or
    AMP unscale before materializing those buffers silently omits them.
    """
    moved = 0
    for parameter in _optimizer_parameters(optimizer):
        private = getattr(parameter, "_accum_grad", None)
        if private is None:
            continue
        if parameter.grad is None:
            parameter.grad = private
        else:
            parameter.grad = parameter.grad + private
        delattr(parameter, "_accum_grad")
        moved += 1
    return moved


def clear_optimizer_gradients(optimizer: Any) -> int:
    """Discard visible and private gradients for a failed update window."""
    cleared = 0
    for parameter in _optimizer_parameters(optimizer):
        if parameter.grad is not None:
            parameter.grad = None
            cleared += 1
        if hasattr(parameter, "_accum_grad"):
            delattr(parameter, "_accum_grad")
            cleared += 1
    return cleared


def prepare_optimizer_step(optimizer: Any) -> None:
    """Clear any previous overflow result before a new optimizer step.

    Accelerate overwrites its overflow result during ``step``. Plain test or
    third-party wrappers may expose the same mutable flag but leave the prior
    value in place, which would misclassify a successful update as skipped.
    """
    candidates = (optimizer, unwrap_optimizer(optimizer))
    seen: set[int] = set()
    for candidate in candidates:
        if candidate is None or id(candidate) in seen:
            continue
        seen.add(id(candidate))
        try:
            if hasattr(candidate, "_is_overflow"):
                candidate._is_overflow = False
            elif "step_was_skipped" in getattr(candidate, "__dict__", {}):
                candidate.step_was_skipped = False
        except (AttributeError, TypeError):
            # Read-only Accelerate properties are updated by its own step().
            continue




def optimizer_step_was_skipped(optimizer: Any) -> bool:
    """Read Accelerate's AMP-overflow result without guessing from loss values."""
    return bool(getattr(optimizer, "step_was_skipped", False))


def _snapshot_lr(lr: Any) -> Any:
    if torch.is_tensor(lr):
        return lr.detach().clone()
    return lr


def _scaled_lr(lr: Any, scale: float) -> Any:
    if torch.is_tensor(lr):
        return lr * scale
    return lr * scale


def _group_flag(optimizer: Any, key: str, default: Any = None) -> Any:
    groups = getattr(optimizer, "param_groups", None)
    if not groups:
        return default
    return groups[0].get(key, default)


def _class_name(optimizer: Any) -> str:
    return type(optimizer).__name__


def _module_name(optimizer: Any) -> str:
    return type(optimizer).__module__ or ""


def _is_fused_backward(optimizer: Any) -> bool:
    name = _class_name(optimizer)
    if name == "Automagic2":
        return True
    fused = getattr(optimizer, "fused", None)
    if fused is None:
        return False
    return bool(fused)


def is_fused_backward_optimizer(optimizer: Any) -> bool:
    """Return whether a concrete optimizer updates inside backward hooks."""
    return _is_fused_backward(unwrap_optimizer(optimizer))


def known_fused_backward_from_config(
    optimizer_type: Any, optimizer_params: Optional[dict[str, Any]] = None
) -> Optional[bool]:
    """Classify only factory options whose fused mode is explicit and known.

    ``None`` is intentionally returned for unknown/custom factories; the
    constructed ``OptimizerRuntimeAdapter`` remains authoritative for those.
    """
    name = str(optimizer_type or "").lower().replace("-", "")
    params = optimizer_params or {}
    if name in {"automagic2", "automagicv2"}:
        return True
    if name in {"automagic3", "automagic4", "automagic5", "automagicexperiment", "automagicexperimental"}:
        return bool(params.get("fused", True))
    if name in {"adamconvrot", "adam_convrot", "adafactor"}:
        return bool(params.get("fused", False))
    if name in {"muon", "came"}:
        return False
    return None


@dataclass
class OptimizerCapabilities:
    supports_step_scale: bool
    supports_active_param_mask: bool
    update_phase: UpdatePhase
    step_scale_strategy: StepScaleStrategy
    mask_strategy: MaskStrategy
    unsupported_reason: Optional[str]
    mask_unsupported_reason: Optional[str]
    optimizer_label: str


def classify_optimizer(optimizer: Any) -> OptimizerCapabilities:
    """Capability table for one constructed optimizer instance.

    Classification is by concrete class and live options, not by the factory
    name string. Unknown / external classes are unsupported until declared.
    """
    opt = unwrap_optimizer(optimizer)
    name = _class_name(opt)
    module = _module_name(opt)
    label = f"{module}.{name}" if module else name

    def group_lr(phase: UpdatePhase = "step") -> OptimizerCapabilities:
        return OptimizerCapabilities(
            supports_step_scale=True,
            supports_active_param_mask=True,
            update_phase=phase,
            step_scale_strategy="group_lr",
            mask_strategy="grad_none",
            unsupported_reason=None,
            mask_unsupported_reason=None,
            optimizer_label=label,
        )

    def native(phase: UpdatePhase) -> OptimizerCapabilities:
        return OptimizerCapabilities(
            supports_step_scale=True,
            supports_active_param_mask=True,
            update_phase=phase,
            step_scale_strategy="native",
            mask_strategy="native" if phase == "backward" else "grad_none",
            unsupported_reason=None,
            mask_unsupported_reason=None,
            optimizer_label=label,
        )

    def unsupported(
        reason: str,
        phase: UpdatePhase = "step",
        *,
        mask: bool = False,
        mask_reason: Optional[str] = None,
    ) -> OptimizerCapabilities:
        return OptimizerCapabilities(
            supports_step_scale=False,
            supports_active_param_mask=mask,
            update_phase=phase,
            step_scale_strategy="unsupported",
            mask_strategy="grad_none" if mask else "unsupported",
            unsupported_reason=reason,
            mask_unsupported_reason=None if mask else (mask_reason or reason),
            optimizer_label=label,
        )

    def native_no_mask(phase: UpdatePhase, mask_reason: str) -> OptimizerCapabilities:
        return OptimizerCapabilities(
            supports_step_scale=True,
            supports_active_param_mask=False,
            update_phase=phase,
            step_scale_strategy="native",
            mask_strategy="unsupported",
            unsupported_reason=None,
            mask_unsupported_reason=f"{label} {mask_reason}",
            optimizer_label=label,
        )

    if name == "Rose":
        return group_lr("step")

    if name in ("Adam", "AdamW", "Adagrad") and "torch.optim" in module:
        # torch fused=True is a step-time CUDA kernel, not fused-backward.
        return group_lr("step")

    if name in ("Muon", "BatchedMuon"):
        # Covers torch.optim.Muon, the vendored toolkit copy and BatchedMuon
        # (torch.optim.Muon's update with the per-matrix Newton-Schulz work
        # batched; same updates, same momentum_buffer state).  Muon reads
        # group["lr"] exactly once per step() and skips params without
        # grads, so a transient group-LR scale is a faithful final-update
        # scale (momentum buffer and orthogonalized update are lr-independent)
        # and a grad-none mask is a faithful inactive-param mask.
        return group_lr("step")

    if name == "CAME" and "toolkit.optimizers" in module:
        # Vendored CAME (Fizgig #416, v9.9.0).  group["lr"] touches the
        # update only through the final scale and the equally lr-proportional
        # weight-decay term — the factored/unfactored update path is
        # otherwise lr-independent — so a transient group-LR scale is a
        # faithful final-update scale.  Params without a grad are skipped,
        # so a grad-none mask is a faithful inactive-param mask.
        return group_lr("step")

    if name == "Adam8bit" and "toolkit.optimizers.adam8bit" in module:
        return group_lr("step")

    if name in ("Adam8bit", "AdamW8bit", "AdEMAMix8bit", "Lion8bit"):
        return group_lr("step")

    if name == "Adafactor":
        if _group_flag(opt, "relative_step", False):
            return unsupported(
                "Adafactor relative_step=True ignores group lr (_get_lr); "
                "a group-LR scale would be a silent no-op. Set relative_step: false "
                "or disable per_image_adaptive_lr_mode: lr.",
                mask=True,
            )
        if _group_flag(opt, "scale_parameter", False):
            return unsupported(
                "Adafactor scale_parameter=True makes its per-parameter LR a function "
                "of post-update weights (state['RMS']); a one-window step scale would "
                "permanently perturb it. Set scale_parameter: false or use "
                "per_image_adaptive_lr_mode: loss.",
                mask=True,
            )
        if _is_fused_backward(opt):
            return native("backward")
        if _group_flag(opt, "beta1", None) is not None:
            return native("step")
        return group_lr("step")

    if name == "Automagic":
        return native("step")
    if name == "Automagic2":
        return native("backward")
    if name in {"Automagic3", "Automagic4"}:
        return native_no_mask(
            "backward" if _is_fused_backward(opt) else "step",
            _AUTOMAGIC_GROUP_VOTE_REASON,
        )
    if name == "Automagic5":
        # Overrides Automagic3's per-param update (and its Triton kernels) and
        # never reads _runtime_step_scale, so "native" would be a silent no-op.
        # The phase still matters: it is fused by default, and the
        # multi-backward guard keys off update_phase.
        return unsupported(
            "Automagic5 does not read a transient step scale; its update path "
            "applies the pooled internal lr directly. Use "
            "per_image_adaptive_lr_mode: loss or disable the feature.",
            "backward" if _is_fused_backward(opt) else "step",
            mask_reason=f"{label} {_AUTOMAGIC_GROUP_VOTE_REASON}",
        )
    if name == "AutomagicEXPERIMENT":
        return native_no_mask(
            "backward" if _is_fused_backward(opt) else "step",
            _AUTOMAGIC_GROUP_VOTE_REASON,
        )
    if name == "AdamConvRot":
        return native("backward" if _is_fused_backward(opt) else "step")

    if name == "Prodigy8bit":
        return native("step")

    if name == "Prodigy":
        return unsupported(
            "prodigyopt.Prodigy feeds group lr into the d-hat recursion "
            "(numerator and s memory); a temporary group-LR mutation corrupts d. "
            "A copied-step subclass is not a small reviewable patch. Use "
            "per_image_adaptive_lr_mode: loss, disable the feature, or switch to "
            "prodigy8bit (native final-update scale).",
            mask=True,
        )

    if name.startswith("DAdapt"):
        return unsupported(
            "D-Adaptation uses group lr inside its adaptation equations; "
            "a temporary group-LR mutation is not a faithful final-update scale. "
            "Use per_image_adaptive_lr_mode: loss or disable the feature.",
            mask_reason=(
                f"{label} is not classified for active-parameter masks "
                "(dadaptation is not a maintained factory target)."
            ),
        )

    if name == "Lion" and "lion_pytorch" in module:
        return unsupported(
            f"{label} is not classified for step scaling in this fork "
            "(lion_pytorch is not a maintained factory target). "
            "Use per_image_adaptive_lr_mode: loss or disable the feature.",
            mask_reason=(
                f"{label} is not classified for active-parameter masks "
                "(lion_pytorch is not a maintained factory target)."
            ),
        )

    return unsupported(
        f"{label} has not declared supports_step_scale. "
        "Declare a faithful group-LR or native strategy before using "
        "per_image_adaptive_lr_mode: lr.",
        mask_reason=(
            f"{label} has not declared supports_active_param_mask. "
            "Declare a faithful grad-none or native mask before using "
            "modality_block_routing."
        ),
    )



class OptimizerRuntimeAdapter:
    """Transient step-scale / active-param window around one optimizer update.

    ``begin_window`` / ``end_window`` must be paired; ``end_window`` is safe
    to call extra times and must run from ``finally``.
    """

    def __init__(self, caps: OptimizerCapabilities):
        self.supports_step_scale = caps.supports_step_scale
        self.supports_active_param_mask = caps.supports_active_param_mask
        self.update_phase: UpdatePhase = caps.update_phase
        self.step_scale_strategy: StepScaleStrategy = caps.step_scale_strategy
        self.mask_strategy: MaskStrategy = caps.mask_strategy
        self.unsupported_reason = caps.unsupported_reason
        self.mask_unsupported_reason = caps.mask_unsupported_reason
        self.optimizer_label = caps.optimizer_label
        self.last_step_scale = 1.0
        self._snapshot_lrs: Optional[list[tuple[dict, Any]]] = None
        self._window_open = False
        self._native_opt: Any = None

    @classmethod
    def inspect(cls, optimizer: Any, optimizer_type: Optional[str] = None) -> "OptimizerRuntimeAdapter":
        caps = classify_optimizer(optimizer)
        if optimizer_type:
            caps.optimizer_label = f"{optimizer_type} ({caps.optimizer_label})"
        return cls(caps)

    def validate_for_train_config(self, train_config: Any) -> None:
        # Fused-backward optimizers are unsafe for every multi-backward window,
        # not only for adaptive-LR or modality-routing callers.  Keep this
        # concrete capability check unconditional so ordinary accumulation
        # cannot bypass it.
        if self.update_phase == "backward":
            self._reject_fused_incompatibilities(train_config)
        if uses_adaptive_lr_step_scale(train_config):
            if not self.supports_step_scale:
                reason = self.unsupported_reason or "supports_step_scale is false"
                raise ValueError(
                    f"per_image_adaptive_lr_mode='lr' requires optimizer step scaling, but "
                    f"{self.optimizer_label} does not support it: {reason}"
                )
        if uses_modality_block_routing(train_config):
            if not self.supports_active_param_mask:
                reason = (
                    self.mask_unsupported_reason
                    or self.unsupported_reason
                    or "supports_active_param_mask is false"
                )
                raise ValueError(
                    f"modality_block_routing requires an active-parameter mask, but "
                    f"{self.optimizer_label} does not support it: {reason}"
                )
            if self.update_phase == "backward":
                loss_type = getattr(train_config, "loss_type", "mse")
                if loss_type == "mean_flow":
                    raise ValueError(
                        f"modality_block_routing with fused-backward optimizer "
                        f"{self.optimizer_label} cannot wrap the mean_flow second "
                        f"backward. Disable routing or use a step-time optimizer."
                    )

    def _reject_fused_incompatibilities(self, train_config: Any) -> None:
        grad_accum = int(getattr(train_config, "gradient_accumulation", 1) or 1)
        grad_accum_steps = getattr(train_config, "gradient_accumulation_steps", 1)
        try:
            grad_accum_steps = int(grad_accum_steps)
        except (TypeError, ValueError):
            grad_accum_steps = 1
        single_item = bool(getattr(train_config, "single_item_batching", False))
        loss_type = getattr(train_config, "loss_type", "mse")

        problems = []
        if grad_accum > 1:
            problems.append(f"gradient_accumulation={grad_accum}")
        if grad_accum_steps != 1:
            problems.append(f"gradient_accumulation_steps={grad_accum_steps}")
        if single_item:
            problems.append("single_item_batching=True")
        if loss_type == "mean_flow":
            problems.append("loss_type='mean_flow' (second backward bypasses the fused window)")
        if not problems:
            return
        raise ValueError(
            f"fused-backward optimizer {self.optimizer_label} cannot preserve "
            f"one-update-per-backward semantics with {', '.join(problems)}. "
            f"Set those options to a single backward per update, switch to a "
            f"step-time optimizer, or disable the multi-backward path."
        )

    def begin_window(
        self,
        optimizer: Any,
        step_scale: float = 1.0,
        active_params: Optional[Iterable[Any]] = None,
    ) -> None:
        if self._window_open:
            self.end_window(optimizer)
        scale = float(step_scale)
        if not math.isfinite(scale) or scale < 0.0:
            raise ValueError(
                f"step_scale must be a finite number >= 0, got {step_scale!r}"
            )
        if active_params is not None and not self.supports_active_param_mask:
            reason = self.mask_unsupported_reason or "supports_active_param_mask is false"
            raise RuntimeError(
                f"{self.optimizer_label} does not support an active-parameter mask "
                f"({reason})."
            )
        try:
            self._window_open = True
            self.last_step_scale = scale
            opt = unwrap_optimizer(optimizer)
            if active_params is not None:
                active_ids = frozenset(id(p) for p in active_params)
                if self.mask_strategy == "native":
                    setattr(opt, _NATIVE_MASK_ATTR, active_ids)
                    self._native_opt = opt
                elif self.mask_strategy == "grad_none":
                    for group in opt.param_groups:
                        for param in group["params"]:
                            if id(param) not in active_ids:
                                param.grad = None
                                if hasattr(param, "_accum_grad"):
                                    del param._accum_grad
                else:
                    raise RuntimeError(
                        f"{self.optimizer_label} has no implementable active-parameter mask"
                    )
            if scale == 1.0:
                return
            if not self.supports_step_scale:
                reason = self.unsupported_reason or "supports_step_scale is false"
                raise RuntimeError(
                    f"Cannot apply step_scale={scale} on {self.optimizer_label}: {reason}"
                )
            if self.step_scale_strategy == "group_lr":
                snapshot: list[tuple[dict, Any]] = []
                self._snapshot_lrs = snapshot
                for group in opt.param_groups:
                    # Stamp before the first scaled window so Rose wd_schedule does
                    # not capture a scaled lr via setdefault("initial_lr", lr).
                    if "initial_lr" not in group:
                        group["initial_lr"] = _snapshot_lr(group["lr"])
                    lr = group["lr"]
                    snapshot.append((group, _snapshot_lr(lr)))
                    group["lr"] = _scaled_lr(lr, scale)
                return
            if self.step_scale_strategy == "native":
                setattr(opt, _NATIVE_ATTR, scale)
                self._native_opt = opt
                return
            raise RuntimeError(
                f"{self.optimizer_label} has no implementable step-scale strategy"
            )
        except Exception:
            self.end_window(optimizer)
            raise

    def end_window(self, optimizer: Any = None) -> None:
        snapshot = self._snapshot_lrs
        self._snapshot_lrs = None
        if snapshot is not None:
            for group, lr in snapshot:
                group["lr"] = lr
        native_opt = self._native_opt
        self._native_opt = None
        if native_opt is None and optimizer is not None:
            native_opt = unwrap_optimizer(optimizer)
        if native_opt is not None:
            if hasattr(native_opt, _NATIVE_ATTR):
                setattr(native_opt, _NATIVE_ATTR, 1.0)
            if hasattr(native_opt, _NATIVE_MASK_ATTR):
                setattr(native_opt, _NATIVE_MASK_ATTR, None)
        self._window_open = False

