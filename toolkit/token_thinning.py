"""``train.background_kept``: run only part of a picture's background tokens through the model on each step.

Every subject token runs, along with a ring ``RING`` tokens wide around the subject. Of the rest of the background, a
fresh random share runs each step: enough context for the subject's attention (its light and its blending), at a
fraction of the cost. Each kept token keeps its own RoPE position. One plan serves the whole step: the prior, primary
and preservation (blank-prompt / DOP) passes all run the same kept tokens, and the preservation MSE is keep-weighted
like the main loss.

The loss covers the kept tokens. By default (``background_kept_reweight: true``) each kept background token is weighted
by 1 / (its share kept), and the per-picture denominator stays the full picture's. The objective therefore matches the
unthinned run in expectation, so an A/B measures speed and noise rather than a changed objective. With
``reweight: false`` the background simply counts less, at about the kept share, which is closer to Fizgig's
behaviour, whose loss is renormalised over the kept tokens.

The subject is the binary person mask: ``subject_mask``'s cached person mask when that is enabled, else the dataset
mask (``mask_path``) above 0.5. A step without one runs whole. The selection is derived from (seed, step) alone, so it
holds no state, survives exact resume, and leaves the global RNG (noise, timesteps) unchanged.

The model owns the final count. It rounds the kept tokens up so that text + image fills its compile padding (Krea 2
pads to 256 when it pads), because those slots cost the same either way, and to a multiple of 32 when it doesn't pad.

Idea and ring / share design from Fizgig ``families/thinning.py`` (``thin_tokens``), Apache-2.0; see
``docs/licenses/Fizgig-NOTICE.txt``. Reimplemented for this trainer's subject masks, loss reduction and resume.
"""
from __future__ import annotations

import hashlib
from typing import Optional

import torch
import torch.nn.functional as F

RING = 2


def keep_share(value) -> Optional[float]:
    """A config value as a share 0 < f < 1, or None (thinning off). Raises on anything else."""
    if value is None:
        return None
    f = float(value)
    if f >= 1.0:
        return None
    if not 0.0 < f < 1.0:
        raise ValueError(f"train.background_kept must be in (0, 1) (or 1 / unset for off); got {value!r}")
    return f


def step_generator(seed: int, step: int) -> torch.Generator:
    """A CPU generator for one step's selection, from (seed, step) only."""
    h = hashlib.sha256(f"background_kept:{int(seed)}:{int(step)}".encode()).digest()
    g = torch.Generator(device="cpu")
    g.manual_seed(int.from_bytes(h[:8], "little") & ((1 << 63) - 1))
    return g


class BackgroundKeep:
    """One picture's token plan. ``core`` and ``order`` are fixed by the trainer, and ``select`` (called by the model,
    which knows its text length and padding) fixes the kept set."""

    def __init__(self, core: torch.Tensor, order: torch.Tensor, frac: float, grid: tuple, patch: int):
        self.core_idx = core.nonzero().flatten()          # (n_core,) row-major token indices, always kept
        self.order = order                                # (n_bg,) background token indices, random order
        self.frac = float(frac)
        self.grid = (int(grid[0]), int(grid[1]))          # token grid (ht, wt)
        self.patch = int(patch)
        self.n_tokens = self.grid[0] * self.grid[1]
        self.keep: Optional[torch.Tensor] = None          # set by select(); None = every token runs
        self.n_bg_kept = len(order)
        self._selected = False

    @property
    def n_core(self) -> int:
        return int(self.core_idx.numel())

    @property
    def n_bg(self) -> int:
        return int(self.order.numel())

    def select(self, text_len: int, round_to: int = 1) -> Optional[torch.Tensor]:
        """The sorted image-token indices to run (on the CPU), or None when every token would run. The count is rounded
        up so that ``text_len`` + kept is a multiple of ``round_to``. The first call fixes the set: every later pass of
        the step (prior, primary, preservation) gets the same tokens, whatever its own text length."""
        if self._selected:                                # one set per step, whichever pass asks first
            return self.keep
        self._selected = True
        want = self.n_core + int(round(self.frac * self.n_bg))
        if round_to > 1:
            total = -(-(want + int(text_len)) // round_to) * round_to
            want = total - int(text_len)
        n_keep = max(self.n_core, min(self.n_tokens, want))
        if n_keep >= self.n_tokens:
            self.keep, self.n_bg_kept = None, self.n_bg
            return None
        self.n_bg_kept = n_keep - self.n_core
        self.keep = torch.cat((self.core_idx, self.order[: self.n_bg_kept])).sort().values
        return self.keep

    def loss_weight(self, reweight: bool = True) -> Optional[torch.Tensor]:
        """(1, 1, h, w) latent-resolution numerator weights: 1 on core tokens, 1/share (or 1) on kept background,
        0 on dropped tokens. None when nothing was dropped."""
        if self.keep is None:
            return None
        w = torch.zeros(self.n_tokens, dtype=torch.float32)
        w[self.core_idx] = 1.0
        bg_kept = self.order[: self.n_bg_kept]
        w[bg_kept] = (self.n_bg / max(1, self.n_bg_kept)) if reweight else 1.0
        w = w.view(1, 1, *self.grid)
        if self.patch > 1:
            w = w.repeat_interleave(self.patch, dim=2).repeat_interleave(self.patch, dim=3)
        return w


def plan_background_keep(person: torch.Tensor, latent_hw: tuple, patch: int, frac: float,
                         generator: torch.Generator, ring: int = RING) -> Optional[BackgroundKeep]:
    """A plan from one picture's person mask ((H, W), (1, H, W) or (1, 1, H, W), any resolution, >0.5 = person).
    Returns None when the picture has no person or no background (it runs whole)."""
    m = person.detach().float().cpu()
    while m.dim() < 4:
        m = m.unsqueeze(0)
    m = m[:1, :1]
    lh, lw = int(latent_hw[0]), int(latent_hw[1])
    if lh % patch or lw % patch:
        return None
    ht, wt = lh // patch, lw // patch
    # A token is subject when any of its area is: max over the token, from whatever resolution the mask has.
    up = F.interpolate((m > 0.5).float(), size=(lh, lw), mode="nearest") if m.shape[-2:] != (lh, lw) else (m > 0.5).float()
    subj = F.max_pool2d(up, patch, stride=patch) if patch > 1 else up
    subj = subj[0, 0] > 0
    if not bool(subj.any()):
        return None
    core = F.max_pool2d(subj[None, None].float(), 2 * ring + 1, stride=1, padding=ring)[0, 0] > 0
    core = core.flatten()
    bg_idx = (~core).nonzero().flatten()
    if bg_idx.numel() == 0:
        return None
    order = bg_idx[torch.randperm(bg_idx.numel(), generator=generator)]
    return BackgroundKeep(core, order, frac, (ht, wt), patch)


def preservation_mse_kept(student: torch.Tensor, reference: torch.Tensor, keep_weight: torch.Tensor) -> torch.Tensor:
    """The preservation MSE of two thinned predictions: keep-weighted squared error over every element, so it estimates
    the whole picture's mean without bias (reweight) and matches it when nothing was dropped."""
    se = (student.float() - reference.detach().float()).pow(2)
    w = keep_weight.to(device=se.device, dtype=torch.float32).expand(se.shape)
    return (se * w).mean()


def apply_keep_weight(visual_weights, normalization_weights, keep_weight, loss_shape, device):
    """Fold a keep weight into the loss reduction's (numerator, denominator) weights. The denominator keeps the
    full picture's weights, so thinning neither rescales the loss nor counts dropped tokens."""
    kw = keep_weight.to(device=device, dtype=torch.float32).expand(loss_shape)
    if visual_weights is None:
        return kw, torch.ones(loss_shape, device=device, dtype=torch.float32)
    if normalization_weights is None:
        normalization_weights = visual_weights
    return visual_weights * kw, normalization_weights
