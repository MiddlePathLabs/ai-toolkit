"""``train.low_noise_share_schedule``: change how much of training lands below sigma 0.5 from epoch to epoch.

Syntax (percent, Fizgig's "Clean-end share"; epochs are 1-based):

- ``"P"``: P% every epoch.
- ``"A:N:B"``: A% for epochs 1..N, then B%.
- ``"A:H:B:E"``: A% until epoch H, then a straight slide to B% by epoch E, B% after.
- ``"A:H:B:E:R"``: as above, but after epoch E the higher of A and B, with every Rth epoch at the lower one and at
  half the learning rate (a "refresh" epoch).

Fizgig's MOSS-Image LoRA preset is ``"11:7:40:8:3"``: about the model's own share for 7 epochs, then 40% from epoch 8,
with every 3rd epoch after that back at 11% and half LR. Its author reports this stopped late hair darkening and gave the
best late likeness (one dataset, judged by eye), so A/B it.

Timestep types:

- ``trunc_logit_normal`` (MOSS-Image's draw): each epoch's share is met by moving ``logit_loc`` (the Z mean); scale,
  cutoff and the uniform mix stay as configured. The share is solved on the sampler's exact snapped grid, uniform draws
  included.
- ``shift``: each epoch's share is met with a training shift, as ``train.low_noise_share`` does
  (``toolkit/low_noise_share.py``), and with the same fail-closed checks.

Only the training draw changes; sampling and previews keep the model's settings. The share depends only on the epoch
number, which resume restores, so a resumed run continues on the same schedule.

Idea and schedule syntax from Fizgig ``moss_image/driver.py`` (``_share``, ``mu_for_clean_share``), Apache-2.0; see
``docs/licenses/Fizgig-NOTICE.txt``. Reimplemented for this sampler's grid and both timestep types.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from toolkit.low_noise_share import LOW_NOISE_SIGMA, bind_low_noise_share, shift_for_low_noise_share
from toolkit.print import print_acc

SUPPORTED_TYPES = ("trunc_logit_normal", "shift")
_USAGE = ("give P, A:N:B (A% for the first N epochs, then B%), A:H:B:E (A% until epoch H, sliding to B% by epoch E) "
          "or A:H:B:E:R (after E, the higher share with every Rth epoch at the lower one and half LR); shares in "
          "percent, strictly between 0 and 100")


@dataclass(frozen=True)
class ShareSchedule:
    first: float           # fraction
    until: int
    rest: float            # fraction
    end: int
    every: int             # 0 = no refresh epochs
    text: str

    def at(self, epoch: int) -> Tuple[float, bool]:
        """(share as a fraction, half LR?) for 1-based ``epoch``."""
        e = max(1, int(epoch))
        if e <= self.until:
            share = self.first
        elif e >= self.end:
            share = self.rest
        else:
            share = self.first + (self.rest - self.first) * (e - self.until) / (self.end - self.until)
        half = False
        if self.every > 0 and e > self.end:
            refresh = (e - self.end) % self.every == 0
            share = min(self.first, self.rest) if refresh else max(self.first, self.rest)
            half = refresh and self.first != self.rest
        return share, half


def parse_share_schedule(text: Any) -> ShareSchedule:
    if isinstance(text, bool):
        raise ValueError(f"low_noise_share_schedule {text!r}: {_USAGE}")
    if isinstance(text, int) and text >= 100:
        # YAML 1.1 reads an unquoted 11:7:40 as a base-60 integer
        raise ValueError(f"low_noise_share_schedule {text!r}: quote the schedule in YAML (\"11:7:40:8:3\"); "
                         f"unquoted, a:b:c is read as a base-60 number")
    raw = str(text).replace("%", "").strip()
    try:
        parts = [float(x) for x in raw.split(":")]
    except ValueError:
        raise ValueError(f"low_noise_share_schedule {text!r}: {_USAGE}") from None
    if len(parts) not in (1, 3, 4, 5):
        raise ValueError(f"low_noise_share_schedule {text!r}: {_USAGE}")
    if len(parts) == 1:
        parts = [parts[0], 0, parts[0]]
    first, until, rest = parts[:3]
    end = parts[3] if len(parts) >= 4 else until
    every = parts[4] if len(parts) == 5 else 0
    for share in (first, rest):
        if not 0.0 < share < 100.0:
            raise ValueError(f"low_noise_share_schedule {text!r}: shares must be in (0, 100), got {share:g}")
        if share < 1.0:
            # train.low_noise_share is a fraction (0.6); this option is in percent (60)
            raise ValueError(f"low_noise_share_schedule {text!r}: shares are in percent (40 = 40%), got {share:g}; "
                             f"use at least 1")
    for n in (until, end, every):
        if n < 0 or n != int(n):
            raise ValueError(f"low_noise_share_schedule {text!r}: epochs must be whole numbers >= 0, got {n:g}")
    if end < until:
        raise ValueError(f"low_noise_share_schedule {text!r}: the slide ends (epoch {end:g}) before it starts "
                         f"(epoch {until:g})")
    return ShareSchedule(first / 100.0, int(until), rest / 100.0, int(end), int(every), raw)


# ---------------------------------------------------------------- trunc_logit_normal

def _survival_cdf(x: float, loc: float, scale: float) -> float:
    """P(S <= x) for S = sigmoid(-Z), Z ~ N(loc, scale^2) (same form as the sampler)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return 0.5 * math.erfc((math.log((1.0 - x) / x) - loc) / (scale * math.sqrt(2.0)))


def low_noise_share_of_logit_loc(loc: float, scale: float = 0.95, cutoff: float = 0.95, uniform_frac: float = 0.01,
                                 total: int = 1000) -> float:
    """Exact share of trunc_logit_normal timesteps with sigma (= step / total) below 0.5.
    A truncated draw s lands on step ceil(s / cutoff * total); a uniform one on floor(u * total) + 1."""
    j = math.ceil(total * LOW_NOISE_SIGMA) - 1          # largest step with step / total < 0.5
    f_cut = _survival_cdf(cutoff, loc, scale)
    trunc = _survival_cdf(cutoff * j / total, loc, scale) / f_cut if f_cut > 0 else 0.0
    return (1.0 - uniform_frac) * trunc + uniform_frac * j / total


def logit_loc_for_low_noise_share(share: float, scale: float = 0.95, cutoff: float = 0.95,
                                  uniform_frac: float = 0.01, total: int = 1000) -> float:
    """The logit_loc that puts ``share`` of trunc_logit_normal draws below sigma 0.5 (the share rises with loc)."""
    lo, hi = -12.0, 12.0
    lo_share = low_noise_share_of_logit_loc(lo, scale, cutoff, uniform_frac, total)
    hi_share = low_noise_share_of_logit_loc(hi, scale, cutoff, uniform_frac, total)
    if not lo_share <= share <= hi_share:
        raise ValueError(f"a {share:.1%} share below sigma 0.5 is out of reach for this draw "
                         f"({lo_share:.1%} to {hi_share:.1%} with uniform_frac {uniform_frac:g})")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if low_noise_share_of_logit_loc(mid, scale, cutoff, uniform_frac, total) < share:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- binding

class LowNoiseShareSchedule:
    """Bound schedule: ``for_epoch(epoch_num)`` gives the set_train_timesteps overrides and the LR scale."""

    def __init__(self, schedule: ShareSchedule, timestep_type: str, train_config: Any, scheduler: Any):
        self.schedule = schedule
        self.timestep_type = timestep_type
        self._cfg = train_config
        self._scheduler = scheduler
        self._cache: Dict[Tuple[float, bool], Dict[str, float]] = {}
        self._last_logged: Optional[Tuple[float, bool]] = None
        config = getattr(scheduler, "config", None)
        # the trunc_logit_normal draw snaps to this scheduler's own grid (custom_flowmatch_sampler)
        self._total = int(config.get("num_train_timesteps", 1000)) if config is not None else 1000

    def _overrides(self, share: float) -> Dict[str, float]:
        if self.timestep_type == "trunc_logit_normal":
            return {"logit_loc": logit_loc_for_low_noise_share(
                share, float(self._cfg.timestep_logit_scale), float(self._cfg.timestep_sigma_cutoff),
                float(self._cfg.timestep_uniform_frac), self._total)}
        u_min = float(self._scheduler.sigma_min)
        u_max = float(self._scheduler.sigma_max)
        return {"shift_override": shift_for_low_noise_share(share, u_min, u_max)}

    def for_epoch(self, epoch_num: int) -> Tuple[Dict[str, float], float]:
        """epoch_num: the trainer's 0-based epoch counter."""
        share, half = self.schedule.at(int(epoch_num) + 1)
        key = (round(share, 6), half)
        if key not in self._cache:
            self._cache[key] = self._overrides(share)
        overrides = self._cache[key]
        if key != self._last_logged:
            self._last_logged = key
            (name, value), = overrides.items()
            print_acc(f"[low-noise-schedule] epoch {int(epoch_num) + 1}: {share:.1%} of training draws below sigma 0.5 "
                      f"({name} {value:.4g})" + (", half learning rate (refresh epoch)" if half else ""))
        return overrides, (0.5 if half else 1.0)


def bind_low_noise_share_schedule(train_config: Any, sd: Any, optimizer_runtime: Any = None
                                  ) -> Optional[LowNoiseShareSchedule]:
    text = getattr(train_config, "low_noise_share_schedule", None)
    if text is None or str(text).strip() == "":
        return None
    schedule = parse_share_schedule(text)
    timestep_type = getattr(train_config, "timestep_type", None)
    problems = []
    if getattr(train_config, "low_noise_share", None) is not None:
        problems.append("low_noise_share is also set (use one or the other)")
    if timestep_type not in SUPPORTED_TYPES:
        problems.append(f"timestep_type={timestep_type!r} (needs one of {', '.join(SUPPORTED_TYPES)})")
    if float(getattr(train_config, "timestep_focus_prob", 0.0) or 0.0) > 0.0:
        problems.append("timestep_focus_prob > 0 (it moves draws the share doesn't count)")
    if timestep_type == "trunc_logit_normal":
        if getattr(train_config, "noise_scheduler", None) != "flowmatch":
            problems.append(f"noise_scheduler={train_config.noise_scheduler!r} (needs 'flowmatch')")
        if getattr(train_config, "linear_timesteps", False) or getattr(train_config, "linear_timesteps2", False):
            problems.append("linear_timesteps/linear_timesteps2 is on")
        for key in ("content_or_style", "content_or_style_reg"):
            value = getattr(train_config, key, "balanced")
            if value != "balanced":
                problems.append(f"{key}={value!r} (needs 'balanced'; the cubic bias would stack)")
        total = int(getattr(train_config, "num_train_timesteps", 1000))
        if int(getattr(train_config, "min_denoising_steps", 0)) != 0 or int(
            getattr(train_config, "max_denoising_steps", total - 1)
        ) < total - 1:
            problems.append("min/max_denoising_steps narrow the range")
        if float(getattr(train_config, "first_timestep_chance", 0.0) or 0.0) > 0.0:
            problems.append("first_timestep_chance > 0")
        if getattr(sd, "is_multistage", False):
            problems.append("multistage models pick their own timestep ranges")
        if getattr(getattr(sd, "noise_scheduler", None), "fixed_train_sigmas", None) is not None:
            problems.append("the model trains on its own fixed sigma grid")
    if schedule.every > 0 and schedule.first != schedule.rest:
        if optimizer_runtime is None or not getattr(optimizer_runtime, "supports_step_scale", False):
            label = getattr(optimizer_runtime, "optimizer_label", "this optimizer")
            problems.append(f"refresh epochs need a per-step LR scale, which {label} does not support "
                            f"(drop the 5th number)")
    if problems:
        raise ValueError(f"train.low_noise_share_schedule {schedule.text!r} can't run: " + "; ".join(problems))

    if timestep_type == "shift":
        # reuse low_noise_share's fail-closed checks on a probe share (it also logs the model default)
        probe = type("_Probe", (), {})()
        probe.__dict__.update(vars(train_config))
        probe.low_noise_share = schedule.at(1)[0]
        bind_low_noise_share(probe, sd)
    bound = LowNoiseShareSchedule(schedule, timestep_type, train_config, getattr(sd, "noise_scheduler", None))
    default = None
    if timestep_type == "trunc_logit_normal":
        # on the scheduler's own grid, the same one the per-epoch solve uses
        default = low_noise_share_of_logit_loc(
            float(train_config.timestep_logit_loc), float(train_config.timestep_logit_scale),
            float(train_config.timestep_sigma_cutoff), float(train_config.timestep_uniform_frac), bound._total)
    # solve both ends now (a slide lies between them) so an unreachable share fails here, not mid-run
    for share in (schedule.first, schedule.rest):
        bound._overrides(share)
    print_acc(f"[low-noise-schedule] {schedule.text!r} on {timestep_type}"
              + (f"; the configured timestep_logit_loc {float(train_config.timestep_logit_loc):g} gives "
                 f"{default:.1%} and is replaced each epoch" if default is not None else ""))
    return bound
