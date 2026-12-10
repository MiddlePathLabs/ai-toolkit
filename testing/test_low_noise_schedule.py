"""train.low_noise_share_schedule (toolkit/low_noise_schedule.py): parsing, per-epoch shares, the trunc_logit_normal
solver against the real sampler, and the bind checks."""
from types import SimpleNamespace

import pytest
import torch

from toolkit.config_modules import TrainConfig
from toolkit.low_noise_schedule import (
    bind_low_noise_share_schedule,
    logit_loc_for_low_noise_share,
    low_noise_share_of_logit_loc,
    parse_share_schedule,
)
from toolkit.samplers.custom_flowmatch_sampler import CustomFlowMatchEulerDiscreteScheduler


def _moss_scheduler():
    return CustomFlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False)


def _runtime(ok=True):
    return SimpleNamespace(supports_step_scale=ok, optimizer_label="TestOpt")


def _cfg(**overrides):
    base = dict(timestep_type="trunc_logit_normal", noise_scheduler="flowmatch", low_noise_share_schedule="11:7:40:8:3")
    base.update(overrides)
    return TrainConfig(**base)


def _sd(scheduler=None):
    return SimpleNamespace(noise_scheduler=scheduler or _moss_scheduler(), is_multistage=False, arch="moss_image")


# ---------------------------------------------------------------- parsing and per-epoch shares

def test_fizgig_moss_preset():
    s = parse_share_schedule("11:7:40:8:3")
    got = {e: s.at(e) for e in range(1, 15)}
    for e in range(1, 8):
        assert got[e] == (pytest.approx(0.11), False)
    assert got[8] == (pytest.approx(0.40), False)
    assert got[9] == (pytest.approx(0.40), False)
    assert got[10] == (pytest.approx(0.40), False)
    assert got[11] == (pytest.approx(0.11), True)    # refresh: lower share, half LR
    assert got[12] == (pytest.approx(0.40), False)
    assert got[14] == (pytest.approx(0.11), True)


def test_slide():
    s = parse_share_schedule("75:6:40:10")
    assert s.at(6)[0] == pytest.approx(0.75)
    assert s.at(8)[0] == pytest.approx(0.575)
    assert s.at(10)[0] == pytest.approx(0.40)
    assert s.at(30) == (pytest.approx(0.40), False)


def test_split_and_single():
    s = parse_share_schedule("75:5:40")
    assert s.at(5)[0] == pytest.approx(0.75) and s.at(6)[0] == pytest.approx(0.40)
    one = parse_share_schedule("30%")
    assert one.at(1) == (pytest.approx(0.30), False) and one.at(99) == (pytest.approx(0.30), False)


@pytest.mark.parametrize("bad", ["", "x", "10:2", "0:3:40", "0.4", "0.4:3:40", "10:3:100", "10:3.5:40", "40:8:30:6", "1:2:3:4:5:6", True])
def test_parse_rejects(bad):
    with pytest.raises(ValueError):
        parse_share_schedule(bad)


def test_yaml_base60_gets_a_hint():
    with pytest.raises(ValueError, match="quote"):
        parse_share_schedule(40060)  # PyYAML 1.1 reads unquoted 11:7:40 as 11*3600 + 7*60 + 40


def test_config_validates_at_load():
    assert TrainConfig().low_noise_share_schedule is None
    assert TrainConfig(low_noise_share_schedule=" 11:7:40:8:3 ").low_noise_share_schedule == "11:7:40:8:3"
    with pytest.raises(ValueError):
        TrainConfig(low_noise_share_schedule="11:7")


# ---------------------------------------------------------------- trunc_logit_normal solver

def test_moss_reference_is_about_eleven_percent():
    # Fizgig: "The reference's own mu -1.09 gives about 11%"
    assert low_noise_share_of_logit_loc(-1.09) == pytest.approx(0.11, abs=0.01)


@pytest.mark.parametrize("share", [0.05, 0.11, 0.30, 0.40, 0.75])
def test_solver_roundtrips(share):
    loc = logit_loc_for_low_noise_share(share)
    assert low_noise_share_of_logit_loc(loc) == pytest.approx(share, abs=1e-6)


@pytest.mark.parametrize("share", [0.11, 0.40])
def test_solver_matches_real_sampler(share):
    torch.manual_seed(0)
    scheduler = _moss_scheduler()
    loc = logit_loc_for_low_noise_share(share)
    below = total = 0
    for _ in range(40):
        scheduler.set_train_timesteps(1000, device="cpu", timestep_type="trunc_logit_normal", logit_loc=loc)
        sigmas = scheduler.timesteps.float() / 1000.0
        below += int((sigmas < 0.5).sum())
        total += sigmas.numel()
    assert below / total == pytest.approx(share, abs=0.006)  # 40k draws: ~3 sigma


def test_unreachable_share_refused():
    with pytest.raises(ValueError, match="out of reach"):
        logit_loc_for_low_noise_share(0.999, uniform_frac=0.5)


# ---------------------------------------------------------------- binding

def test_bind_off_by_default():
    assert bind_low_noise_share_schedule(TrainConfig(), _sd(), _runtime()) is None


def test_bind_trunc_logit_normal_per_epoch():
    bound = bind_low_noise_share_schedule(_cfg(), _sd(), _runtime())
    over, lr = bound.for_epoch(0)          # trainer epoch_num 0 = epoch 1
    assert set(over) == {"logit_loc"} and lr == 1.0
    assert low_noise_share_of_logit_loc(over["logit_loc"]) == pytest.approx(0.11, abs=1e-6)
    over, lr = bound.for_epoch(7)          # epoch 8
    assert low_noise_share_of_logit_loc(over["logit_loc"]) == pytest.approx(0.40, abs=1e-6) and lr == 1.0
    over, lr = bound.for_epoch(10)         # epoch 11: refresh
    assert low_noise_share_of_logit_loc(over["logit_loc"]) == pytest.approx(0.11, abs=1e-6) and lr == 0.5


def test_bind_respects_configured_scale_cutoff_uniform():
    cfg = _cfg(timestep_logit_scale=1.2, timestep_sigma_cutoff=0.9, timestep_uniform_frac=0.05,
               low_noise_share_schedule="30")
    over, _ = bind_low_noise_share_schedule(cfg, _sd(), _runtime()).for_epoch(0)
    assert low_noise_share_of_logit_loc(over["logit_loc"], 1.2, 0.9, 0.05) == pytest.approx(0.30, abs=1e-6)


def test_bind_shift_type():
    from toolkit.low_noise_share import low_noise_share_of_shift
    scheduler = CustomFlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=12.0, use_dynamic_shifting=False)
    bound = bind_low_noise_share_schedule(_cfg(timestep_type="shift", low_noise_share_schedule="20:2:60"),
                                          _sd(scheduler), _runtime())
    over, _ = bound.for_epoch(2)
    u_min, u_max = float(scheduler.sigma_min), float(scheduler.sigma_max)
    assert low_noise_share_of_shift(over["shift_override"], u_min, u_max) == pytest.approx(0.60)


@pytest.mark.parametrize("overrides, match", [
    (dict(low_noise_share=0.5), "also set"),
    (dict(timestep_type="sigmoid"), "timestep_type"),
    (dict(timestep_focus_prob=0.5), "timestep_focus"),
    (dict(content_or_style="content"), "content_or_style"),
    (dict(first_timestep_chance=0.1), "first_timestep_chance"),
])
def test_bind_fails_closed(overrides, match):
    with pytest.raises(ValueError, match=match):
        bind_low_noise_share_schedule(_cfg(**overrides), _sd(), _runtime())


def test_refresh_needs_step_scale():
    with pytest.raises(ValueError, match="per-step LR scale"):
        bind_low_noise_share_schedule(_cfg(), _sd(), _runtime(ok=False))
    # no refresh epochs: any optimizer is fine
    assert bind_low_noise_share_schedule(_cfg(low_noise_share_schedule="11:7:40"), _sd(), _runtime(ok=False))


def test_shift_type_inherits_low_noise_share_checks():
    dynamic = CustomFlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=True)
    with pytest.raises(ValueError, match="dynamic"):
        bind_low_noise_share_schedule(_cfg(timestep_type="shift", low_noise_share_schedule="30"), _sd(dynamic),
                                      _runtime())


# ---------------------------------------------------------------- refresh epochs reach the optimizer

def _optimizer_classes():
    from toolkit.optimizers.muon import Muon
    from toolkit.optimizers.rose import Rose
    return [torch.optim.AdamW, Rose, Muon]   # MOSS configs: rose / adamw; Fizgig's preset: Muon


@pytest.mark.parametrize("optimizer_cls", _optimizer_classes())
def test_refresh_epoch_halves_the_real_optimizer_lr(optimizer_cls):
    from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess
    from toolkit.optimizer_runtime import OptimizerRuntimeAdapter

    param = torch.nn.Parameter(torch.tensor([1.0, -1.0]))
    optimizer = optimizer_cls([{"params": [param], "lr": 0.01}], lr=0.01, weight_decay=0.0)
    runtime = OptimizerRuntimeAdapter.inspect(optimizer)
    bound = bind_low_noise_share_schedule(_cfg(), _sd(), runtime)
    trainer = SimpleNamespace(
        optimizer=optimizer, optimizer_runtime=runtime, isolation_config=None,
        train_config=TrainConfig(), sd=SimpleNamespace(), category_stop=None, modality_router=None,
        additional_logs={}, _remember_routing_active_params=lambda _: None,
        _low_noise_schedule=bound, _low_noise_lr_scale=1.0,
    )
    _, trainer._low_noise_lr_scale = bound.for_epoch(7)      # epoch 8: full LR, no window needed
    assert not BaseSDTrainProcess._open_optimizer_runtime_window(trainer, phase="step")
    _, trainer._low_noise_lr_scale = bound.for_epoch(10)     # epoch 11: refresh
    assert BaseSDTrainProcess._open_optimizer_runtime_window(trainer, phase="step")
    try:
        assert optimizer.param_groups[0]["lr"] == pytest.approx(0.005)
    finally:
        runtime.end_window(optimizer)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.01)
    assert trainer.additional_logs["low_noise_schedule/lr_scale"] == 0.5


def test_unreachable_share_fails_at_bind_not_mid_run():
    cfg = _cfg(low_noise_share_schedule="11:7:95", timestep_uniform_frac=0.2)
    with pytest.raises(ValueError, match="out of reach"):
        bind_low_noise_share_schedule(cfg, _sd(), _runtime())


# ---------------------------------------------------------------- pinned values and edge cases

def test_share_of_logit_loc_is_pinned():
    # guards the snapped-grid index j = ceil(total * 0.5) - 1: the Monte-Carlo check above is too loose to see it
    assert low_noise_share_of_logit_loc(-1.09) == pytest.approx(0.11107306378546539, abs=1e-9)
    assert low_noise_share_of_logit_loc(-1.09, total=500) == pytest.approx(0.11032690370625077, abs=1e-9)


def test_flat_schedule_refresh_never_halves_lr():
    s = parse_share_schedule("11:2:11:4:3")
    assert all(s.at(e) == (pytest.approx(0.11), False) for e in range(1, 16))


def test_bind_log_uses_the_scheduler_grid(monkeypatch):
    import toolkit.low_noise_schedule as lns
    lines = []
    monkeypatch.setattr(lns, "print_acc", lambda msg: lines.append(msg))
    sched = CustomFlowMatchEulerDiscreteScheduler(num_train_timesteps=500, shift=1.0, use_dynamic_shifting=False)
    cfg = _cfg(timestep_logit_loc=-1.09)
    bind_low_noise_share_schedule(cfg, _sd(sched), _runtime())
    expected = low_noise_share_of_logit_loc(-1.09, total=500)
    assert f"gives {expected:.1%}" in lines[-1]
