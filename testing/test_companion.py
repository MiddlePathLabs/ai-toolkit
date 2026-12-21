"""CPU tests for the second-GPU companion: config derivation, the preview
offload queue, and the share protocol additions (join gating, render-time
accounting, shrunken render rounds)."""

import json
import os
import time

import pytest
import torch

from toolkit.config_modules import ModelConfig
from toolkit.companion import (
    CompanionConfig,
    build_companion_config,
    lead_share_block,
    queue_dir,
    reset_companion_dir,
    share_dir,
)
from toolkit.preview_queue import MAX_BACKLOG, PreviewQueue, plan_path, snapshot_state_dict
from toolkit.training_share import READY_FILE, ShareState


def _job_config(tmp_path):
    return {
        "job": "extension",
        "config": {
            "name": "my_lora",
            "process": [{
                "type": "ui_trainer",
                "training_folder": str(tmp_path / "output"),
                "sqlite_db_path": "aitk_db.db",
                "device": "cuda",
                "companion": {"mode": "helper_previews", "gpu": "1"},
                "network": {"type": "lora", "linear": 16},
                "save": {"save_every": 250, "push_to_hub": True},
                "train": {"steps": 2000, "batch_size": 1},
                "sample": {"sample_every": 250, "prompts": ["a"]},
                "model": {"name_or_path": "x", "compile": True, "block_compile": True,
                          "block_compile_with_checkpointing": True},
                "logging": {"use_wandb": True},
            }],
        },
        "meta": {},
    }


# ------------------------------------------------------------------ config


def test_companion_config_validates():
    assert not CompanionConfig().enabled
    assert not CompanionConfig(mode="off", gpu="").enabled
    cfg = CompanionConfig(mode="previews", gpu=1)
    assert cfg.enabled and cfg.renders and not cfg.trains and cfg.gpu == "1"
    assert CompanionConfig(mode="helper_previews", gpu="1").trains
    with pytest.raises(ValueError):
        CompanionConfig(mode="previews")              # no gpu
    with pytest.raises(ValueError):
        CompanionConfig(mode="bogus", gpu="1")
    with pytest.raises(ValueError):
        CompanionConfig(mode="helper", gpu="0,1")
    with pytest.raises(ValueError):
        CompanionConfig(mode="helper", gpu="1", frac=1.0)


def test_build_companion_config_helper_previews(tmp_path):
    raw = _job_config(tmp_path)
    lead_root = str(tmp_path / "output" / "my_lora")
    cfg = CompanionConfig(**raw["config"]["process"][0]["companion"])
    out = build_companion_config(raw, cfg, lead_root, lead_pid=1234)
    p = out["config"]["process"][0]
    # the lead's config is untouched
    assert raw["config"]["process"][0]["companion"]["mode"] == "helper_previews"
    assert out["config"]["name"] == "companion"
    assert p["type"] == "diffusion_trainer"
    assert p["training_folder"] == os.path.join(lead_root, ".companion")
    assert "companion" not in p and "sqlite_db_path" not in p
    assert p["companion_worker"]["mode"] == "helper_previews"
    assert p["companion_worker"]["samples_dir"] == os.path.join(lead_root, "samples")
    assert p["companion_worker"]["queue_dir"] == queue_dir(lead_root)
    assert p["companion_worker"]["lead_pid"] == 1234
    assert p["share"]["role"] == "helper" and p["share"]["adaptive"] is True
    assert p["share"]["dir"] == share_dir(lead_root)
    assert p["save"]["save_every"] == 0 and p["save"]["push_to_hub"] is False
    assert p["sample"]["sample_every"] == 0
    assert p["train"]["skip_first_sample"] is True
    assert p["train"]["disable_sampling"] is False       # renders: keeps the prompt cache
    assert p["model"]["compile"] is False and p["model"]["block_compile"] is False
    # ModelConfig rejects the checkpointing key without the other two
    ModelConfig(**p["model"])
    assert p["logging"]["use_wandb"] is False
    # the network, datasets and sample prompts are shared verbatim
    assert p["network"] == raw["config"]["process"][0]["network"]
    assert p["sample"]["prompts"] == ["a"]


def test_build_companion_config_helper_only_disables_sampling(tmp_path):
    raw = _job_config(tmp_path)
    cfg = CompanionConfig(mode="helper", gpu="1")
    p = build_companion_config(raw, cfg, str(tmp_path / "x"), 1)["config"]["process"][0]
    assert p["train"]["disable_sampling"] is True
    assert p["share"]["role"] == "helper"


def test_build_companion_config_previews_has_no_share(tmp_path):
    raw = _job_config(tmp_path)
    raw["config"]["process"][0]["share"] = {"enabled": True, "role": "lead", "dir": "x"}
    cfg = CompanionConfig(mode="previews", gpu="1")
    p = build_companion_config(raw, cfg, str(tmp_path / "x"), 1)["config"]["process"][0]
    assert "share" not in p


def _preview_model(tmp_path, model, **companion):
    raw = _job_config(tmp_path)
    raw["config"]["process"][0]["model"] = model
    cfg = CompanionConfig(mode="previews", gpu="1", **companion)
    out = build_companion_config(raw, cfg, str(tmp_path / "x"), 1)["config"]["process"][0]["model"]
    return raw["config"]["process"][0]["model"], out


@pytest.mark.parametrize("te", [None, True, False])
def test_preview_qtype_quantizes_only_the_companion_transformer(tmp_path, te):
    model = {"name_or_path": "x", "arch": "krea2", "quantize": False, "qtype": "qfloat8", "qtype_te": "qfloat8"}
    if te is not None:
        model["quantize_te"] = te
    lead, out = _preview_model(tmp_path, dict(model), preview_qtype="convrot8")
    assert lead == model                                  # the lead still trains unquantized
    mc = ModelConfig(**out)
    assert mc.quantize is True and mc.qtype == "convrot8"
    assert mc.quantize_te is ModelConfig(**model).quantize_te and mc.qtype_te == "qfloat8"


@pytest.mark.parametrize("unset", [{}, {"preview_qtype": None}, {"preview_qtype": ""}])
def test_without_preview_qtype_the_companion_keeps_the_lead_quantization(tmp_path, unset):
    _, out = _preview_model(tmp_path, {"name_or_path": "x", "quantize": False, "qtype": "qfloat8"}, **unset)
    assert out["quantize"] is False and out["qtype"] == "qfloat8" and "quantize_te" not in out


def test_preview_qtype_drops_convrot8_extras_it_cannot_use(tmp_path):
    model = {"name_or_path": "x", "arch": "krea2", "quantize": True, "qtype": "convrot8",
             "convrot8_backend": "comfy_kitchen", "convrot8_backend_strict": True,
             "convrot8_backward": "w8a8"}
    _, out = _preview_model(tmp_path, dict(model), preview_qtype="uint4")
    assert not [k for k in out if k.startswith("convrot8_")]
    _, out = _preview_model(tmp_path, dict(model), preview_qtype="convrot8")
    assert out["convrot8_backend"] == "comfy_kitchen" and "convrot8_backward" not in out


@pytest.mark.parametrize("mode", ["helper", "helper_previews"])
def test_preview_qtype_is_rejected_when_the_companion_trains(mode):
    with pytest.raises(ValueError, match="preview_qtype"):
        CompanionConfig(mode=mode, gpu="1", preview_qtype="convrot8")


def test_lead_share_block_waits_for_join(tmp_path):
    block = lead_share_block(CompanionConfig(mode="helper", gpu="1", frac=0.45), str(tmp_path))
    assert block["role"] == "lead" and block["wait_for_join"] and block["adaptive"]
    assert block["frac"] == 0.45 and block["dir"] == share_dir(str(tmp_path))


def test_reset_companion_dir_keeps_previous_log(tmp_path):
    root = reset_companion_dir(str(tmp_path))
    with open(os.path.join(root, "log.txt"), "w") as f:
        f.write("old run")
    os.makedirs(os.path.join(root, "share", "round_000001"))
    root = reset_companion_dir(str(tmp_path))
    assert not os.path.exists(os.path.join(root, "share"))
    assert open(os.path.join(root, "log_prev.txt")).read() == "old run"


# ------------------------------------------------------------- preview queue


def _plan(samples_dir, ts, step):
    path = plan_path(samples_dir, ts, step)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"timestamp": ts, "trainingStep": step, "samples": []}, f)
    return path


def test_queue_roundtrip(tmp_path):
    q = PreviewQueue(str(tmp_path / "q"), log=lambda m: None)
    q.reset()
    net = torch.nn.Linear(3, 3)
    q.enqueue(10, False, 111, snapshot_state_dict(net))
    assert q.flush_writes() == []
    assert q.pending_count() == 1
    renderer = PreviewQueue(str(tmp_path / "q"), log=lambda m: None)
    job, sd = renderer.take_next()
    assert job["step"] == 10 and job["timestamp"] == 111 and not job["is_first"]
    assert torch.equal(sd["weight"], net.weight.detach())
    renderer.finish(job)
    assert q.pending_count() == 0
    assert renderer.take_next() is None


def test_snapshot_is_a_copy():
    net = torch.nn.Linear(2, 2)
    sd = snapshot_state_dict(net)
    with torch.no_grad():
        net.weight.add_(1.0)
    assert not torch.equal(sd["weight"], net.weight.detach())


def test_queue_drops_oldest_beyond_backlog_with_their_plans(tmp_path):
    samples = str(tmp_path / "samples")
    q = PreviewQueue(str(tmp_path / "q"), log=lambda m: None)
    q.reset()
    sd = snapshot_state_dict(torch.nn.Linear(2, 2))
    plans = []
    n = MAX_BACKLOG + 2
    for i in range(n):
        plans.append(_plan(samples, 1000 + i, i * 10))
        q.enqueue(i * 10, False, 1000 + i, sd, final=(i == 0))
    q.flush_writes()
    job, _ = q.take_next(samples)
    # the final round is never dropped; the oldest non-final ones are
    assert job["step"] == 0 and job["final"]
    remaining = q.pending_count()
    assert remaining == MAX_BACKLOG
    assert os.path.exists(plans[0])
    assert not os.path.exists(plans[1]) and not os.path.exists(plans[2])
    assert os.path.exists(plans[-1])


def test_reset_clears_stale_jobs_and_plans(tmp_path):
    samples = str(tmp_path / "samples")
    q = PreviewQueue(str(tmp_path / "q"), log=lambda m: None)
    q.reset()
    plan = _plan(samples, 5, 50)
    q.enqueue(50, False, 5, snapshot_state_dict(torch.nn.Linear(2, 2)))
    q.flush_writes()
    PreviewQueue(str(tmp_path / "q"), log=lambda m: None).reset(samples)
    assert q.pending_count() == 0 and not os.path.exists(plan)


def test_wait_drained_and_failure(tmp_path):
    q = PreviewQueue(str(tmp_path / "q"), log=lambda m: None)
    q.reset()
    assert q.wait_drained(1.0, alive=lambda: True)
    q.enqueue(1, False, 1, snapshot_state_dict(torch.nn.Linear(2, 2)))
    # a dead renderer returns immediately
    assert not q.wait_drained(30.0, alive=lambda: False)
    # a failed renderer too
    PreviewQueue(str(tmp_path / "q")).set_status("failed", reason="oom")
    assert q.renderer_failed() == "oom"
    t0 = time.time()
    assert not q.wait_drained(30.0, alive=lambda: True)
    assert time.time() - t0 < 5


def test_stop_request(tmp_path):
    q = PreviewQueue(str(tmp_path / "q"))
    q.reset()
    assert not q.stop_requested()
    q.request_stop()
    assert q.stop_requested()


# ----------------------------------------- offloaded render vs local render


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_up = torch.nn.Parameter(torch.zeros(2))  # zero-init, like a fresh LoRA


def _render_host(root, raw_flags, ema):
    from types import SimpleNamespace

    from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess
    from toolkit.config_modules import SampleConfig
    from toolkit.ema import ExponentialMovingAverage

    host = object.__new__(BaseSDTrainProcess)
    host.accelerator = SimpleNamespace(is_main_process=True)
    host.save_root, host.device_torch = str(root), torch.device("cpu")
    host.sample_config = SampleConfig(
        samples=[{"prompt": f"p{i}", "raw_weights": raw} for i, raw in enumerate(raw_flags)],
        seed=7, sample_steps=8,
    )
    host.first_sample_config = host.sample_config
    host.adapter_config = host.adapter = host.embedding = host.trigger_word = None
    host.isolation_config = host.training_maps = host.logger = None
    host._sample_folder_override = host._sample_timestamp_override = None
    host._preview_queue, host._preview_offload_failed, host._sampling_final = None, False, False
    host._companion_worker = SimpleNamespace(samples_dir=os.path.join(str(root), "samples"))
    host.network = _Net()
    host.ema = ExponentialMovingAverage([host.network.lora_up], decay=0.99) if ema else None
    host.rendered = {}

    def generate_images(configs, sampler=None):
        for config in configs:
            host.rendered[os.path.basename(config.output_path)] = host.network.lora_up[0].item()

    host.sd = SimpleNamespace(generate_images=generate_images)
    return host


def _train_to(host, raw, shadow):
    with torch.no_grad():
        host.network.lora_up.fill_(raw)
        if host.ema is not None:
            host.ema.shadow_params[0].fill_(shadow)


@pytest.mark.parametrize("ema", [True, False])
@pytest.mark.parametrize("is_first", [False, True])
@pytest.mark.parametrize("raw_flags", [[False, False], [True, True], [False, True, False]])
def test_offloaded_round_renders_the_weights_a_local_round_would(tmp_path, raw_flags, is_first, ema):
    lead = _render_host(tmp_path, raw_flags, ema)
    renderer = _render_host(tmp_path, raw_flags, ema)
    assert lead._preview_offload_supported() == (True, "")
    lead._preview_queue = PreviewQueue(str(tmp_path / "q"), log=lambda m: None)
    lead._preview_queue.reset()
    own_ema = renderer.ema

    # two rounds: the second must not see anything left over from the first
    for step, raw, shadow in ((100, 5.0, 3.0), (200, 9.0, 7.0)):
        _train_to(lead, raw, shadow)
        assert lead._enqueue_preview(step, is_first)
        assert lead._preview_queue.flush_writes() == []
        assert lead.network.lora_up[0].item() == raw  # training weights are back

        queue = PreviewQueue(str(tmp_path / "q"), log=lambda m: None)
        job, state = queue.take_next()
        assert (job["_raw_state"] is not None) == (ema and any(raw_flags))
        renderer.rendered = {}
        assert renderer._render_preview_job(queue, job, state)
        assert renderer.ema is own_ema
        assert queue.pending_count() == 0

        lead._sample_timestamp_override = job["timestamp"]
        lead.rendered = {}
        lead._sample_with_state(step=step, is_first=is_first)
        lead._sample_timestamp_override = None
        # same filenames (the lead's plan) and the same weights behind each
        assert renderer.rendered == lead.rendered
        by_prefix = {name.startswith("RAW_"): value for name, value in renderer.rendered.items()}
        expected = {f: (raw if f else shadow) for f in set(raw_flags)} if ema else {False: raw}
        assert by_prefix == expected
        with open(plan_path(str(tmp_path / "samples"), job["timestamp"], step)) as f:
            assert {s["filename"] for s in json.load(f)["samples"]} == set(renderer.rendered)


def test_renderer_keeps_its_ema_when_a_render_fails(tmp_path):
    lead, renderer = (_render_host(tmp_path, [False, True], True) for _ in range(2))
    queue = lead._preview_queue = PreviewQueue(str(tmp_path / "q"), log=lambda m: None)
    queue.reset()
    lead._enqueue_preview(1, False)
    queue.flush_writes()

    def fail(configs, sampler=None):
        raise ValueError("bad prompt")

    renderer.sd.generate_images = fail
    own_ema = renderer.ema
    assert renderer._render_preview_job(queue, *queue.take_next())
    assert renderer.ema is own_ema


# --------------------------------------------------------------- share bits


def _keys(n):
    return [f"/data/ds/img_{i:03d}.jpg" for i in range(n)]


def _pair(tmp_path, **lead_kw):
    keys = _keys(10)
    lead = ShareState("lead", str(tmp_path / "share"), 0.4, 42, "l", log=lambda m: None,
                      adaptive=True, catch_up=True, **lead_kw)
    helper = ShareState("helper", str(tmp_path / "share"), 0.4, 42, "l", log=lambda m: None,
                        adaptive=True, catch_up=True)
    torch.manual_seed(1)
    lead.bind(torch.nn.Linear(4, 4))
    torch.manual_seed(2)
    helper.bind(torch.nn.Linear(4, 4))
    lead.set_keys(keys)
    helper.set_keys(keys)
    return lead, helper


def test_wait_for_join_trains_solo_without_waiting(tmp_path):
    lead, _ = _pair(tmp_path, wait_for_join=True)
    lead.timeout_s = 9999.0
    lead.hook_begin()
    t0 = time.time()
    for _ in range(3):
        for _ in range(lead.my_target_steps(lead.round_no)):
            lead.hook_end_of_step(0, False, False, False)
    assert time.time() - t0 < 2.0           # never sat out a deadline
    assert lead.round_no == 4
    assert lead._consecutive_missed == 0    # loading is not a miss streak
    assert not lead.helper_joined()
    # the helper announcing itself flips the lead to waiting on deltas
    with open(os.path.join(str(tmp_path / "share"), READY_FILE), "w") as f:
        f.write("{}")
    assert lead.helper_joined()


def test_helper_writes_ready_marker_and_lead_without_join_unaffected(tmp_path):
    lead, helper = _pair(tmp_path)
    assert lead.helper_joined()             # no wait_for_join: always joined
    lead.hook_begin()
    helper.hook_begin()
    assert os.path.exists(os.path.join(str(tmp_path / "share"), READY_FILE))


def test_exclude_time_moves_round_start_and_reports_render_s(tmp_path):
    from toolkit.training_share import _load_meta, DELTA_FILE, round_dir

    lead, helper = _pair(tmp_path)
    lead.hook_begin()
    helper.hook_begin()
    t0 = helper._round_t0
    helper.exclude_time(42.0)
    assert helper._round_t0 == pytest.approx(t0 + 42.0)
    for _ in range(helper.my_target_steps(helper.round_no)):
        helper.hook_end_of_step(0, False, False, False)
    meta = _load_meta(os.path.join(round_dir(str(tmp_path / "share"), 1), DELTA_FILE))
    assert float(meta["render_s"]) == pytest.approx(42.0)
    # the delta's seconds exclude the render time
    assert float(meta["seconds"]) < 5.0


def test_render_round_frac_shrinks_helper_share():
    s = ShareState("lead", "unused", 0.5, 42, "l", log=lambda m: None, adaptive=True)
    s.set_keys(_keys(20))
    assert s.render_round_frac() is None    # nothing measured yet
    s._t_lead, s._t_helper, s._render_s_est = 2.0, 2.0, 10.0
    # n = (20*2 - 10) / 4 = 7.5 -> frac 0.375
    assert s.render_round_frac() == pytest.approx(0.375)
    # a render longer than the whole round leaves the helper one item
    s._render_s_est = 1000.0
    assert s.render_round_frac() == pytest.approx(1 / 20)
    # never larger than the regular share
    s._render_s_est = 0.001
    assert s.render_round_frac() <= 0.5


def test_sample_round_uses_shrunken_frac_then_restores(tmp_path):
    from safetensors.torch import save_file
    from toolkit.training_share import DELTA_FILE, round_dir

    lead, _ = _pair(tmp_path)
    lead.helper_renders = True
    lead._t_lead, lead._t_helper, lead._render_s_est = 2.0, 2.0, 8.0
    lead.hook_begin()

    def deliver(r, render_s=0.0):
        save_file({k: torch.zeros_like(v) for k, v in lead._start_sd.items()},
                  os.path.join(round_dir(str(tmp_path / "share"), r), DELTA_FILE),
                  metadata={"round": str(r), "steps": "4", "seconds": "8", "render_s": str(render_s)})

    deliver(1)
    regular = lead.frac
    time.sleep(0.05)  # a measurable lead round time
    # round 1 closes on a sample step: round 2 gets the shrunken share
    lead.hook_end_of_step(0, False, True, False)
    job2 = json.load(open(os.path.join(round_dir(str(tmp_path / "share"), 2), "job.json")))
    assert job2["frac"] < regular
    assert lead.frac == job2["frac"]
    deliver(2, render_s=9.0)
    time.sleep(0.05)
    for _ in range(lead.my_target_steps(2)):
        lead.hook_end_of_step(0, False, False, False)
    job3 = json.load(open(os.path.join(round_dir(str(tmp_path / "share"), 3), "job.json")))
    # round 3 is back on the regular (adaptive) split, not the shrunken one
    assert job3["frac"] > job2["frac"]
    assert lead._render_s_est == pytest.approx(9.0)


# ---------------------------------------------------------------- admission


def _krea_raw():
    from pathlib import Path
    import yaml

    fixture = Path(__file__).parent / "fixtures" / "admission" / "accepted_krea_lora.yaml"
    return yaml.safe_load(fixture.read_text(encoding="utf-8"))


def _companion_errors(raw):
    from toolkit.admission import RULE_COMPANION, collect_admission_diagnostics

    result = collect_admission_diagnostics(raw, source="fixture")
    return [d for d in result["diagnostics"] if d["rule_id"] == RULE_COMPANION and d["severity"] == "error"]


def _proc(raw):
    procs = raw["config"]["process"] if "config" in raw else raw["process"]
    return procs[0]


@pytest.mark.parametrize("mode", ["helper", "previews", "helper_previews"])
def test_admission_accepts_companion_on_a_lora_recipe(mode):
    raw = _krea_raw()
    p = _proc(raw)
    p["companion"] = {"mode": mode, "gpu": "1"}
    p.setdefault("train", {})["batch_size"] = 1
    p["train"]["gradient_accumulation"] = 1
    p["train"]["gradient_accumulation_steps"] = 1
    p["train"].setdefault("ema_config", {})["use_ema"] = False
    assert _companion_errors(raw) == []


def test_admission_rejects_helper_with_batching_and_ema():
    raw = _krea_raw()
    p = _proc(raw)
    p["companion"] = {"mode": "helper", "gpu": "1"}
    p.setdefault("train", {})["batch_size"] = 2
    p["train"].setdefault("ema_config", {})["use_ema"] = True
    reasons = " ".join(d["reason"] for d in _companion_errors(raw))
    assert "batch_size" in reasons and "EMA" in reasons


def test_admission_rejects_previews_without_network_and_missing_gpu():
    raw = _krea_raw()
    p = _proc(raw)
    p.pop("network", None)
    p["companion"] = {"mode": "previews", "gpu": ""}
    reasons = " ".join(d["reason"] for d in _companion_errors(raw))
    assert "no network" in reasons and "one GPU index" in reasons


@pytest.mark.parametrize("mode,ok", [("previews", True), ("helper", False), ("helper_previews", False)])
def test_admission_allows_preview_qtype_only_for_previews(mode, ok):
    raw = _krea_raw()
    _proc(raw)["companion"] = {"mode": mode, "gpu": "1", "preview_qtype": "convrot8"}
    hits = [d for d in _companion_errors(raw) if "own quantization" in d["reason"]]
    assert (not hits) is ok


def test_admission_previews_allows_ema():
    raw = _krea_raw()
    p = _proc(raw)
    p["companion"] = {"mode": "previews", "gpu": "1"}
    p.setdefault("train", {}).setdefault("ema_config", {})["use_ema"] = True
    p["train"]["batch_size"] = 4
    assert _companion_errors(raw) == []


def test_companion_text_encoder_fit_guard():
    from toolkit.companion import CompanionConfig, check_companion_text_encoder_fit

    cfg = CompanionConfig(mode="previews", gpu="1")
    gib32 = lambda gpu: 32607  # RTX 5090
    gib96 = lambda gpu: 97887

    # cache off on H3 with a 32 GB companion: fail fast with the fix named
    with pytest.raises(ValueError, match="cache_text_embeddings"):
        check_companion_text_encoder_fit(cfg, "minimax_h3", False, False, total_mib_fn=gib32)
    # cached embeddings: the companion defers the text encoder
    check_companion_text_encoder_fit(cfg, "minimax_h3", True, False, total_mib_fn=gib32)
    # a card big enough to hold both
    check_companion_text_encoder_fit(cfg, "minimax_h3", False, False, total_mib_fn=gib96)
    # unknown memory never blocks a run
    check_companion_text_encoder_fit(cfg, "minimax_h3", False, False, total_mib_fn=lambda g: None)
    # archs without a known requirement, and companion off
    check_companion_text_encoder_fit(cfg, "flux", False, False, total_mib_fn=gib32)
    check_companion_text_encoder_fit(CompanionConfig(mode="off"), "minimax_h3", False, False,
                                     total_mib_fn=gib32)
    check_companion_text_encoder_fit(None, "minimax_h3", False, False, total_mib_fn=gib32)
    # a trained text encoder always loads, cached embeddings or not
    for cached in (False, True):
        with pytest.raises(ValueError, match="train_text_encoder"):
            check_companion_text_encoder_fit(cfg, "minimax_h3", cached, True, total_mib_fn=gib32)


def test_text_encoder_deferred_matches_trainer_condition():
    from toolkit.companion import text_encoder_deferred

    assert text_encoder_deferred(True, False)
    assert not text_encoder_deferred(True, True)
    assert not text_encoder_deferred(False, False)
    assert not text_encoder_deferred(False, True)
