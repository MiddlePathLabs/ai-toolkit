from types import SimpleNamespace

import pytest

from toolkit.preview_queue import PreviewQueue


@pytest.fixture
def relay(tmp_path, monkeypatch):
    import importlib

    mod = importlib.import_module("jobs.process.BaseSDTrainProcess")

    logs = []
    monkeypatch.setattr(mod, "print_event", lambda m: logs.append(m))
    q = PreviewQueue(str(tmp_path / "q"), log=lambda m: None)
    host = SimpleNamespace(_preview_queue=q, _preview_offload_failed=False, _relayed_preview=None)
    return (lambda: mod.BaseSDTrainProcess._relay_preview_status(host)), q, host, logs


def test_render_summary():
    from jobs.process.BaseSDTrainProcess import _render_summary

    assert _render_summary(56.0, 8) == "rendered 8 images in 56s (7.0 s/image)"
    assert _render_summary(56.0, 0) == "rendered in 56s"


def test_lead_echoes_companion_render_start_and_finish_once(relay):
    tick, q, host, logs = relay
    tick()  # no status yet
    q.set_status("ready")  # renderer up, nothing rendered: nothing to report
    tick()
    assert logs == []
    q.set_status("rendering", step=196, started=0.0)
    tick()
    tick()
    assert logs == ["[previews] step 196: companion GPU started rendering"]
    q.set_status("ready", done_step=196, seconds=56.0, images=8)
    tick()
    tick()
    assert logs[-1] == "[previews] step 196: companion GPU rendered 8 images in 56s (7.0 s/image)"
    assert len(logs) == 2
    # an older renderer without timings still reports completion
    q.set_status("ready", done_step=392)
    tick()
    assert logs[-1] == "[previews] step 392: companion GPU finished rendering"


def test_relay_silent_after_offload_failed(relay):
    tick, q, host, logs = relay
    host._preview_offload_failed = True
    q.set_status("rendering", step=196)
    tick()
    assert logs == []


def test_print_event_timestamps_and_never_lands_on_a_live_bar(capsys):
    import re

    from tqdm import tqdm

    from toolkit.print import print_event

    print_event("[share] no bar")
    out = capsys.readouterr().out
    assert re.fullmatch(r"\d\d:\d\d:\d\d \[share\] no bar\n", out)

    bar = tqdm(total=10, file=__import__("sys").stderr)
    try:
        bar.update(3)
        print_event("[share] round 18: waiting for the helper's delta")
    finally:
        bar.close()
    out = capsys.readouterr().out
    # its own line: starts at column 0 with the time, ends with a newline
    assert re.search(r"(^|\n)\d\d:\d\d:\d\d \[share\] round 18: waiting for the helper's delta\n", out)
