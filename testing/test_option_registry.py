"""Keep toolkit/option_registry.json honest against the config classes.

Fails when a registry entry names an option the code no longer reads, or when a
registry default (or a context-dependent effective default) differs from what the
config class actually produces. The UI option guide is generated from the same
file, so a pass here means the guide's defaults are the code's defaults.

To see which keys in your own configs have no entry yet, run
scripts/option_registry_coverage.py <config folder>.
"""
import importlib
import inspect
import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
REGISTRY_PATH = REPO / "toolkit" / "option_registry.json"
STATUSES = {"recommended", "measured", "experimental", "standard"}
REQUIRED = ("path", "group", "owner", "attr", "type", "default", "models", "origin",
            "what", "when", "conflicts", "status", "evidence")


def _load():
    with open(REGISTRY_PATH, encoding="utf-8") as f:
        return json.load(f)


REGISTRY = _load()
OPTIONS = REGISTRY["options"]


@pytest.fixture(autouse=True)
def _no_mps(monkeypatch):
    # ModelConfig turns qfloat8 into convrot8 on Apple GPUs; the registry records the CUDA default
    import torch
    # Import the toolkit (and with it torch._dynamo) before patching: dynamo's
    # device registry reads is_available.__wrapped__ when it first initialises,
    # and a plain lambda has none, so a cold import under the patch fails.
    import toolkit.config_modules  # noqa: F401
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)


def _owner_class(owner: str):
    module, _, name = owner.partition(":")
    return getattr(importlib.import_module(module), name)


def _construct(owner: str, kwargs: dict):
    cls = _owner_class(owner)
    kwargs = dict(kwargs)
    if owner.endswith(":ModelConfig"):
        kwargs.setdefault("name_or_path", "registry-test")
    elif owner.endswith(":DatasetConfig"):
        kwargs.setdefault("folder_path", "registry-test")
    elif owner.endswith(":IsolationConfig"):
        # active presets need at least one subject; its values don't touch defaults
        if kwargs.get("preset", "off") != "off":
            kwargs.setdefault("subjects", [
                {"folder_path": "registry-test", "trigger": "sbj", "class_name": "woman"}])
        return cls(kwargs)
    return cls(**kwargs)


def _ids(options):
    return [o["path"] for o in options]


def test_schema():
    group_ids = {g["id"] for g in REGISTRY["groups"]}
    assert set(REGISTRY["statuses"]) == STATUSES
    paths = [o["path"] for o in OPTIONS]
    assert len(paths) == len(set(paths)), "duplicate registry paths"
    for o in OPTIONS:
        missing = [k for k in REQUIRED if k not in o]
        assert not missing, f"{o.get('path')}: missing {missing}"
        assert o["group"] in group_ids, f"{o['path']}: unknown group {o['group']!r}"
        assert o["status"] in STATUSES, f"{o['path']}: unknown status {o['status']!r}"
        assert o["origin"] in ("fork", "upstream"), o["path"]
        assert isinstance(o["models"], list) and o["models"], o["path"]
        for c in o["conflicts"]:
            assert "path" in c or "note" in c, f"{o['path']}: empty conflict"
            if "path" in c:
                assert c["path"] in paths, f"{o['path']}: conflict names unknown option {c['path']!r}"
        kinds = {e.get("kind") for e in o["evidence"]}
        if o["status"] == "measured":
            assert "measurement" in kinds, f"{o['path']}: 'measured' needs a measurement in its evidence"
        if o["status"] == "recommended":
            assert kinds & {"commit", "test", "measurement"}, (
                f"{o['path']}: 'recommended' needs a commit, test or measurement in its evidence")
        for e in o["evidence"]:
            assert e.get("kind") in ("commit", "test", "doc", "code", "measurement"), o["path"]
            if e["kind"] in ("test", "doc"):
                assert (REPO / e["ref"]).exists(), f"{o['path']}: evidence {e['ref']!r} not in repo"


def test_no_local_paths_in_registry():
    text = REGISTRY_PATH.read_text(encoding="utf-8")
    assert not re.search(r"[A-Za-z]:[\\/]", text), "registry holds a local drive path"


@pytest.mark.parametrize("option", OPTIONS, ids=_ids(OPTIONS))
def test_option_exists_and_default_matches(option):
    cls = _owner_class(option["owner"])
    key = option["path"].split(".")[-1]
    source = inspect.getsource(cls)
    assert re.search(rf"['\"]{re.escape(key)}['\"]", source), (
        f"{option['path']}: {option['owner']} no longer reads the key {key!r}")
    obj = _construct(option["owner"], {})
    assert hasattr(obj, option["attr"]), f"{option['path']}: no attribute {option['attr']!r}"
    actual = getattr(obj, option["attr"])
    assert actual == option["default"], (
        f"{option['path']}: registry default {option['default']!r}, code default {actual!r}")


EFFECTIVE = [(o, e) for o in OPTIONS for e in o.get("effective_defaults", [])]


@pytest.mark.parametrize("option,case", EFFECTIVE,
                         ids=[f"{o['path']}|{json.dumps(e['when'], sort_keys=True)}" for o, e in EFFECTIVE])
def test_effective_defaults(option, case):
    obj = _construct(option["owner"], case["when"])
    actual = getattr(obj, option["attr"])
    assert actual == case["value"], (
        f"{option['path']} with {case['when']}: registry says {case['value']!r}, code gives {actual!r}")
