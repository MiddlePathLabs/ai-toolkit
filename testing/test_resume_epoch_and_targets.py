"""Two resume fixes: the epoch counter after a save at the end of a pass, and model-injected
network_kwargs.target_lin_modules in raw states saved before the network_kwargs copy fix."""
from types import SimpleNamespace

from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess


def _loader(cursor, n=3):
    return {"sampler": {"schema": 1, "epoch": 0, "cursor": cursor, "indices": list(range(n))}}


# ---------------------------------------------------------------- epoch counter

def test_pass_complete_only_at_end_of_pass():
    done = BaseSDTrainProcess._saved_pass_complete
    assert done(_loader(3))
    assert not done(_loader(2))
    assert not done(_loader(0))
    assert not done({"sampler": None})
    assert not done({"sampler": {"cursor": 0, "indices": None}})


def test_pass_complete_for_one_item_dataset():
    done = BaseSDTrainProcess._saved_pass_complete
    assert done(_loader(1, n=1))
    assert not done(_loader(0, n=1))
    assert not done(_loader(0, n=0))
    assert not done({"sampler": {"cursor": 0, "indices": []}})
    assert not done(None)


# ---------------------------------------------------------------- leaked target_lin_modules

def _cfg(network_kwargs=None):
    network = {"type": "lora", "linear": 32}
    if network_kwargs is not None:
        network["network_kwargs"] = network_kwargs
    return {"network": network, "train": {"lr": 1e-4}}


def _matches(snapshot, current):
    trainer = SimpleNamespace(
        _resume_state={"recipe_config_snapshot": snapshot},
        config=current,
        _apply_resume_recipe_exclusions=BaseSDTrainProcess._apply_resume_recipe_exclusions,
        _drop_leaked_network_targets=BaseSDTrainProcess._drop_leaked_network_targets,
    )
    return BaseSDTrainProcess._resume_snapshot_matches_current_recipe(trainer)


def test_old_snapshot_with_leaked_targets_still_matches():
    snap = _cfg({"ignore_if_contains": ["text_embedder"], "target_lin_modules": ["MossImageTransformer"]})
    assert _matches(snap, _cfg({"ignore_if_contains": ["text_embedder"]}))


def test_leak_into_otherwise_empty_kwargs_matches_config_without_kwargs():
    assert _matches(_cfg({"target_lin_modules": ["X"]}), _cfg())


def test_explicit_targets_still_compared():
    assert not _matches(_cfg({"target_lin_modules": ["A"]}), _cfg({"target_lin_modules": ["B"]}))
    assert _matches(_cfg({"target_lin_modules": ["A"]}), _cfg({"target_lin_modules": ["A"]}))


def test_other_network_changes_still_refused():
    snap = _cfg({"ignore_if_contains": ["text_embedder"], "target_lin_modules": ["M"]})
    assert not _matches(snap, _cfg({"ignore_if_contains": ["something_else"]}))


def test_drop_does_not_mutate_the_snapshot():
    snap = _cfg({"target_lin_modules": ["M"], "ignore_if_contains": ["t"]})
    BaseSDTrainProcess._drop_leaked_network_targets(snap, _cfg({"ignore_if_contains": ["t"]}))
    assert snap["network"]["network_kwargs"]["target_lin_modules"] == ["M"]


def test_network_config_kwargs_copy_leaves_config_untouched():
    # the trainer now builds from dict(network_config.network_kwargs); the NetworkConfig holds the config's own dict
    from toolkit.config_modules import NetworkConfig
    raw = {"type": "lora", "network_kwargs": {"ignore_if_contains": ["t"]}}
    nc = NetworkConfig(**raw)
    assert nc.network_kwargs is raw["network_kwargs"]          # why the copy is needed
    kwargs = dict(nc.network_kwargs or {})
    kwargs["target_lin_modules"] = ["M"]
    assert "target_lin_modules" not in raw["network_kwargs"]
