"""Resume fixes: the epoch counter after a save at the end of a pass, model-injected
network_kwargs.target_lin_modules in raw states saved before the network_kwargs copy fix, and
default-off loss/noising sections the UI form strips on save."""
import copy
from types import SimpleNamespace

import pytest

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


# ---------------------------------------------------------------- default-off sections

# what a raw-YAML save keeps and a form save strips (ui jobConfig.ts defaults)
_OFF = {
    "depth_consistency": {"loss_weight": 0, "mask_source": "none"},
    "normal_id": {"loss_weight": 0, "loss_min_t": 0.4, "loss_max_t": 0.8, "preview_only": False,
                  "model_id": "facebook/sapiens-normal-0.3b", "grad_checkpoint": True},
    "body_proportion": {"loss_weight": 0, "loss_min_t": 0, "loss_max_t": 1, "include_head": False},
    "face_id": {"identity_loss_weight": 0, "identity_loss_min_cos": 0.2, "face_model": "buffalo_l"},
    "subject_mask": {"enabled": False, "sam_size": "small", "background_loss_weight": None},
    "body_shape": {"loss_weight": 0, "loss_min_t": 0.4, "loss_max_t": 0.8, "loss_min_cos": 0.2},
    "vae_anchor": {"loss_weight": 0, "loss_min_t": 0, "loss_max_t": 0.5, "vae_model_path": ""},
}
_OFF_TRAIN = {
    "weight_noise": {"enabled": False, "mode": "relative", "sigma": 0.0125},
    "gradient_noise": {"enabled": False, "mode": "neelakantan", "eta": 0.01},
}


def _full_cfg():
    cfg = copy.deepcopy({**_cfg(), **_OFF})
    cfg["train"].update(copy.deepcopy(_OFF_TRAIN))
    return cfg


def test_stripped_default_off_sections_still_match_both_ways():
    full = _full_cfg()
    before = copy.deepcopy(full)
    assert _matches(full, _cfg())
    assert _matches(_cfg(), full)
    assert full == before  # neither side is mutated


@pytest.mark.parametrize("section,field,value", [
    ("depth_consistency", "loss_weight", 0.001),
    ("normal_id", "preview_only", True),
    ("body_proportion", "loss_weight", 0.1),
    ("face_id", "identity_loss_weight", 0.1),
    # off, but a dataset-level weight would train with it
    ("face_id", "identity_loss_min_cos", 0.3),
    ("subject_mask", "enabled", True),
    ("body_shape", "loss_weight", 0.1),
    ("vae_anchor", "loss_weight", 0.1),
    ("vae_anchor", "not_a_known_field", 1),
    ("weight_noise", "enabled", True),
    ("gradient_noise", "enabled", True),
])
def test_changed_section_still_refused(section, field, value):
    changed = _full_cfg()
    holder = changed["train"] if section in _OFF_TRAIN else changed
    holder[section][field] = value
    assert not _matches(changed, _cfg())
    assert not _matches(_cfg(), changed)
    assert not _matches(_full_cfg(), changed)
