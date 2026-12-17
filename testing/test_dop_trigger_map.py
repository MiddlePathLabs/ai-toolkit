"""Multi trigger DOP (dop_trigger_map): config validation, caption rewriting,
and the trainer's preservation-prompt / cached-embed selection.

No model, GPU, or network. The two SDTrainer methods under test run against a
fake trainer, the pattern testing/test_manual_mask_dop.py uses, so the same code
paths a real run executes are the ones exercised here.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
from toolkit.config_modules import DatasetConfig, TrainConfig
from toolkit.data_transfer_object.data_loader import FileItemDTO
from toolkit.dop_triggers import (
    apply_trigger_map,
    dop_caption,
    dop_classes,
    normalize_trigger_map,
)
from toolkit.identity_isolation import IsolationConfig
from toolkit.identity_isolation_data import configure_isolation
from toolkit.prompt_utils import PromptEmbeds

MAP = {"ohwx": "woman", "vxyz": "man"}


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _source(tmp_path, name, caption, count=1):
    folder = tmp_path / name
    folder.mkdir()
    for index in range(count):
        Image.new("RGB", (32, 16), (index, 30, 90)).save(folder / f"{index}.png")
        (folder / f"{index}.txt").write_text(caption, encoding="utf-8")
    return folder


def _item(dataset, *, index=0):
    config = DatasetConfig(**dataset)
    path = sorted(Path(config.folder_path).glob("*.png"))[index]
    item = FileItemDTO(path=str(path), dataset_config=config)
    item.load_caption()
    return item


class FakeTrainer:
    _dop_trigger_map = SDTrainer._dop_trigger_map
    _static_dop_classes = SDTrainer._static_dop_classes
    _preservation_prompts = SDTrainer._preservation_prompts
    _cached_preservation_embeds = SDTrainer._cached_preservation_embeds

    def __init__(
        self,
        train_config,
        *,
        trigger_word=None,
        isolation_config=None,
        class_embeds=None,
        device=torch.device("cpu"),
    ):
        self.train_config = train_config
        self.trigger_word = trigger_word
        self.isolation_config = isolation_config
        self.cached_dop_class_embeds = class_embeds
        self.device_torch = device


def _item_stub(trigger_word, dataset_map=None):
    return SimpleNamespace(
        trigger_word=trigger_word,
        dataset_config=SimpleNamespace(dop_trigger_map=dataset_map or {}),
    )


def _embeds(batch=1, dtype=torch.float32):
    return PromptEmbeds(torch.zeros(batch, 4, 4, dtype=dtype))


# ----------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw,match",
    [
        (5, "must be a mapping"),
        (["ohwx"], "must be a mapping"),
        ({1: "woman"}, "triggers must be strings"),
        ({"ohwx": 3}, "must map to a class string"),
        ({"   ": "woman"}, "triggers must be nonempty"),
        ({"ohwx": "   "}, "nonempty class"),
        ({"ohwx": "woman", "OHWX": "man"}, "case-insensitively"),
        ({"ohwx": "ohwx"}, "maps to itself"),
        ({"ohwx": "woman", "woman": "person"}, "cascading alias"),
    ],
)
def test_trigger_map_rejects_configs_that_would_train_the_wrong_class(raw, match):
    with pytest.raises(ValueError, match=match):
        normalize_trigger_map(raw)


def test_trigger_map_is_stripped_and_keeps_declaration_order():
    mapping = normalize_trigger_map({" ohwx ": " woman ", "vxyz": "man"}, where="train.dop_trigger_map")
    assert mapping == {"ohwx": "woman", "vxyz": "man"}
    assert list(mapping) == ["ohwx", "vxyz"]
    assert normalize_trigger_map(None) == {}
    assert normalize_trigger_map({}) == {}


def test_error_names_the_config_location():
    with pytest.raises(ValueError, match=r"datasets\[\]\.dop_trigger_map\.ohwx"):
        normalize_trigger_map({"ohwx": ""}, where="datasets[].dop_trigger_map")


# ----------------------------------------------------------------------
# caption rewriting
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "caption,mapping,expected",
    [
        ("ohwx standing in rain", MAP, "woman standing in rain"),
        ("vxyz at beach", MAP, "man at beach"),
        # two subjects keep both classes and the subject count
        ("ohwx and vxyz together", MAP, "woman and man together"),
        ("ohwx and vxyz at the beach", MAP, "woman and man at the beach"),
        # same class twice stays literal: two people are not one
        ("ohwx and vxyz together", {"ohwx": "woman", "vxyz": "woman"}, "woman and woman together"),
        # case-insensitive, punctuation runs on a word boundary
        ("OHWX, smiling", MAP, "woman, smiling"),
        ("(ohwx) smiling!", MAP, "(woman) smiling!"),
        # substrings are not triggers
        ("ohwx2 preohwx ohwx_suffix", MAP, "ohwx2 preohwx ohwx_suffix"),
        (".ohwx. ohwx", MAP, ".woman. woman"),
        ("éohwx ohwxé", MAP, "éohwx ohwxé"),
        # scripts written without spaces: the neighbour is not part of the trigger
        ("ohwx在海滩", MAP, "woman在海滩"),
        ("海滩上的ohwx", MAP, "海滩上的woman"),
        ("ohwxはビーチ", MAP, "womanはビーチ"),
        ("ohwx는 해변", MAP, "woman는 해변"),
        # repeated occurrences all swap
        ("ohwx, ohwx and ohwx", MAP, "woman, woman and woman"),
        # nothing to do
        ("a plain caption", MAP, "a plain caption"),
        ("ohwx smiling", {}, "ohwx smiling"),
        ("ohwx smiling", None, "ohwx smiling"),
        ("", MAP, ""),
        (None, MAP, ""),
    ],
)
def test_apply_trigger_map(caption, mapping, expected):
    assert apply_trigger_map(caption, mapping) == expected


def test_one_pass_never_cascades():
    # rejected by normalize_trigger_map, but the rewrite itself is single pass:
    # a replacement is never re-scanned, so order cannot change the result
    cascading = {"a": "b", "b": "c"}
    assert apply_trigger_map("a b", cascading) == "b c"
    assert apply_trigger_map("a b", dict(reversed(list(cascading.items())))) == "b c"


# ----------------------------------------------------------------------
# the shared DOP caption rule
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "caption,trigger,class_name",
    [
        ("ohwx woman smiling", "ohwx", "woman"),
        ("a sks photo", "sks", "person"),
        ("no trigger at all", "sks", "person"),
        ("sks and sks again", "sks", "person"),
    ],
)
def test_no_map_keeps_the_legacy_plain_replace(caption, trigger, class_name):
    # exactly what the pre-map code did: SDTrainer._preservation_prompts and
    # FileItemDTO.load_caption both used this expression
    assert dop_caption(caption, trigger, class_name, {}) == caption.replace(trigger, class_name)
    assert dop_caption(caption, trigger, class_name, None) == caption.replace(trigger, class_name)


@pytest.mark.parametrize(
    "caption,trigger,class_name,mapping,expected",
    [
        # mapped triggers win over the dataset trigger
        ("ohwx smiling", "ohwx", "woman", MAP, "woman smiling"),
        # unmapped dataset trigger still falls back to the class, first
        ("sks ohwx smiling", "sks", "person", MAP, "person woman smiling"),
        # a mapped trigger is not replaced twice
        ("ohwx smiling", "ohwx", "woman", {"ohwx": "woman"}, "woman smiling"),
        # map only, no trigger word at all
        ("ohwx smiling", None, "", MAP, "woman smiling"),
        # case-insensitive lookup of the dataset trigger
        ("OHWX smiling", "ohwx", "person", {"ohwx": "woman"}, "woman smiling"),
        # the trigger fallback never rewrites a class the map just wrote
        ("ohwx smiling", "man", "person", {"ohwx": "woman"}, "woman smiling"),
        ("man, ohwx and man", "man", "person", {"ohwx": "woman"}, "person, woman and person"),
    ],
)
def test_dop_caption_with_map(caption, trigger, class_name, mapping, expected):
    assert dop_caption(caption, trigger, class_name, mapping) == expected


def test_dop_classes():
    same = {"ohwx": "woman", "vxyz": "woman"}
    assert dop_classes("person", [("sks", {})]) == ["person"]
    assert dop_classes("", [("sks", None)]) == [""]
    assert dop_classes("person", []) == ["person"]
    # the configured class counts only where a trigger can still fall back to it
    assert dop_classes("person", [("ohwx", same)]) == ["woman"]
    assert dop_classes("person", [(None, MAP)]) == ["woman", "man"]
    assert dop_classes("person", [("sks", MAP)]) == ["person", "woman", "man"]
    # every dataset contributes, deduped
    assert dop_classes("person", [("ohwx", {"ohwx": "woman"}), ("vxyz", {"vxyz": "man"})]) == ["woman", "man"]
    assert dop_classes("person", [("ohwx", same), ("sks", {})]) == ["woman", "person"]


# ----------------------------------------------------------------------
# config plumbing
# ----------------------------------------------------------------------
def test_train_and_dataset_config_parse_the_map():
    train = TrainConfig(diff_output_preservation=True, dop_trigger_map={"ohwx": "woman"})
    assert train.dop_trigger_map == {"ohwx": "woman"}
    dataset = DatasetConfig(folder_path="ignored", dop_trigger_map={"vxyz": "man"})
    assert dataset.dop_trigger_map == {"vxyz": "man"}
    assert DatasetConfig(folder_path="ignored").dop_trigger_map == {}


def test_dataset_config_reports_its_own_location():
    with pytest.raises(ValueError, match=r"datasets\[\]\.dop_trigger_map"):
        DatasetConfig(folder_path="ignored", dop_trigger_map={"ohwx": "woman", "OHWX": "man"})


# ----------------------------------------------------------------------
# data loader: caption_dop is what the text-embedding cache hashes
# ----------------------------------------------------------------------
def test_caption_dop_maps_every_trigger(tmp_path):
    folder = _source(tmp_path, "pair", "ohwx and vxyz outdoors")
    item = _item(
        {
            "folder_path": str(folder),
            "resolution": 32,
            "num_workers": 0,
            "trigger_word": "ohwx",
            "diff_output_preservation": True,
            "diff_output_preservation_class": "",
            "dop_trigger_map": MAP,
        }
    )
    assert item.caption == "ohwx and vxyz outdoors"
    assert item.caption_dop == "woman and man outdoors"


def test_caption_dop_falls_back_to_the_dataset_trigger(tmp_path):
    folder = _source(tmp_path, "legacy", "sks ohwx outdoors")
    item = _item(
        {
            "folder_path": str(folder),
            "resolution": 32,
            "num_workers": 0,
            "trigger_word": "sks",
            "diff_output_preservation": True,
            "diff_output_preservation_class": "person",
            "dop_trigger_map": MAP,
        }
    )
    assert item.caption_dop == "person woman outdoors"


def test_caption_dop_maps_the_injected_trigger(tmp_path):
    # the loader injects a missing trigger into the caption first, so a caption
    # without one still ends up mapped rather than skipped
    folder = _source(tmp_path, "plain", "a plain caption")
    item = _item(
        {
            "folder_path": str(folder),
            "resolution": 32,
            "num_workers": 0,
            "trigger_word": "ohwx",
            "diff_output_preservation": True,
            "dop_trigger_map": MAP,
        }
    )
    assert item.caption == "ohwx a plain caption"
    assert item.caption_dop == "woman a plain caption"
    assert item.get_dop_text_embedding_path() != item.get_text_embedding_path()


@pytest.mark.parametrize("class_name", ["person", ""])
def test_cached_dropout_caption_matches_the_live_one(tmp_path, class_name):
    folder = _source(tmp_path, "dropout", "ohwx outdoors")
    item = _item(
        {
            "folder_path": str(folder),
            "resolution": 32,
            "num_workers": 0,
            "trigger_word": "ohwx",
            "diff_output_preservation": True,
            "diff_output_preservation_class": class_name,
            "dop_trigger_map": MAP,
        }
    )
    trainer = FakeTrainer(
        TrainConfig(diff_output_preservation=True, diff_output_preservation_class=class_name)
    )
    live = trainer._preservation_prompts([item.get_dropout_caption()], [item])
    assert [item.get_dop_dropout_caption()] == live
    assert live[0].strip() == "woman"


def test_caption_dop_is_none_when_dop_is_off(tmp_path):
    folder = _source(tmp_path, "off", "ohwx outdoors")
    item = _item(
        {
            "folder_path": str(folder),
            "resolution": 32,
            "num_workers": 0,
            "trigger_word": "ohwx",
            "dop_trigger_map": MAP,
        }
    )
    assert item.caption_dop is None


# ----------------------------------------------------------------------
# trainer: preservation prompts
# ----------------------------------------------------------------------
def test_preservation_prompts_use_the_map_per_item():
    trainer = FakeTrainer(
        TrainConfig(diff_output_preservation=True, dop_trigger_map=MAP),
    )
    items = [_item_stub("ohwx"), _item_stub("vxyz"), _item_stub("sks")]
    prompts = ["ohwx standing in rain", "vxyz at the beach", "sks smiling"]
    assert trainer._preservation_prompts(prompts, items) == [
        "woman standing in rain",
        "man at the beach",
        " smiling",
    ]


def test_preservation_prompts_keep_two_subjects_in_one_caption():
    trainer = FakeTrainer(TrainConfig(diff_output_preservation=True, dop_trigger_map=MAP))
    assert trainer._preservation_prompts(
        ["ohwx and vxyz at the beach"], [_item_stub("ohwx")]
    ) == ["woman and man at the beach"]


def test_preservation_prompts_prefer_the_dataset_map():
    trainer = FakeTrainer(TrainConfig(diff_output_preservation=True, dop_trigger_map=MAP))
    items = [_item_stub("ohwx", {"ohwx": "man"})]
    assert trainer._preservation_prompts(["ohwx smiling"], items) == ["man smiling"]


def test_isolation_owns_the_preservation_caption():
    isolation = IsolationConfig(
        {
            "preset": "dop_only",
            "subjects": [{"folder_path": "synthetic", "trigger": "zwxem", "class_name": "woman"}],
        }
    )
    trainer = FakeTrainer(
        TrainConfig(diff_output_preservation=True, dop_trigger_map={"zwxem": "man"}),
        isolation_config=isolation,
    )
    assert trainer._preservation_prompts(["zwxem smiling"], [_item_stub("zwxem")]) == [
        "a woman smiling"
    ]


def test_map_still_applies_when_isolation_has_no_subjects():
    # preset dop_only without subjects keeps the legacy trigger -> class path,
    # so the map is the thing that knows the classes
    trainer = FakeTrainer(
        TrainConfig(diff_output_preservation=True, dop_trigger_map=MAP),
        isolation_config=IsolationConfig({"preset": "dop_only"}),
    )
    assert trainer._preservation_prompts(["ohwx smiling"], [_item_stub("ohwx")]) == ["woman smiling"]


def _isolation_process(folder, *, train=None, dataset=None):
    return {
        "identity_isolation": {
            "preset": "dop_only",
            "subjects": [{"folder_path": str(folder), "trigger": "zwxem", "class_name": "woman"}],
        },
        "datasets": [{**{"folder_path": str(folder), "num_workers": 0}, **(dataset or {})}],
        "train": dict(train or {}),
        "model": {"arch": "krea2", "name_or_path": "krea/Krea-2-Raw"},
        "network": {"type": "lora", "linear": 4, "linear_alpha": 4},
    }


def test_isolation_rejects_a_train_level_map_instead_of_ignoring_it(tmp_path):
    folder = _source(tmp_path, "subject", "zwxem smiling")
    with pytest.raises(ValueError, match="train.dop_trigger_map conflicts"):
        configure_isolation(_isolation_process(folder, train={"dop_trigger_map": {"zwxem": "man"}}))


def test_isolation_rejects_a_dataset_level_map_instead_of_ignoring_it(tmp_path):
    folder = _source(tmp_path, "subject", "zwxem smiling")
    with pytest.raises(ValueError, match="Dataset dop_trigger_map conflicts"):
        configure_isolation(_isolation_process(folder, dataset={"dop_trigger_map": {"zwxem": "man"}}))


# ----------------------------------------------------------------------
# trainer: cached (text encoder unloaded) class conditioning
# ----------------------------------------------------------------------
def _static_classes(datasets, *, class_name="person", train_map=None):
    trainer = FakeTrainer(
        TrainConfig(
            diff_output_preservation=True,
            diff_output_preservation_class=class_name,
            dop_trigger_map=train_map,
        )
    )
    trainer.dataset_configs = [DatasetConfig(folder_path="ignored", **d) for d in datasets]
    trainer.is_caching_text_embeddings = any(d.cache_text_embeddings for d in trainer.dataset_configs)
    return trainer._static_dop_classes()


def test_static_classes_read_a_dataset_level_map():
    # used to fall through to the configured class, silently
    assert _static_classes([{"trigger_word": "ohwx", "dop_trigger_map": {"ohwx": "woman"}}]) == ["woman"]


def test_static_classes_ignore_an_unreachable_default_class():
    same = {"ohwx": "woman", "vxyz": "woman"}
    assert _static_classes([{"trigger_word": "ohwx"}], train_map=same) == ["woman"]


def test_static_classes_without_a_map_use_the_configured_class():
    assert _static_classes([{"trigger_word": "sks"}]) == ["person"]


def test_several_static_classes_need_every_dataset_cached():
    first = {"trigger_word": "ohwx", "dop_trigger_map": {"ohwx": "woman"}}
    second = {"trigger_word": "vxyz", "dop_trigger_map": {"vxyz": "man"}}
    cached = {"cache_text_embeddings": True}
    assert _static_classes([{**first, **cached}, {**second, **cached}]) == ["woman", "man"]
    for datasets in ([first, second], [{**first, **cached}, second]):
        with pytest.raises(ValueError, match="more than one preservation class"):
            _static_classes(datasets)


def test_single_class_embed_is_returned_for_the_whole_batch():
    # one class for every item: the shared class embed is reused as before, and
    # the caller casts it; nothing here may write through to the cache
    class_embeds = {"woman": _embeds()}
    trainer = FakeTrainer(
        TrainConfig(diff_output_preservation=True, dop_trigger_map={"ohwx": "woman", "vxyz": "woman"}),
        class_embeds=class_embeds,
    )
    batch = SimpleNamespace(dop_prompt_embeds=None, file_items=[_item_stub("ohwx")])
    result = trainer._cached_preservation_embeds(batch, torch.float16)
    assert result is class_embeds["woman"]
    assert torch.equal(result.text_embeds, class_embeds["woman"].text_embeds)


def test_multi_class_map_without_per_item_embeds_says_how_to_fix_it():
    trainer = FakeTrainer(
        TrainConfig(diff_output_preservation=True, dop_trigger_map=MAP),
        class_embeds={"woman": _embeds(), "man": _embeds()},
    )
    batch = SimpleNamespace(dop_prompt_embeds=None, file_items=[_item_stub("ohwx")])
    with pytest.raises(ValueError, match="cache_text_embeddings: true"):
        trainer._cached_preservation_embeds(batch, torch.float16)


def test_per_item_embeds_win_over_the_class_fallback():
    per_item = _embeds(batch=2)
    trainer = FakeTrainer(
        TrainConfig(diff_output_preservation=True, dop_trigger_map=MAP),
        class_embeds={"woman": _embeds(), "man": _embeds()},
    )
    batch = SimpleNamespace(
        dop_prompt_embeds=per_item,
        file_items=[_item_stub("ohwx"), _item_stub("vxyz")],
    )
    result = trainer._cached_preservation_embeds(batch, torch.float16)
    assert result.text_embeds.shape[0] == 2
    assert result.text_embeds.dtype == torch.float16
    assert result.text_embeds.data_ptr() != per_item.text_embeds.data_ptr()
