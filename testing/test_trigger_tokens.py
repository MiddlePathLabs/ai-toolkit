import pytest

from extensions_built_in.captioner.BaseCaptioner import ensure_trigger_in_caption
from toolkit.prompt_utils import inject_trigger_into_prompt
from toolkit.recaption import drop_class_noun

TOKENS = ["[trigger]", "[Trigger]", "<trigger>", "<Trigger>", "<TRIGGER>", "[name]"]


@pytest.mark.parametrize("token", TOKENS)
def test_placeholder_becomes_the_trigger_word(token):
    # captions add a missing trigger, sample prompts don't
    for add in (True, False):
        assert inject_trigger_into_prompt(f"a photo of {token}, smiling", "ohwx", None, add) == "a photo of ohwx, smiling"
    assert inject_trigger_into_prompt(f"{token} smiling", None) == " smiling"


def test_other_text_is_left_alone():
    text = "<Picture 1> trigger <triggers> [Name]"
    assert inject_trigger_into_prompt(text, "ohwx", add_if_not_present=False) == text
    assert inject_trigger_into_prompt("<trigger>", r"a\1b") == r"a\1b"


def test_extra_replacements_still_work_and_are_not_mutated():
    extra = ["{who}"]
    assert inject_trigger_into_prompt("{who} and <trigger>", "ohwx", extra) == "ohwx and ohwx"
    assert extra == ["{who}"]


@pytest.mark.parametrize("token", TOKENS)
def test_captioner_counts_placeholder_as_present(token):
    assert ensure_trigger_in_caption(f"{token} on a beach", "ohwx") == f"{token} on a beach"
    assert drop_class_noun(f"{token}, an adult woman, stands", "ohwx", "woman") == f"{token} stands"
