# Copyright 2026 Peter Neill
# SPDX-License-Identifier: Apache-2.0
"""Trigger -> class mapping for differential output preservation (DOP).

A job can train several identity triggers at once, each with the class noun its
captions name::

    diff_output_preservation: true
    dop_trigger_map:
      ohwx: woman
      vxyz: man

DOP builds a *preservation* caption by swapping a trigger for its class. The map
applies that swap to every mapped trigger in the caption in a single pass, so a
caption naming two subjects keeps both classes and the subject count
(``"ohwx and vxyz at the beach"`` -> ``"woman and man at the beach"``). Triggers
that map to the same class stay literal: two people are not one.

Rules:

* A mapped trigger is replaced with its class in one pass, longest trigger
  first, word boundaries on both sides, case-insensitive. One pass means a
  replacement is never re-scanned, so a value can never cascade into another
  trigger, and the map itself rejects values that contain a trigger.
* Chinese, Japanese and Korean characters count as a boundary: those captions
  put no space (or a particle) right after a name.
* The dataset (or global) ``trigger_word`` still applies when it is not in the
  map, with the legacy plain substring replace, so a config without the map
  behaves exactly as before. It only sees the text between mapped triggers,
  never a class the map just wrote.
* An active ``identity_isolation`` config owns the preservation caption; the map
  is not consulted there (see the ``isolation_config`` call sites). Isolation
  already maps trigger -> class phrase per subject.

Nothing here reads files, models, or the network.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable, Optional

__all__ = [
    "apply_trigger_map",
    "dop_caption",
    "dop_classes",
    "normalize_trigger_map",
]

_DEFAULT_WHERE = "dop_trigger_map"


# kana, CJK ideographs, hangul: written without spaces around a trigger
_UNSPACED = (
    r"\u3005\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff"
    r"\uac00-\ud7af\uf900-\ufaff\U00020000-\U0003ffff"
)
# a word character that would make a trigger part of a longer word
_WORD = rf"[^\W{_UNSPACED}]"


def _bounded(body: str) -> re.Pattern:
    return re.compile(rf"(?<!{_WORD})(?:{body})(?!{_WORD})", re.IGNORECASE)


def normalize_trigger_map(
    raw, *, where: str = _DEFAULT_WHERE
) -> dict[str, str]:
    """Validate a trigger -> class map and return it stripped.

    Raises ``ValueError`` with an actionable message rather than accepting a map
    that would quietly train the wrong class.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be a mapping of trigger to class")
    mapping: dict[str, str] = {}
    seen: dict[str, str] = {}
    for raw_trigger, raw_class in raw.items():
        if not isinstance(raw_trigger, str):
            raise ValueError(f"{where} triggers must be strings, got {type(raw_trigger).__name__}")
        if not isinstance(raw_class, str):
            raise ValueError(
                f"{where}.{raw_trigger.strip() or '?'} must map to a class string, "
                f"got {type(raw_class).__name__}"
            )
        trigger = raw_trigger.strip()
        class_name = raw_class.strip()
        if not trigger:
            raise ValueError(f"{where} triggers must be nonempty strings")
        if not class_name:
            raise ValueError(
                f"{where}.{trigger} must map to a nonempty class; "
                "delete the entry to leave that trigger unchanged"
            )
        folded = trigger.casefold()
        if folded in seen:
            raise ValueError(
                f"{where} maps {seen[folded]!r} and {trigger!r} to classes; "
                "triggers are matched case-insensitively, keep one entry"
            )
        seen[folded] = trigger
        if folded == class_name.casefold():
            raise ValueError(
                f"{where}.{trigger} maps to itself; delete the entry to leave "
                "that trigger unchanged"
            )
        mapping[trigger] = class_name

    # Replacement outputs must never become another entry's input, or the
    # preservation caption depends on dict order.
    for owner_trigger, owner_class in mapping.items():
        for trigger in mapping:
            if trigger == owner_trigger:
                continue
            if _bounded(re.escape(trigger)).search(owner_class):
                raise ValueError(
                    f"{where} is a cascading alias: trigger {trigger!r} appears in "
                    f"the class for {owner_trigger!r} ({owner_class!r})"
                )
    return mapping


@lru_cache(maxsize=64)
def _alternation(triggers: tuple[str, ...]) -> re.Pattern:
    # longest first so a trigger that prefixes another still needs a full word
    ordered = sorted(triggers, key=lambda trigger: (-len(trigger), trigger))
    body = "|".join(re.escape(trigger) for trigger in ordered)
    return _bounded(body)


def _rewrite(caption: str, mapping: dict, between=None) -> str:
    """Swap mapped triggers for their classes; ``between`` rewrites the rest."""
    lookup = {trigger.casefold(): class_name for trigger, class_name in mapping.items()}
    parts = []
    end = 0
    for match in _alternation(tuple(mapping)).finditer(caption):
        rest = caption[end:match.start()]
        parts.append(between(rest) if between else rest)
        parts.append(lookup.get(match.group(0).casefold(), match.group(0)))
        end = match.end()
    rest = caption[end:]
    parts.append(between(rest) if between else rest)
    return "".join(parts)


def apply_trigger_map(caption: Optional[str], mapping: Optional[dict]) -> str:
    """Swap every mapped trigger in ``caption`` for its class in one pass."""
    if not caption or not mapping:
        return caption or ""
    return _rewrite(caption, mapping)


def _maps(trigger_word: str, mapping: dict) -> bool:
    return trigger_word.casefold() in {trigger.casefold() for trigger in mapping}


def dop_caption(
    caption: Optional[str],
    trigger_word: Optional[str],
    class_name: Optional[str],
    mapping: Optional[dict] = None,
) -> str:
    """The DOP (preservation) caption for one training caption.

    Mapped triggers are swapped for their class; a ``trigger_word`` that is not
    in the map falls back to the legacy plain substring replace on the text
    between them, so it cannot rewrite a class. ``class_name`` defaults to
    an empty string, matching ``diff_output_preservation_class``'s default.
    """
    if not caption:
        return caption or ""
    class_name = class_name or ""
    if trigger_word is None or (mapping and _maps(trigger_word, mapping)):
        # the map owns this trigger; a second replace would double up the class
        return apply_trigger_map(caption, mapping)
    if not mapping:
        return caption.replace(trigger_word, class_name)
    return _rewrite(
        caption, mapping, between=lambda text: text.replace(trigger_word, class_name)
    )


def dop_classes(
    class_name: Optional[str],
    sources: Iterable[tuple[Optional[str], Optional[dict]]],
) -> list[str]:
    """Distinct classes a run can condition a DOP class-only pass on, in order.

    ``sources`` holds one ``(trigger_word, trigger map)`` pair per dataset. A
    dataset needs the configured class (possibly empty) when it has no map, or
    when its own trigger is missing from the map; otherwise only mapped classes
    can reach its captions.
    """
    classes: list[str] = []
    for trigger_word, mapping in sources:
        needed = list(mapping.values()) if mapping else []
        if not mapping or (trigger_word and not _maps(trigger_word, mapping)):
            needed.insert(0, class_name or "")
        for name in needed:
            if name not in classes:
                classes.append(name)
    return classes or [class_name or ""]
