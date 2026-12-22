"""Placeholder tokens in captions and sample prompts that stand for the trigger word.

``[trigger]`` and ``<trigger>`` match in any letter case; ``[name]`` is exact.
Standard library only, so the captioner and recaption worker can import it cheaply.
"""

import re

TRIGGER_TOKEN_PATTERN = r"(?i:\[trigger\]|<trigger>)|\[name\]"
_TRIGGER_TOKEN_RE = re.compile(TRIGGER_TOKEN_PATTERN)


def has_trigger_token(text: str) -> bool:
    return _TRIGGER_TOKEN_RE.search(text) is not None


def replace_trigger_tokens(text: str, replacement: str) -> str:
    # a function replacement keeps backslashes in the trigger word literal
    return _TRIGGER_TOKEN_RE.sub(lambda _: replacement, text)
