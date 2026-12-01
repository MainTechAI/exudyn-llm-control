"""Pull the Python code out of a model completion."""
from __future__ import annotations

import re

_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[^\n]*\n(.*?)```", re.DOTALL)
_PY_LANGS = {"", "python", "py", "python3"}


def strip_reasoning(text: str) -> str:
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    return text


def extract_code(completion: str) -> str | None:
    """Last fenced Python block, preferring one that defines make_controller."""
    text = strip_reasoning(completion)
    blocks = [body for lang, body in _FENCE.findall(text) if lang.lower() in _PY_LANGS]
    if not blocks:
        return None
    with_entry = [b for b in blocks if "def make_controller" in b]
    code = (with_entry or blocks)[-1]
    return code.strip() + "\n" if code.strip() else None
