"""Light text normalisation before LLM annotation.

The LLM reads the tweet as a whole, so casing, punctuation and emoji are kept.
We only remove tokens that carry no sentiment and waste context: URLs,
@handles, the 'RT' prefix, the '#' symbol and HTML entities.
"""
from __future__ import annotations

import html
import re

_URL = re.compile(r"https?://\S+|www\.\S+")
_HANDLE = re.compile(r"@\w+")
_HASH = re.compile(r"#(\w+)")
_RT = re.compile(r"^RT\s+", flags=re.I)
_WS = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = html.unescape(str(text))
    text = _RT.sub("", text)
    text = _URL.sub(" ", text)
    text = _HANDLE.sub(" ", text)
    text = _HASH.sub(r"\1", text)  # keep the word, hashtags often carry sentiment
    return _WS.sub(" ", text).strip()
