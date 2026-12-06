"""Multilingual text normalization and sequence encoding helpers.

Follows `outputs/configs/preprocessing_config.json`:
"NFC + HTML unescape/strip + zero-width removal (no aggressive Arabic char folding)"
"""

from __future__ import annotations

import html
import re
import unicodedata

# Zero-width and directional formatting characters removed during preprocessing
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u200e\u200f\ufeff\u00ad\u2060]")
# Standard HTML tag pattern (preserves bare '<' in math when not forming a tag)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
# Collapse runs of whitespace (newlines, tabs, non-breaking spaces) into single spaces
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normalize input text while preserving Arabic hamzas, taa marbuta, and diacritics."""
    if not text:
        return ""

    cleaned = html.unescape(text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = unicodedata.normalize("NFC", cleaned)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def count_words(text: str) -> int:
    """Count whitespace-delimited words in normalized text."""
    stripped = text.strip()
    if not stripped:
        return 0
    return len(stripped.split())
