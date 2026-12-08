"""Conservative text cleaning and lightweight language/dialect detection for Summeriz 2.0."""

from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u200e\u200f]")
_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
_TATWEEL_RE = re.compile(r"\u0640+")
_MULTISPACE_RE = re.compile(r"\s+")
_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_ARABIC_WORD_RE = re.compile(r"[\u0600-\u06FF]+")

# Verified Egyptian Arabic lexical markers used in training/evaluation notebook
EGYPTIAN_MARKERS = {
    "عشان", "دلوقتي", "إزاي", "ازاي", "مش", "كده", "كدا", "اللي", "بتاع", "بتاعت",
    "عايز", "عاوز", "برضو", "يعني", "أوي", "قوي", "خالص", "حاجة", "ليه", "فين",
    "ده", "دي", "دول", "ماكانش", "بقى", "بقت",
}


def detect_language(text: str) -> str:
    """Detect whether input text is English, Modern Standard Arabic (msa), or Egyptian Arabic."""
    ar_chars = len(_ARABIC_CHAR_RE.findall(text))
    en_chars = len(_LATIN_CHAR_RE.findall(text))
    if en_chars > ar_chars:
        return "english"
    words = set(_ARABIC_WORD_RE.findall(text))
    return "egyptian" if len(words & EGYPTIAN_MARKERS) >= 2 else "msa"


def clean_text(text: str, language: str) -> str:
    """Apply conservative preprocessing matching Phase 3 training without destroying dialect or hamza."""
    if not isinstance(text, str):
        return ""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    if language in ("msa", "egyptian"):
        cleaned = _TATWEEL_RE.sub("", cleaned)
        cleaned = _ARABIC_DIACRITICS_RE.sub("", cleaned)
    return _MULTISPACE_RE.sub(" ", cleaned).strip()
