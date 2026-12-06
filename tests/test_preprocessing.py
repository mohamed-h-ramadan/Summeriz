"""Unit tests for text preprocessing and SentencePiece tokenizer loading."""

from __future__ import annotations

import pytest

from backend.app.services.model_loader import ModelManager
from backend.app.utils.text_processing import count_words, normalize_text


@pytest.mark.unit
def test_normalize_text_html_and_whitespace() -> None:
    raw = "  <p>Solar &amp; wind\u200b   energy\n\t<b>grew</b>&#39;s share.</p>  "
    assert normalize_text(raw) == "Solar & wind energy grew 's share."


@pytest.mark.unit
def test_normalize_text_preserves_arabic_orthography() -> None:
    # Preprocessing spec requires NFC + zero-width removal WITHOUT aggressive Arabic char folding
    arabic_raw = "أعلنت\u200f وزارة النقل   خطةً شاملةً لتطوير الموانئ المصرية."
    normalized = normalize_text(arabic_raw)
    assert normalized == "أعلنت وزارة النقل خطةً شاملةً لتطوير الموانئ المصرية."
    assert "أعلنت" in normalized
    assert "الموانئ" in normalized
    assert "المصرية" in normalized


@pytest.mark.unit
def test_normalize_text_empty_after_html_strip() -> None:
    assert normalize_text("<div>   \u200b \n </div>") == ""
    assert normalize_text("") == ""


@pytest.mark.unit
def test_count_words_multilingual() -> None:
    assert count_words("") == 0
    assert count_words("   ") == 0
    assert count_words("One two three") == 3
    assert count_words("ناس كتير دلوقتي بتعتمد على الشغل") == 6


@pytest.mark.unit
def test_tokenizer_loading_and_special_tokens() -> None:
    manager = ModelManager()
    manager.initialize()

    specials = manager.get_special_tokens()
    assert specials == {"PAD": 0, "UNK": 1, "BOS": 2, "EOS": 3}

    en_sp = manager.get_tokenizer("english")
    ar_sp = manager.get_tokenizer("arabic")
    eg_sp = manager.get_tokenizer("egyptian")

    assert en_sp.get_piece_size() == 16000
    assert ar_sp.get_piece_size() == 16000
    # Arabic MSA and Egyptian Arabic must share the exact same SentencePiece instance in memory
    assert ar_sp is eg_sp

    en_tok, en_id = manager.get_language_token_info("english")
    ar_tok, ar_id = manager.get_language_token_info("arabic")
    eg_tok, eg_id = manager.get_language_token_info("egyptian")

    assert (en_tok, en_id) == ("<SUM_EN>", 4)
    assert (ar_tok, ar_id) == ("<SUM_AR>", 4)
    assert (eg_tok, eg_id) == ("<SUM_EG>", 5)
