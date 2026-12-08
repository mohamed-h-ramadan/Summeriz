"""Comprehensive unit, API, integration, negative, and security tests for Summeriz 2.0 backend."""

from __future__ import annotations

from pathlib import Path
from typing import List
from unittest.mock import MagicMock

import pytest
import torch
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.main import create_app
from backend.app.services.model_loader import (
    ModelManager,
    _has_complete_checkpoint,
    reset_model_manager,
)
from backend.app.services.summarization_service import compute_compression_ratio
from backend.app.utils.text_processing import clean_text, detect_language


class FakeTokenizer:
    """Deterministic lightweight tokenizer mimicking mBART-50 interface for fast unit/integration tests."""

    lang_code_to_id = {"en_XX": 250004, "ar_AR": 250001}
    src_lang = "en_XX"

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        toks = [i + 10 for i, _ in enumerate(text.split())]
        return ([2] + toks + [2]) if add_special_tokens else toks

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        if ids and ids[0] == 999:
            return "Generated abstractive summary for testing."
        return " ".join(f"tok{i}" for i in ids[:20])

    def __call__(self, text: str, max_length: int = 512, truncation: bool = True, return_tensors: str = "pt"):
        ids = self.encode(text, add_special_tokens=True)[:max_length]
        t = torch.tensor([ids], dtype=torch.long)
        return MagicMock(to=lambda device: {"input_ids": t, "attention_mask": torch.ones_like(t)})


class FakeSeq2SeqModel:
    """Deterministic mock Seq2Seq model returning a fixed summary token tensor."""

    def generate(self, **kwargs):
        return torch.tensor([[999, 10, 11, 12, 13]], dtype=torch.long)


def _make_client(tmp_path: Path, with_mock_model: bool = True) -> TestClient:
    settings = Settings(
        MODEL_PATH=str(tmp_path / "missing_model"),
        SERVE_FRONTEND=False,
        CORS_ORIGINS="https://mohamed-h-ramadan.github.io,http://localhost:5173",
    )
    mgr = reset_model_manager(settings)
    if with_mock_model:
        mgr._model = FakeSeq2SeqModel()
        mgr._tokenizer = FakeTokenizer()
        mgr._tokenizer_source = "winning_checkpoint_tokenizer"
    app = create_app(custom_settings=settings)
    return TestClient(app)


# --- 1. Unit Tests ---

@pytest.mark.unit
def test_language_detection_english_msa_egyptian():
    assert detect_language("Renewable energy adoption across Europe accelerated sharply.") == "english"
    assert detect_language("أعلنت وزارة النقل والمواصلات عن مشروع تطوير شبكة السكك الحديدية الكهربائية.") == "msa"
    assert detect_language("الشباب دلوقتي في مصر عايزين شغل أونلاين عشان يقبضوا كويس ومش لاقيين فرص.") == "egyptian"


@pytest.mark.unit
def test_conservative_arabic_cleaning_preserves_hamza_and_dialect():
    raw = "يُقدِّر المؤرِّخونَ أنَّ الشـباب دلوقتي\u200b عايزين فرصة!"
    cleaned = clean_text(raw, "egyptian")
    assert "أ" in cleaned
    assert "ة" in cleaned
    assert "دلوقتي" in cleaned
    assert "\u200b" not in cleaned
    assert "ـ" not in cleaned


@pytest.mark.unit
def test_checkpoint_filename_regression_requires_model_safetensors(tmp_path):
    # Legacy filename without model.safetensors must not be treated as complete
    legacy_dir = tmp_path / "legacy_ckpt"
    legacy_dir.mkdir()
    (legacy_dir / "config.json").write_text("{}", encoding="utf-8")
    (legacy_dir / "model-001.safetensors").write_bytes(b"stub")
    assert _has_complete_checkpoint(legacy_dir) is False

    # Standardized filename model.safetensors + config.json must pass
    std_dir = tmp_path / "std_ckpt"
    std_dir.mkdir()
    (std_dir / "config.json").write_text("{}", encoding="utf-8")
    (std_dir / "model.safetensors").write_bytes(b"stub")
    assert _has_complete_checkpoint(std_dir) is True


@pytest.mark.unit
def test_compression_ratio_calculation():
    assert compute_compression_ratio(450, 95) == 78.89
    assert compute_compression_ratio(100, 100) == 0.0
    assert compute_compression_ratio(0, 10) == 0.0


# --- 2. API & Integration Tests ---

@pytest.mark.unit
def test_root_health_and_model_info_endpoints(tmp_path):
    client = _make_client(tmp_path, with_mock_model=True)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert r_root.json()["status"] == "healthy"

    r_health = client.get("/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["model_loaded"] is True
    assert h["supported_languages"] == ["english", "msa", "egyptian"]

    r_info = client.get("/api/model-info")
    assert r_info.status_code == 200
    info = r_info.json()
    assert info["max_input_tokens"] == 512
    assert info["max_summary_tokens"] == 96
    assert info["max_input_tokens"] != info["max_summary_tokens"]
    assert info["winning_experiment"] == "exp2_l4_scaled_22k_lr25e5_d015"


@pytest.mark.unit
def test_summarize_success_and_schema(tmp_path):
    client = _make_client(tmp_path, with_mock_model=True)
    res = client.post(
        "/api/summarize",
        json={
            "text": " ".join(["energy"] * 60),
            "language": "auto",
            "num_beams": 4,
            "max_summary_tokens": 96,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["language"] == "english"
    assert data["summary"] == "Generated abstractive summary for testing."
    assert data["input_tokens"] > 50
    assert data["summary_tokens"] > 0
    assert 0.0 <= data["compression_ratio"] <= 100.0
    assert data["chunks_used"] == 1


@pytest.mark.unit
def test_no_silent_truncation_and_opt_in_chunking(tmp_path):
    client = _make_client(tmp_path, with_mock_model=True)
    long_text = " ".join(["climate"] * 600)

    # Default: must reject with HTTP 422 (never silently truncate)
    res_reject = client.post("/api/summarize", json={"text": long_text, "language": "english"})
    assert res_reject.status_code == 422
    assert res_reject.json()["error"]["code"] == "INPUT_TOO_LONG"

    # Opt-in chunking: succeeds across multiple chunks with explicit warning
    res_chunked = client.post(
        "/api/summarize",
        json={"text": long_text, "language": "english", "use_chunking": True},
    )
    assert res_chunked.status_code == 200
    body = res_chunked.json()
    assert body["chunks_used"] >= 2
    assert body["warning"] is not None


@pytest.mark.unit
def test_tokenize_endpoint(tmp_path):
    client = _make_client(tmp_path, with_mock_model=True)
    res = client.post("/api/tokenize", json={"text": "Hello world from Summeriz", "language": "auto"})
    assert res.status_code == 200
    body = res.json()
    assert body["token_count"] > 0
    assert body["detected_language"] == "english"
    assert body["max_input_tokens"] == 512


# --- 3. Negative & Security Tests ---

@pytest.mark.unit
def test_negative_validation_and_degraded_mode_no_path_leak(tmp_path):
    client = _make_client(tmp_path, with_mock_model=False)

    # Empty / whitespace input -> 422
    assert client.post("/api/summarize", json={"text": "   ", "language": "english"}).status_code == 422
    # Unsupported language -> 422
    assert client.post("/api/summarize", json={"text": "Valid text here", "language": "french"}).status_code == 422
    # Missing required field -> 422
    assert client.post("/api/summarize", json={"language": "english"}).status_code == 422

    # Missing model checkpoint -> 503 without leaking Windows/Linux absolute filesystem paths
    r_503 = client.post("/api/summarize", json={"text": "Valid English document text.", "language": "english"})
    assert r_503.status_code == 503
    msg = r_503.json()["error"]["message"]
    assert "C:\\" not in msg and "/tmp/" not in msg

    # CORS header check for GitHub Pages origin
    r_cors = client.options(
        "/api/summarize",
        headers={
            "Origin": "https://mohamed-h-ramadan.github.io",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert r_cors.headers.get("access-control-allow-origin") == "https://mohamed-h-ramadan.github.io"
