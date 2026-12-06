"""Lightweight API, validation, and schema tests (do not load 204 MB .pt checkpoints)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.mark.unit
def test_health_endpoint(stub_client: TestClient) -> None:
    resp = stub_client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()

    assert body["app_name"] == "Summeriz"
    assert body["status"] in {"healthy", "degraded"}
    assert body["available_languages"] == ["english", "arabic", "egyptian"]
    assert "ar_spm.model" in body["model_loading_status"]["tokenizers_loaded"]
    assert "en_spm.model" in body["model_loading_status"]["tokenizers_loaded"]
    assert body["device"]["active_device"] in {"cpu", "cuda"}


@pytest.mark.unit
def test_supported_languages_and_models_catalog(stub_client: TestClient) -> None:
    resp = stub_client.get("/api/models")
    assert resp.status_code == 200
    body = resp.json()

    assert body["default_model"] == "BiLSTM + Bahdanau Attention"
    assert body["default_variant"] == "attention"
    assert body["default_inference_settings"] == {
        "repetition_penalty": 1.35,
        "no_repeat_bigram": True,
    }
    assert "mT5_multilingual_XLSum" in body["benchmark_note"]

    by_id = {lang["id"]: lang for lang in body["available_languages"]}
    assert set(by_id.keys()) == {"english", "arabic", "egyptian"}

    assert by_id["english"]["max_src_len"] == 400
    assert by_id["english"]["max_tgt_len"] == 64
    assert by_id["english"]["language_token"] == "<SUM_EN>"

    assert by_id["arabic"]["max_src_len"] == 400
    assert by_id["arabic"]["max_tgt_len"] == 64
    assert by_id["arabic"]["direction"] == "rtl"
    assert by_id["arabic"]["language_token"] == "<SUM_AR>"

    assert by_id["egyptian"]["max_src_len"] == 128
    assert by_id["egyptian"]["max_tgt_len"] == 48
    assert by_id["egyptian"]["direction"] == "rtl"
    assert by_id["egyptian"]["language_token"] == "<SUM_EG>"


@pytest.mark.unit
@pytest.mark.parametrize("bad_lang", ["french", "spanish", "en", ""])
def test_invalid_language_rejected(stub_client: TestClient, bad_lang: str) -> None:
    resp = stub_client.post(
        "/api/summarize",
        json={"text": "Valid sample input text for testing.", "language": bad_lang},
    )
    assert resp.status_code == 422
    body = resp.json()
    assert body["success"] is False
    assert "error" in body


@pytest.mark.unit
@pytest.mark.parametrize("empty_text", ["", "   ", "\n\t  "])
def test_empty_input_rejected(stub_client: TestClient, empty_text: str) -> None:
    resp = stub_client.post(
        "/api/summarize",
        json={"text": empty_text, "language": "english"},
    )
    assert resp.status_code == 422
    body = resp.json()
    assert body["success"] is False
    assert "empty" in body["error"]["message"].lower()


@pytest.mark.unit
def test_html_only_input_rejected_after_normalization(app_client: TestClient) -> None:
    resp = app_client.post(
        "/api/summarize",
        json={"text": "<div>   <span>\u200b</span> </div>", "language": "english"},
    )
    assert resp.status_code == 422
    body = resp.json()
    assert body["success"] is False


@pytest.mark.unit
def test_oversized_character_input_rejected(stub_client: TestClient) -> None:
    huge_text = "word " * 3000  # 15,000 chars > default 12,000 limit
    resp = stub_client.post(
        "/api/summarize",
        json={"text": huge_text, "language": "english"},
    )
    assert resp.status_code == 422
    body = resp.json()
    assert body["success"] is False
    assert "maximum character limit" in body["error"]["message"].lower()


@pytest.mark.unit
def test_invalid_repetition_penalty_and_variant_rejected(stub_client: TestClient) -> None:
    resp_pen = stub_client.post(
        "/api/summarize",
        json={"text": "Some valid text.", "language": "english", "repetition_penalty": 0.4},
    )
    assert resp_pen.status_code == 422

    resp_var = stub_client.post(
        "/api/summarize",
        json={"text": "Some valid text.", "language": "english", "variant": "transformer"},
    )
    assert resp_var.status_code == 422


@pytest.mark.unit
def test_summarize_response_schema_contract(stub_client: TestClient) -> None:
    original = "Solar and wind projects accounted for seventy percent of newly added capacity."
    resp = stub_client.post(
        "/api/summarize",
        json={
            "text": original,
            "language": "english",
            "repetition_penalty": 1.35,
            "no_repeat_bigram": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    required_keys = {
        "success",
        "language",
        "original_text",
        "summary",
        "processing_time_ms",
        "model",
        "variant",
        "input_tokens",
        "summary_tokens",
        "max_src_len",
        "truncated",
    }
    assert required_keys.issubset(body.keys())
    assert body["success"] is True
    assert body["language"] == "english"
    assert body["original_text"] == original
    assert isinstance(body["summary"], str) and len(body["summary"]) > 0
    assert isinstance(body["processing_time_ms"], float)
    assert body["model"] == "BiLSTM + Bahdanau Attention"


@pytest.mark.unit
def test_frontend_static_index_served(stub_client: TestClient) -> None:
    resp = stub_client.get("/")
    assert resp.status_code == 200
    html_text = resp.text
    assert "Summeriz" in html_text
    assert "العربية الفصحى" in html_text
    assert "اللهجة المصرية" in html_text
