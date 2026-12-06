"""Integration tests executing real checkpoint loading and multilingual Seq2Seq inference."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import PROJECT_ROOT, Settings
from backend.app.core.exceptions import ArtifactMissingError
from backend.app.services.model_loader import ModelManager

LIVE_TEST_FIXTURE = PROJECT_ROOT / "outputs" / "predictions" / "live_inference_test.json"


@pytest.mark.integration
def test_checkpoint_loading_and_lru_cache_eviction(require_checkpoints: None) -> None:
    settings = Settings(MAX_CACHED_MODELS=2, PRELOAD_DEFAULT_MODELS=False)
    manager = ModelManager(settings=settings)
    manager.initialize()

    en_bundle = manager.get_model("english", "attention")
    assert en_bundle.use_attention is True
    assert en_bundle.max_src_len == 400
    assert en_bundle.max_tgt_len == 64

    ar_bundle = manager.get_model("arabic", "attention")
    assert ar_bundle.use_attention is True
    assert list(manager._model_cache.keys()) == [("english", "attention"), ("arabic", "attention")]

    # Touch English so Arabic becomes least-recently-used, then load Egyptian -> Arabic must be evicted
    _ = manager.get_model("english", "attention")
    eg_bundle = manager.get_model("egyptian", "attention")
    assert eg_bundle.max_src_len == 128
    assert eg_bundle.max_tgt_len == 48
    assert list(manager._model_cache.keys()) == [("english", "attention"), ("egyptian", "attention")]


@pytest.mark.integration
def test_missing_checkpoint_raises_artifact_missing_error(tmp_path: Path) -> None:
    custom_settings = Settings(MODELS_DIR=tmp_path / "empty_models", PRELOAD_DEFAULT_MODELS=False)
    manager = ModelManager(settings=custom_settings)
    manager.initialize()

    with pytest.raises(ArtifactMissingError) as exc_info:
        manager.get_model("english", "attention")
    assert "attention_best.pt" in exc_info.value.message


@pytest.mark.integration
@pytest.mark.parametrize("language", ["english", "arabic", "egyptian"])
def test_real_inference_per_language_matches_golden_outputs(
    require_checkpoints: None,
    app_client: TestClient,
    language: str,
) -> None:
    golden = json.loads(LIVE_TEST_FIXTURE.read_text(encoding="utf-8"))[language]

    resp = app_client.post(
        "/api/summarize",
        json={
            "text": golden["input"],
            "language": language,
            "repetition_penalty": 1.35,
            "no_repeat_bigram": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["success"] is True
    assert body["language"] == language
    assert body["original_text"] == golden["input"]
    assert body["summary"] == golden["anti_repetition_summary"]
    assert body["model"] == "BiLSTM + Bahdanau Attention"
    assert body["variant"] == "attention"
    assert body["processing_time_ms"] > 0
    assert body["truncated"] is False


@pytest.mark.integration
def test_baseline_variant_real_inference(
    require_checkpoints: None,
    app_client: TestClient,
) -> None:
    resp = app_client.post(
        "/api/summarize",
        json={
            "text": (
                "Renewable energy investment reached a record high this year as governments "
                "and private companies accelerated the shift away from fossil fuels."
            ),
            "language": "english",
            "variant": "baseline",
            "repetition_penalty": 1.35,
            "no_repeat_bigram": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["model"] == "BiLSTM Baseline"
    assert body["variant"] == "baseline"
    assert len(body["summary"].strip()) > 0


@pytest.mark.integration
def test_long_input_no_silent_truncation_and_explicit_truncation(
    require_checkpoints: None,
    app_client: TestClient,
) -> None:
    # Egyptian model max_src_len is 128 tokens; repeat passage to exceed 128 subword tokens
    long_egyptian = (
        "ناس كتير دلوقتي بقت بتعتمد على الشغل الأونلاين من البيت عشان يوفروا وقت المواصلات "
        "ومصاريف التنقل اليومية مع الزحمة الموجودة طول اليوم. "
    ) * 6

    # Default allow_truncation=False must NOT silently truncate; it must return HTTP 422
    rejected = app_client.post(
        "/api/summarize",
        json={"text": long_egyptian, "language": "egyptian"},
    )
    assert rejected.status_code == 422
    err_body = rejected.json()
    assert err_body["success"] is False
    assert err_body["error"]["code"] == "INPUT_TOO_LONG"
    assert err_body["error"]["details"]["max_src_len"] == 128

    # Explicit allow_truncation=True must succeed and surface truncated=True + warning
    accepted = app_client.post(
        "/api/summarize",
        json={"text": long_egyptian, "language": "egyptian", "allow_truncation": True},
    )
    assert accepted.status_code == 200
    ok_body = accepted.json()
    assert ok_body["truncated"] is True
    assert ok_body["input_tokens"] == 128
    assert ok_body["warning"] is not None and "128" in ok_body["warning"]
