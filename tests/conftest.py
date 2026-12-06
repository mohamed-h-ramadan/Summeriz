"""Shared pytest fixtures separating lightweight unit tests from large-artifact integration tests."""

from __future__ import annotations

from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from backend.app.api.routes.summarize import get_summarization_service
from backend.app.core.config import SUPPORTED_LANGUAGES, get_settings
from backend.app.main import create_app
from backend.app.schemas.request import SummarizeRequest
from backend.app.schemas.response import SummarizeResponse


class StubSummarizationService:
    """Lightweight stub service for schema and routing unit tests without loading 204 MB checkpoints."""

    def summarize(self, request: SummarizeRequest) -> SummarizeResponse:
        return SummarizeResponse(
            success=True,
            language=request.language,
            original_text=request.text,
            summary=f"[Stub Summary:{request.language}] {request.text[:40].strip()}",
            processing_time_ms=12.34,
            model="BiLSTM + Bahdanau Attention",
            variant=request.variant,
            input_tokens=18,
            summary_tokens=8,
            max_src_len=128 if request.language == "egyptian" else 400,
            truncated=False,
            warning=None,
        )


@pytest.fixture(scope="session")
def app_client() -> Iterator[TestClient]:
    """TestClient backed by the real FastAPI app (loads configs & lightweight tokenizers on startup)."""
    app = create_app()
    with TestClient(app) as client:
        yield client


@pytest.fixture()
def stub_client() -> Iterator[TestClient]:
    """TestClient overriding SummarizationService so API validation & schema tests run without .pt weights."""
    app = create_app()
    app.dependency_overrides[get_summarization_service] = lambda: StubSummarizationService()
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


@pytest.fixture(scope="session")
def require_checkpoints() -> None:
    """Skip integration test only if .pt model checkpoints have not been installed locally."""
    settings = get_settings()
    missing = [
        str(settings.models_dir / lang / "attention_best.pt")
        for lang in SUPPORTED_LANGUAGES
        if not (settings.models_dir / lang / "attention_best.pt").is_file()
    ]
    if missing:
        pytest.skip(f"Model checkpoints not present on disk: {missing}")
