"""Main FastAPI application entry point for Summeriz."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app import __version__
from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.summarize import router as summarize_router
from backend.app.core.config import Settings, get_settings
from backend.app.core.exceptions import SummerizError, register_exception_handlers
from backend.app.core.logging import logger, setup_logging
from backend.app.services.model_loader import get_model_manager


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Initialize configs and SentencePiece tokenizers on startup."""
    settings = get_settings()
    setup_logging(settings.log_level)
    manager = get_model_manager()
    try:
        manager.initialize()
    except SummerizError as exc:
        logger.warning(
            "Startup completed in degraded mode (%s): %s",
            exc.code,
            exc.message,
        )
    yield


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Application factory supporting both production runtime and isolated tests."""
    settings = custom_settings or get_settings()

    app = FastAPI(
        title=f"{settings.app_name} API",
        description=(
            "Multilingual abstractive text summarization platform powered by custom-trained "
            "BiLSTM + Bahdanau Attention Seq2Seq models for English, Modern Standard Arabic, "
            "and Egyptian Arabic."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    origins = settings.cors_origin_list
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "Accept", "X-Requested-With"],
        )

    register_exception_handlers(app)

    app.include_router(health_router, prefix="/api")
    app.include_router(summarize_router, prefix="/api")

    if settings.serve_frontend and (settings.frontend_dir / "index.html").is_file():
        app.mount(
            "/",
            StaticFiles(directory=str(settings.frontend_dir), html=True),
            name="frontend",
        )

    return app


app = create_app()
