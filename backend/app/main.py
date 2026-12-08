"""Main FastAPI application entry point for Summeriz 2.0."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app import __version__
from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.summarize import router as summarize_router
from backend.app.core.config import MODEL_DISPLAY_NAME, Settings, get_settings
from backend.app.core.exceptions import register_exception_handlers
from backend.app.core.logging import setup_logging
from backend.app.schemas.response import ApiRootResponse
from backend.app.services.model_loader import get_model_manager


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Load the winning mBART-large-50 checkpoint once during application startup."""
    settings = get_settings()
    setup_logging(settings.log_level)
    manager = get_model_manager()
    manager.initialize()
    yield


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Application factory supporting production runtime and isolated tests."""
    settings = custom_settings or get_settings()

    app = FastAPI(
        title=f"{settings.app_name} API",
        description=(
            "Multilingual abstractive text summarization API powered by the fine-tuned "
            "facebook/mbart-large-50 Seq2Seq Transformer supporting English, Modern Standard "
            "Arabic (MSA), and Egyptian Arabic."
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

    @app.get("/", response_model=ApiRootResponse, tags=["System & Models"], summary="API root overview")
    def api_root() -> ApiRootResponse:
        manager = get_model_manager()
        return ApiRootResponse(
            name=f"{settings.app_name} API",
            version=__version__,
            status="healthy" if manager.model_loaded else "degraded",
            model=MODEL_DISPLAY_NAME,
            docs_url="/docs",
            health_url="/health",
            model_info_url="/api/model-info",
            summarize_url="/api/summarize",
        )

    app.include_router(health_router)
    app.include_router(summarize_router)

    if settings.serve_frontend and (settings.frontend_dist_dir / "index.html").is_file():
        app.mount(
            "/app",
            StaticFiles(directory=str(settings.frontend_dist_dir), html=True),
            name="frontend",
        )

    return app


app = create_app()
