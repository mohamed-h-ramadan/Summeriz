"""Health and model metadata endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app import __version__
from backend.app.core.config import SUPPORTED_LANGUAGES, Settings, get_settings
from backend.app.schemas.response import (
    DeviceInfo,
    HealthResponse,
    ModelLoadingStatus,
    ModelsResponse,
)
from backend.app.services.model_loader import ModelManager, get_model_manager

router = APIRouter(tags=["System & Models"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check application, device, and model readiness",
)
def get_health(
    settings: Settings = Depends(get_settings),
    model_manager: ModelManager = Depends(get_model_manager),
) -> HealthResponse:
    snapshot = model_manager.get_health_snapshot()
    return HealthResponse(
        status="healthy" if snapshot["ready"] else "degraded",
        app_name=settings.app_name,
        version=__version__,
        available_languages=list(SUPPORTED_LANGUAGES),
        model_loading_status=ModelLoadingStatus(
            ready=snapshot["ready"],
            tokenizers_loaded=snapshot["tokenizers_loaded"],
            cached_models=snapshot["cached_models"],
            max_cached_models=snapshot["max_cached_models"],
            available_checkpoints=snapshot["available_checkpoints"],
            missing_primary_checkpoints=snapshot["missing_primary_checkpoints"],
        ),
        device=DeviceInfo(**snapshot["device"]),
    )


@router.get(
    "/models",
    response_model=ModelsResponse,
    summary="List supported languages, custom Seq2Seq variants, and default settings",
)
def list_models(
    model_manager: ModelManager = Depends(get_model_manager),
) -> ModelsResponse:
    catalog = model_manager.get_models_catalog()
    return ModelsResponse(**catalog)
