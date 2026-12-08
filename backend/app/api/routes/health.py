"""Health and model metadata endpoints for Summeriz 2.0."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app import __version__
from backend.app.core.config import Settings, get_settings
from backend.app.schemas.response import DeviceInfo, HealthResponse, ModelInfoResponse
from backend.app.services.model_loader import ModelManager, get_model_manager

router = APIRouter(tags=["System & Models"])


def _build_health(settings: Settings, model_manager: ModelManager) -> HealthResponse:
    snap = model_manager.get_health_snapshot()
    return HealthResponse(
        status=snap["status"],
        app_name=settings.app_name,
        version=__version__,
        model_loaded=snap["model_loaded"],
        tokenizer_loaded=snap["tokenizer_loaded"],
        winning_model=snap["winning_model"],
        supported_languages=snap["supported_languages"],
        device=DeviceInfo(**snap["device"]),
        detail=snap["detail"],
    )


@router.get("/health", response_model=HealthResponse, summary="Backend and model readiness")
def get_health(
    settings: Settings = Depends(get_settings),
    model_manager: ModelManager = Depends(get_model_manager),
) -> HealthResponse:
    return _build_health(settings, model_manager)


@router.get("/api/health", response_model=HealthResponse, summary="Backend and model readiness (API prefix)")
def get_api_health(
    settings: Settings = Depends(get_settings),
    model_manager: ModelManager = Depends(get_model_manager),
) -> HealthResponse:
    return _build_health(settings, model_manager)


@router.get(
    "/api/model-info",
    response_model=ModelInfoResponse,
    summary="Winning Seq2Seq model metadata, limits, and verified L4 evaluation metrics",
)
def get_model_info(
    model_manager: ModelManager = Depends(get_model_manager),
) -> ModelInfoResponse:
    return ModelInfoResponse(**model_manager.get_model_info())


@router.get(
    "/api/models",
    response_model=ModelInfoResponse,
    summary="Alias for /api/model-info",
)
def get_models_alias(
    model_manager: ModelManager = Depends(get_model_manager),
) -> ModelInfoResponse:
    return ModelInfoResponse(**model_manager.get_model_info())
