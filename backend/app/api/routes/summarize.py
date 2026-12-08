"""Summarization and token-counting API routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from backend.app.schemas.request import SummarizeRequest, TokenizeRequest
from backend.app.schemas.response import SummarizeResponse, TokenizeResponse
from backend.app.services.model_loader import ModelManager, get_model_manager
from backend.app.services.summarization_service import SummarizationService

router = APIRouter(prefix="/api", tags=["Summarization"])


def get_summarization_service(
    model_manager: ModelManager = Depends(get_model_manager),
) -> SummarizationService:
    return SummarizationService(model_manager=model_manager)


@router.post(
    "/summarize",
    response_model=SummarizeResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate an abstractive summary in English, MSA Arabic, or Egyptian Arabic",
)
def summarize_text(
    payload: SummarizeRequest,
    service: SummarizationService = Depends(get_summarization_service),
) -> SummarizeResponse:
    return service.summarize(payload)


@router.post(
    "/tokenize",
    response_model=TokenizeResponse,
    status_code=status.HTTP_200_OK,
    summary="Count exact input tokens using the winning model's tokenizer",
)
def count_tokens(
    payload: TokenizeRequest,
    service: SummarizationService = Depends(get_summarization_service),
) -> TokenizeResponse:
    return service.tokenize(payload)
