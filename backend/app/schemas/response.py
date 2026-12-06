"""Response schemas for Summeriz API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class SummarizeResponse(BaseModel):
    """Response payload for POST /api/summarize."""

    success: bool = Field(default=True)
    language: str = Field(..., description="Selected language identifier.")
    original_text: str = Field(..., description="Original submitted input text.")
    summary: str = Field(..., description="Generated abstractive summary.")
    processing_time_ms: float = Field(..., description="End-to-end model inference duration in milliseconds.")
    model: str = Field(..., description="Human-readable name of the executed model architecture.")
    variant: str = Field(..., description="Checkpoint variant identifier used for generation.")
    input_tokens: int = Field(..., description="Tokenized source length (including language control token).")
    summary_tokens: int = Field(..., description="Number of generated subword tokens.")
    max_src_len: int = Field(..., description="Maximum source token capacity for this model.")
    truncated: bool = Field(default=False, description="True only when allow_truncation=True truncated long input.")
    warning: Optional[str] = Field(default=None, description="Optional user-facing notice (e.g., explicit truncation).")


class DeviceInfo(BaseModel):
    """Runtime compute device metadata."""

    configured_device: str
    active_device: str
    cuda_available: bool
    device_name: str
    fallback_reason: Optional[str] = None


class ModelLoadingStatus(BaseModel):
    """Summary of checkpoint and tokenizer readiness."""

    ready: bool
    tokenizers_loaded: List[str]
    cached_models: List[str]
    max_cached_models: int
    available_checkpoints: Dict[str, List[str]]
    missing_primary_checkpoints: List[str]


class HealthResponse(BaseModel):
    """Response payload for GET /api/health."""

    status: str
    app_name: str
    version: str
    available_languages: List[str]
    model_loading_status: ModelLoadingStatus
    device: DeviceInfo


class LanguageModelInfo(BaseModel):
    """Per-language model and sequence configuration."""

    id: str
    name: str
    native_name: str
    direction: str
    language_token: str
    max_src_len: int
    max_tgt_len: int
    default_variant: str
    available_variants: List[str]


class VariantDetail(BaseModel):
    """Metadata describing a model variant."""

    id: str
    label: str
    use_attention: bool
    is_default: bool
    description: str


class ModelsResponse(BaseModel):
    """Response payload for GET /api/models."""

    available_languages: List[LanguageModelInfo]
    model_architecture: str
    architecture_config: Dict[str, Any]
    available_variants: List[VariantDetail]
    default_model: str
    default_variant: str
    default_inference_settings: Dict[str, Any]
    benchmark_note: str
