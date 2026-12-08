"""Response schemas for Summeriz 2.0 API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ApiRootResponse(BaseModel):
    """Response payload for GET /."""

    name: str
    version: str
    status: str
    model: str
    docs_url: str
    health_url: str
    model_info_url: str
    summarize_url: str


class SummarizeResponse(BaseModel):
    """Response payload for POST /api/summarize."""

    success: bool = Field(default=True)
    summary: str = Field(..., description="Generated abstractive summary.")
    language: str = Field(..., description="Resolved language used for generation ('english', 'msa', or 'egyptian').")
    detected_language: str = Field(..., description="Auto-detected language/dialect of the input text.")
    input_tokens: int = Field(..., description="Exact input token count from the mBART-50 tokenizer.")
    summary_tokens: int = Field(..., description="Exact generated summary token count.")
    max_input_tokens: int = Field(..., description="Model single-pass maximum input token limit (512).")
    max_summary_tokens: int = Field(..., description="Configured maximum summary generation tokens (96).")
    compression_ratio: float = Field(..., description="Token reduction percentage: (1 - summary_tokens/input_tokens) * 100.")
    chunks_used: int = Field(default=1, description="Number of encoder chunks processed (1 for single-pass).")
    processing_time_ms: float = Field(..., description="Inference latency in milliseconds.")
    model: str = Field(..., description="Winning Seq2Seq model identifier.")
    warning: Optional[str] = Field(default=None, description="Optional notice (e.g., when chunking was applied).")


class TokenizeResponse(BaseModel):
    """Response payload for POST /api/tokenize."""

    token_count: int
    word_count: int
    char_count: int
    detected_language: str
    max_input_tokens: int
    max_chunked_input_tokens: int
    exceeds_single_pass_limit: bool
    tokenizer_source: str


class DeviceInfo(BaseModel):
    """Runtime compute device metadata."""

    configured_device: str
    active_device: str
    cuda_available: bool
    device_name: str
    precision: str


class HealthResponse(BaseModel):
    """Response payload for GET /health and GET /api/health."""

    status: str
    app_name: str
    version: str
    model_loaded: bool
    tokenizer_loaded: bool
    winning_model: str
    supported_languages: List[str]
    device: DeviceInfo
    detail: Optional[str] = None


class LanguageInfo(BaseModel):
    """Language capability descriptor."""

    id: str
    name: str
    native_name: str
    direction: str
    iso_code: str
    prefix: str


class ModelInfoResponse(BaseModel):
    """Response payload for GET /api/model-info."""

    model_name: str
    architecture: str
    winning_experiment: str
    model_loaded: bool
    tokenizer_loaded: bool
    supported_languages: List[LanguageInfo]
    max_input_tokens: int
    max_summary_tokens: int
    max_chunked_input_tokens: int
    training_sequence_lengths: Dict[str, int]
    generation_config: Dict[str, Any]
    evaluation_summary: Dict[str, Any]
    limitations: List[str]
