"""Request schemas for Summeriz API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.app.core.config import SUPPORTED_LANGUAGES, VARIANT_LABELS, get_settings


class SummarizeRequest(BaseModel):
    """Input payload for POST /api/summarize."""

    model_config = ConfigDict(
        str_strip_whitespace=False,
        extra="forbid",
        json_schema_extra={
            "example": {
                "text": (
                    "Renewable energy investment reached a record high this year as governments "
                    "and private companies accelerated the shift away from fossil fuels."
                ),
                "language": "english",
                "repetition_penalty": 1.35,
                "no_repeat_bigram": True,
            }
        },
    )

    text: str = Field(..., description="Source document text to summarize.")
    language: str = Field(
        ...,
        description="Target summarization language: 'english', 'arabic', or 'egyptian'.",
    )
    repetition_penalty: float = Field(
        default=1.35,
        ge=1.0,
        le=3.0,
        description="Logit penalty factor (>=1.0) applied to previously generated tokens.",
    )
    no_repeat_bigram: bool = Field(
        default=True,
        description="Whether to block repeating 2-grams during greedy decoding.",
    )
    variant: str = Field(
        default="attention",
        description="Model variant: 'attention' (default), 'baseline', or 'attention_v2' (Arabic experimental).",
    )
    allow_truncation: bool = Field(
        default=False,
        description=(
            "If false (default), inputs exceeding the model's max_src_len tokens raise a 422 "
            "validation error instead of silently truncating. If true, input is truncated to "
            "max_src_len and flagged in the response."
        ),
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Input text must not be empty or whitespace only.")
        max_chars = get_settings().max_input_chars
        if len(value) > max_chars:
            raise ValueError(
                f"Input text exceeds maximum character limit ({len(value):,} > {max_chars:,} characters). "
                "Please shorten the text before summarizing."
            )
        return value

    @field_validator("language")
    @classmethod
    def validate_language(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in SUPPORTED_LANGUAGES:
            allowed = ", ".join(SUPPORTED_LANGUAGES)
            raise ValueError(f"Unsupported language '{value}'. Supported values are: {allowed}.")
        return normalized

    @field_validator("variant")
    @classmethod
    def validate_variant(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in VARIANT_LABELS:
            allowed = ", ".join(VARIANT_LABELS.keys())
            raise ValueError(f"Unsupported model variant '{value}'. Supported variants are: {allowed}.")
        return normalized
