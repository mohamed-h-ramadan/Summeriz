"""Request schemas for Summeriz 2.0 API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.app.core.config import LANGUAGE_ALIASES, get_settings


class SummarizeRequest(BaseModel):
    """Input payload for POST /api/summarize."""

    model_config = ConfigDict(
        str_strip_whitespace=False,
        extra="forbid",
        json_schema_extra={
            "example": {
                "text": (
                    "Renewable energy adoption across Europe accelerated sharply over the past five years "
                    "as governments responded to rising electricity prices, energy security concerns, and "
                    "legally binding climate targets."
                ),
                "language": "auto",
                "num_beams": 4,
                "max_summary_tokens": 96,
                "use_chunking": False,
            }
        },
    )

    text: str = Field(..., description="Source document text to summarize.")
    language: str = Field(
        default="auto",
        description="Target language: 'auto', 'english', 'msa' (or 'arabic'), or 'egyptian'.",
    )
    num_beams: int = Field(
        default=4,
        ge=1,
        le=6,
        description="Beam search width for abstractive decoding.",
    )
    max_summary_tokens: int = Field(
        default=96,
        ge=16,
        le=128,
        description="Maximum number of summary tokens to generate (decoder limit).",
    )
    repetition_penalty: float = Field(
        default=1.15,
        ge=1.0,
        le=2.5,
        description="Penalty factor (>= 1.0) discouraging repetitive token generation.",
    )
    use_chunking: bool = Field(
        default=False,
        description=(
            "If false (default), inputs exceeding max_input_tokens (512) return HTTP 422 "
            "instead of silently truncating. If true, enables 2-stage overlapping chunking "
            "up to max_chunked_input_tokens (2,048)."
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
                f"Input text exceeds maximum character limit ({len(value):,} > {max_chars:,}). "
                "Please shorten the input."
            )
        return value

    @field_validator("language")
    @classmethod
    def validate_language(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in LANGUAGE_ALIASES:
            raise ValueError(
                f"Unsupported language '{value}'. Supported values: auto, english, msa, arabic, egyptian."
            )
        return LANGUAGE_ALIASES[normalized]


class TokenizeRequest(BaseModel):
    """Input payload for POST /api/tokenize."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(default="", description="Text to count tokens for using the actual model tokenizer.")
    language: str = Field(default="auto", description="Language hint ('auto', 'english', 'msa', 'egyptian').")

    @field_validator("language")
    @classmethod
    def validate_language(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in LANGUAGE_ALIASES:
            raise ValueError(f"Unsupported language '{value}'.")
        return LANGUAGE_ALIASES[normalized]
