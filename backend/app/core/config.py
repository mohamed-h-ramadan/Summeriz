"""Configuration management for Summeriz 2.0 FastAPI backend."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]

SUPPORTED_LANGUAGES = ("english", "msa", "egyptian")
LANGUAGE_ALIASES = {
    "en": "english",
    "english": "english",
    "ar": "msa",
    "arabic": "msa",
    "msa": "msa",
    "egy": "egyptian",
    "arz": "egyptian",
    "egyptian": "egyptian",
    "auto": "auto",
}

LANGUAGE_META: Dict[str, Dict[str, str]] = {
    "english": {
        "id": "english",
        "name": "English",
        "native_name": "English",
        "direction": "ltr",
        "iso_code": "en",
        "prefix": "[EN] ",
        "mbart_lang": "en_XX",
    },
    "msa": {
        "id": "msa",
        "name": "Modern Standard Arabic (MSA)",
        "native_name": "العربية الفصحى",
        "direction": "rtl",
        "iso_code": "ar",
        "prefix": "[MSA] ",
        "mbart_lang": "ar_AR",
    },
    "egyptian": {
        "id": "egyptian",
        "name": "Egyptian Arabic",
        "native_name": "اللهجة المصرية",
        "direction": "rtl",
        "iso_code": "arz",
        "prefix": "[EGY] ",
        "mbart_lang": "ar_AR",
    },
}

WINNING_EXPERIMENT_ID = "exp2_l4_scaled_22k_lr25e5_d015"
MODEL_DISPLAY_NAME = f"facebook/mbart-large-50 ({WINNING_EXPERIMENT_ID})"
MODEL_ARCHITECTURE = "mBART-large-50 Encoder-Decoder Seq2Seq Transformer (610.9M params)"

# Verified independent test results from Google Colab L4 evaluation (970 unseen samples)
VERIFIED_L4_EVALUATION = {
    "winning_experiment": WINNING_EXPERIMENT_ID,
    "training_hardware": "Google Colab NVIDIA L4 GPU (22.03 GB VRAM, native BF16)",
    "training_samples": 21898,
    "best_epoch": 3,
    "test_results": {
        "english": {"samples": 300, "rouge1": 34.02, "rouge2": 12.45, "rougeL": 26.95, "repetition_3gram_pct": 0.0, "novel_words_pct": 16.7, "compression_ratio": 0.059},
        "msa": {"samples": 300, "rouge1": 27.27, "rouge2": 11.73, "rougeL": 23.54, "repetition_3gram_pct": 0.0, "novel_words_pct": 24.1, "compression_ratio": 0.064},
        "egyptian": {"samples": 370, "rouge1": 35.11, "rouge2": 15.46, "rougeL": 31.28, "repetition_3gram_pct": 0.0, "novel_words_pct": 20.8, "compression_ratio": 0.417},
    },
}


def _resolve_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


class Settings(BaseSettings):
    """Environment-driven application settings."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = Field(default="Summeriz", alias="APP_NAME")
    app_env: str = Field(default="production", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")

    model_path: Path = Field(
        default=PROJECT_ROOT / "artifacts" / "best_model",
        alias="MODEL_PATH",
    )
    frontend_dist_dir: Path = Field(
        default=PROJECT_ROOT / "frontend" / "dist",
        alias="FRONTEND_DIST_DIR",
    )

    device: str = Field(default="auto", alias="DEVICE")
    max_input_tokens: int = Field(default=512, ge=64, le=1024, alias="MAX_INPUT_TOKENS")
    max_summary_tokens: int = Field(default=96, ge=16, le=256, alias="MAX_SUMMARY_TOKENS")
    max_chunked_input_tokens: int = Field(default=2048, ge=512, le=4096, alias="MAX_CHUNKED_INPUT_TOKENS")
    chunk_size_tokens: int = Field(default=450, ge=128, le=512, alias="CHUNK_SIZE_TOKENS")
    chunk_overlap_tokens: int = Field(default=50, ge=0, le=128, alias="CHUNK_OVERLAP_TOKENS")
    max_input_chars: int = Field(default=25000, ge=100, le=100000, alias="MAX_INPUT_CHARS")

    default_num_beams: int = Field(default=4, ge=1, le=8, alias="DEFAULT_NUM_BEAMS")
    default_repetition_penalty: float = Field(default=1.15, ge=1.0, le=2.5, alias="DEFAULT_REPETITION_PENALTY")
    default_no_repeat_ngram_size: int = Field(default=3, ge=0, le=6, alias="DEFAULT_NO_REPEAT_NGRAM_SIZE")
    default_length_penalty: float = Field(default=1.0, ge=0.5, le=2.0, alias="DEFAULT_LENGTH_PENALTY")

    serve_frontend: bool = Field(default=False, alias="SERVE_FRONTEND")
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173,http://localhost:8080,http://127.0.0.1:8080",
        alias="CORS_ORIGINS",
    )

    @field_validator("model_path", "frontend_dist_dir", mode="before")
    @classmethod
    def _normalize_paths(cls, v: str | Path) -> Path:
        return _resolve_path(v)

    @field_validator("device", mode="before")
    @classmethod
    def _validate_device(cls, v: str) -> str:
        normalized = str(v).strip().lower()
        if normalized not in {"auto", "cpu", "cuda"}:
            raise ValueError("DEVICE must be one of: auto, cpu, cuda")
        return normalized

    @property
    def cors_origin_list(self) -> List[str]:
        raw = self.cors_origins.strip()
        if not raw:
            return []
        return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
