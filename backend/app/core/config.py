"""Configuration management for Summeriz backend."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]

SUPPORTED_LANGUAGES = ("english", "arabic", "egyptian")

LANGUAGE_METADATA = {
    "english": {
        "name": "English",
        "native_name": "English",
        "direction": "ltr",
        "iso_code": "en",
    },
    "arabic": {
        "name": "Modern Standard Arabic (MSA)",
        "native_name": "العربية الفصحى",
        "direction": "rtl",
        "iso_code": "ar",
    },
    "egyptian": {
        "name": "Egyptian Arabic",
        "native_name": "اللهجة المصرية",
        "direction": "rtl",
        "iso_code": "arz",
    },
}

VARIANT_LABELS = {
    "attention": "BiLSTM + Bahdanau Attention",
    "baseline": "BiLSTM Baseline",
    "attention_v2": "BiLSTM + Bahdanau Attention (v2 Experimental)",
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
    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")

    artifacts_dir: Path = Field(default=PROJECT_ROOT / "outputs", alias="ARTIFACTS_DIR")
    models_dir: Path = Field(default=PROJECT_ROOT / "outputs" / "models", alias="MODELS_DIR")
    tokenizers_dir: Path = Field(
        default=PROJECT_ROOT / "outputs" / "tokenizers", alias="TOKENIZERS_DIR"
    )
    configs_dir: Path = Field(default=PROJECT_ROOT / "outputs" / "configs", alias="CONFIGS_DIR")
    source_dir: Path = Field(default=PROJECT_ROOT / "outputs" / "source", alias="SOURCE_DIR")
    frontend_dir: Path = Field(default=PROJECT_ROOT / "frontend", alias="FRONTEND_DIR")

    device: str = Field(default="auto", alias="DEVICE")
    max_cached_models: int = Field(default=3, ge=1, le=10, alias="MAX_CACHED_MODELS")
    preload_default_models: bool = Field(default=False, alias="PRELOAD_DEFAULT_MODELS")

    default_repetition_penalty: float = Field(
        default=1.35, ge=1.0, le=3.0, alias="DEFAULT_REPETITION_PENALTY"
    )
    default_no_repeat_bigram: bool = Field(default=True, alias="DEFAULT_NO_REPEAT_BIGRAM")
    max_input_chars: int = Field(default=12000, ge=100, le=100000, alias="MAX_INPUT_CHARS")

    serve_frontend: bool = Field(default=True, alias="SERVE_FRONTEND")
    cors_origins: str = Field(
        default="http://localhost:8000,http://127.0.0.1:8000,http://localhost:5500",
        alias="CORS_ORIGINS",
    )

    @field_validator(
        "artifacts_dir",
        "models_dir",
        "tokenizers_dir",
        "configs_dir",
        "source_dir",
        "frontend_dir",
        mode="before",
    )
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

    @property
    def preprocessing_config_path(self) -> Path:
        return self.configs_dir / "preprocessing_config.json"

    @property
    def model_config_path(self) -> Path:
        return self.configs_dir / "model_config.json"

    @property
    def model_architecture_path(self) -> Path:
        return self.source_dir / "model_architecture.py"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
