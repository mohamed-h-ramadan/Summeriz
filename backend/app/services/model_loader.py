"""Singleton model and tokenizer lifecycle manager for the winning mBART-large-50 checkpoint."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from backend.app.core.config import (
    LANGUAGE_META,
    MODEL_ARCHITECTURE,
    MODEL_DISPLAY_NAME,
    SUPPORTED_LANGUAGES,
    VERIFIED_L4_EVALUATION,
    WINNING_EXPERIMENT_ID,
    Settings,
    get_settings,
)
from backend.app.core.exceptions import ModelUnavailableError
from backend.app.core.logging import logger

REQUIRED_WEIGHT_FILE = "model.safetensors"


def _has_complete_checkpoint(model_dir: Path) -> bool:
    """Verify the local checkpoint directory contains config.json and model.safetensors."""
    if not model_dir.is_dir():
        return False
    has_config = (model_dir / "config.json").is_file()
    has_weights = (model_dir / REQUIRED_WEIGHT_FILE).is_file()
    return has_config and has_weights


class ModelManager:
    """Thread-safe singleton loader for the winning fine-tuned mBART-large-50 Seq2Seq model."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.RLock()
        self._model: Any = None
        self._tokenizer: Any = None
        self._tokenizer_source: str = "unavailable"
        self._load_error: Optional[str] = None

        self.device, self.device_name, self.amp_dtype, self.precision_label = self._resolve_device()

    def _resolve_device(self) -> tuple[torch.device, str, Optional[torch.dtype], str]:
        requested = self.settings.device
        cuda_ok = torch.cuda.is_available()

        if requested in ("auto", "cuda") and cuda_ok:
            try:
                _ = torch.zeros(1, device="cuda")
                name = torch.cuda.get_device_name(0)
                if torch.cuda.is_bf16_supported():
                    return torch.device("cuda"), name, torch.bfloat16, "bf16"
                return torch.device("cuda"), name, torch.float16, "fp16"
            except Exception as exc:
                logger.warning("CUDA probe failed (%s); falling back to CPU.", exc)

        return torch.device("cpu"), "CPU", None, "fp32"

    @property
    def model_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    @property
    def tokenizer_loaded(self) -> bool:
        return self._tokenizer is not None

    @property
    def tokenizer_source(self) -> str:
        return self._tokenizer_source

    def initialize(self) -> None:
        """Load the winning checkpoint and tokenizer once at application startup."""
        with self._lock:
            model_dir = self.settings.model_path
            if not _has_complete_checkpoint(model_dir):
                self._load_error = (
                    "Winning model checkpoint artifacts are not present in the configured artifact volume. "
                    "Place the Google Drive best_model directory into artifacts/best_model and restart."
                )
                logger.warning("Model checkpoint not found at configured MODEL_PATH; starting in degraded mode.")
                return

            try:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                logger.info("Loading winning Seq2Seq tokenizer and model.safetensors from local artifact directory...")
                self._tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
                self._tokenizer_source = "winning_checkpoint_tokenizer"

                load_kwargs: Dict[str, Any] = {"local_files_only": True}
                if self.amp_dtype is not None and self.device.type == "cuda":
                    load_kwargs["dtype"] = self.amp_dtype

                self._model = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir), **load_kwargs)
                self._model.tie_weights()

                if getattr(self._model, "generation_config", None) is not None:
                    self._model.generation_config.max_length = None

                self._model.to(self.device)
                self._model.eval()
                self._load_error = None
                logger.info(
                    "Successfully loaded %s (%s) on %s (%s).",
                    MODEL_DISPLAY_NAME,
                    REQUIRED_WEIGHT_FILE,
                    self.device_name,
                    self.precision_label,
                )
            except Exception as exc:
                self._model = None
                self._load_error = f"Failed to load winning model checkpoint: {type(exc).__name__}"
                logger.exception("Error loading model checkpoint: %s", exc)

    def get_model_and_tokenizer(self) -> tuple[Any, Any]:
        """Return the loaded (model, tokenizer) pair or raise HTTP 503."""
        if not self.model_loaded:
            raise ModelUnavailableError(
                self._load_error
                or "The winning summarization model is not loaded. Verify model artifacts and restart."
            )
        return self._model, self._tokenizer

    def count_tokens(self, text: str, language: str) -> tuple[int, str]:
        """Return exact token count using the loaded mBART-50 tokenizer (or honest word-based fallback if degraded)."""
        if not text.strip():
            return 0, self._tokenizer_source

        if self._tokenizer is not None:
            with self._lock:
                meta = LANGUAGE_META[language]
                self._tokenizer.src_lang = meta["mbart_lang"]
                ids = self._tokenizer.encode(meta["prefix"] + text, add_special_tokens=True)
                return len(ids), self._tokenizer_source

        # Fallback estimate ONLY when checkpoint artifacts are absent (clearly tagged as estimate)
        words = len(text.split())
        fertility = 1.41 if language == "english" else (1.71 if language == "msa" else 1.90)
        return max(1, int(round(words * fertility))) + 3, "fertility_estimate_checkpoint_missing"

    def get_device_info(self) -> Dict[str, Any]:
        return {
            "configured_device": self.settings.device,
            "active_device": self.device.type,
            "cuda_available": torch.cuda.is_available(),
            "device_name": self.device_name,
            "precision": self.precision_label,
        }

    def get_health_snapshot(self) -> Dict[str, Any]:
        return {
            "status": "healthy" if self.model_loaded else "degraded",
            "model_loaded": self.model_loaded,
            "tokenizer_loaded": self.tokenizer_loaded,
            "winning_model": MODEL_DISPLAY_NAME,
            "supported_languages": list(SUPPORTED_LANGUAGES),
            "device": self.get_device_info(),
            "detail": None if self.model_loaded else self._load_error,
        }

    def get_model_info(self) -> Dict[str, Any]:
        s = self.settings
        return {
            "model_name": MODEL_DISPLAY_NAME,
            "architecture": MODEL_ARCHITECTURE,
            "winning_experiment": WINNING_EXPERIMENT_ID,
            "model_loaded": self.model_loaded,
            "tokenizer_loaded": self.tokenizer_loaded,
            "supported_languages": [
                {
                    "id": LANGUAGE_META[lang]["id"],
                    "name": LANGUAGE_META[lang]["name"],
                    "native_name": LANGUAGE_META[lang]["native_name"],
                    "direction": LANGUAGE_META[lang]["direction"],
                    "iso_code": LANGUAGE_META[lang]["iso_code"],
                    "prefix": LANGUAGE_META[lang]["prefix"].strip(),
                }
                for lang in SUPPORTED_LANGUAGES
            ],
            "max_input_tokens": s.max_input_tokens,
            "max_summary_tokens": s.max_summary_tokens,
            "max_chunked_input_tokens": s.max_chunked_input_tokens,
            "training_sequence_lengths": {
                "encoder_max_tokens": s.max_input_tokens,
                "decoder_max_tokens": s.max_summary_tokens,
            },
            "generation_config": {
                "num_beams": s.default_num_beams,
                "no_repeat_ngram_size": s.default_no_repeat_ngram_size,
                "repetition_penalty": s.default_repetition_penalty,
                "length_penalty": s.default_length_penalty,
                "early_stopping": True,
            },
            "evaluation_summary": VERIFIED_L4_EVALUATION,
            "limitations": [
                f"Single-pass encoder input limit is {s.max_input_tokens} tokens; inputs above this require explicit chunking (up to {s.max_chunked_input_tokens} tokens) or shortening.",
                f"Maximum generated summary length is {s.max_summary_tokens} tokens.",
                "Egyptian Arabic training corpus contains shorter passages (median 47 words) than English/MSA news articles.",
                "Abstractive generation may occasionally exhibit minor factual or temporal drift on complex multi-entity documents.",
            ],
        }


_manager_instance: Optional[ModelManager] = None
_manager_lock = threading.Lock()


def get_model_manager() -> ModelManager:
    global _manager_instance
    if _manager_instance is None:
        with _manager_lock:
            if _manager_instance is None:
                _manager_instance = ModelManager()
    return _manager_instance


def reset_model_manager(custom_settings: Optional[Settings] = None) -> ModelManager:
    global _manager_instance
    with _manager_lock:
        _manager_instance = ModelManager(settings=custom_settings)
    return _manager_instance
