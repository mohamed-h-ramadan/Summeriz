"""Thread-safe model and tokenizer loader with LRU checkpoint caching."""

from __future__ import annotations

import importlib.util
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type

import sentencepiece as spm
import torch
import torch.nn as nn

from backend.app.core.config import (
    LANGUAGE_METADATA,
    SUPPORTED_LANGUAGES,
    VARIANT_LABELS,
    Settings,
    get_settings,
)
from backend.app.core.exceptions import ArtifactMissingError, InputValidationError, ModelLoadError
from backend.app.core.logging import logger

CHECKPOINT_FILENAMES: Dict[str, str] = {
    "attention": "attention_best.pt",
    "baseline": "baseline_best.pt",
    "attention_v2": "attention_v2_best.pt",
}


@dataclass(frozen=True)
class LoadedModelBundle:
    """Container holding an instantiated Seq2Seq model and its checkpoint metadata."""

    language: str
    variant: str
    label: str
    model: nn.Module
    use_attention: bool
    max_src_len: int
    max_tgt_len: int
    model_config: Dict[str, Any]
    checkpoint_path: Path


class ModelManager:
    """Manages configuration, SentencePiece tokenizers, device resolution, and Seq2Seq checkpoints."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.RLock()

        self.device, self.device_name, self.fallback_reason = self._resolve_device(
            self.settings.device
        )

        self.preprocessing_config: Dict[str, Any] = {}
        self.base_model_config: Dict[str, Any] = {}
        self._model_cls: Optional[Type[nn.Module]] = None

        # Keyed by resolved tokenizer file path so Arabic & Egyptian share one SPM instance
        self._tokenizers_by_path: Dict[Path, spm.SentencePieceProcessor] = {}
        self._language_tokenizers: Dict[str, spm.SentencePieceProcessor] = {}

        # Bounded LRU cache keyed by (language, variant)
        self._model_cache: OrderedDict[Tuple[str, str], LoadedModelBundle] = OrderedDict()
        self._initialized = False

    def initialize(self) -> None:
        """Load JSON configs, model architecture class, tokenizers, and optional preloaded weights."""
        with self._lock:
            if self._initialized:
                return

            self.preprocessing_config = self._load_json_config(
                self.settings.preprocessing_config_path, "preprocessing_config.json"
            )
            self.base_model_config = self._load_json_config(
                self.settings.model_config_path, "model_config.json"
            )
            self._model_cls = self._load_architecture_class(self.settings.model_architecture_path)
            self._load_tokenizers()
            self._initialized = True

            logger.info(
                "ModelManager initialized on device=%s (%s), max_cached_models=%d",
                self.device.type,
                self.device_name,
                self.settings.max_cached_models,
            )

            if self.settings.preload_default_models:
                for lang in SUPPORTED_LANGUAGES:
                    ckpt_path = self.get_checkpoint_path(lang, "attention")
                    if ckpt_path.is_file():
                        self.get_model(lang, "attention")

    @staticmethod
    def _resolve_device(configured_device: str) -> Tuple[torch.device, str, Optional[str]]:
        """Safely resolve execution device with a real tensor kernel check on CUDA."""
        req = configured_device.strip().lower()
        if req == "cpu":
            return torch.device("cpu"), "CPU", None

        cuda_avail = torch.cuda.is_available()
        if not cuda_avail:
            if req == "cuda":
                raise ModelLoadError(
                    "DEVICE='cuda' was requested, but PyTorch CUDA is not available on this host."
                )
            return torch.device("cpu"), "CPU", "CUDA unavailable in current PyTorch runtime; using CPU."

        # Smoke-test a tiny kernel to catch legacy GPUs (e.g., CC 5.0) unsupported by modern CUDA wheels
        try:
            gpu_name = torch.cuda.get_device_name(0)
            probe = torch.zeros(1, device="cuda") + 1.0
            _ = float(probe.item())
            return torch.device("cuda"), gpu_name, None
        except Exception as exc:
            if req == "cuda":
                raise ModelLoadError(
                    f"CUDA device detected but failed kernel execution test: {exc}"
                ) from exc
            reason = f"CUDA kernel check failed ({exc.__class__.__name__}); safely fell back to CPU."
            logger.warning(reason)
            return torch.device("cpu"), "CPU", reason

    @staticmethod
    def _load_json_config(path: Path, label: str) -> Dict[str, Any]:
        if not path.is_file():
            raise ArtifactMissingError(
                f"Required configuration file '{label}' is missing at expected path: {path}",
                details={"missing_file": str(path)},
            )
        try:
            with path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to parse configuration file '{label}': {exc}",
                details={"file": str(path)},
            ) from exc

    @staticmethod
    def _load_architecture_class(arch_path: Path) -> Type[nn.Module]:
        """Import Seq2SeqSummarizer directly from outputs/source/model_architecture.py."""
        if not arch_path.is_file():
            raise ArtifactMissingError(
                f"Model architecture source file is missing at expected path: {arch_path}",
                details={"missing_file": str(arch_path)},
            )
        try:
            spec = importlib.util.spec_from_file_location("summeriz_model_architecture", arch_path)
            if spec is None or spec.loader is None:
                raise ModelLoadError(f"Could not create module spec from {arch_path}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            model_cls = getattr(module, "Seq2SeqSummarizer", None)
            if model_cls is None:
                raise ModelLoadError(
                    f"'Seq2SeqSummarizer' class not found in {arch_path}"
                )
            return model_cls
        except ArtifactMissingError:
            raise
        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError(
                f"Error importing model architecture from {arch_path}: {exc}"
            ) from exc

    def _resolve_tokenizer_path(self, language: str) -> Path:
        tok_map = self.preprocessing_config.get("tokenizers", {})
        rel_or_name = tok_map.get(language)
        if not rel_or_name:
            raise InputValidationError(f"No tokenizer configured for language '{language}'.")

        # Prefer configured TOKENIZERS_DIR + basename so custom paths work seamlessly
        candidate = self.settings.tokenizers_dir / Path(rel_or_name).name
        if candidate.is_file():
            return candidate.resolve()

        fallback = (self.settings.artifacts_dir.parent / rel_or_name).resolve()
        if fallback.is_file():
            return fallback

        raise ArtifactMissingError(
            f"Tokenizer model for '{language}' is missing at expected path: {candidate}",
            details={"language": language, "missing_file": str(candidate)},
        )

    def _load_tokenizers(self) -> None:
        for lang in SUPPORTED_LANGUAGES:
            tok_path = self._resolve_tokenizer_path(lang)
            if tok_path not in self._tokenizers_by_path:
                processor = spm.SentencePieceProcessor()
                if not processor.Load(str(tok_path)):
                    raise ModelLoadError(
                        f"SentencePiece failed to load tokenizer at {tok_path}",
                        details={"file": str(tok_path)},
                    )
                self._tokenizers_by_path[tok_path] = processor
            self._language_tokenizers[lang] = self._tokenizers_by_path[tok_path]

    def get_tokenizer(self, language: str) -> spm.SentencePieceProcessor:
        if not self._initialized:
            self.initialize()
        if language not in self._language_tokenizers:
            raise InputValidationError(f"Unsupported language '{language}'.")
        return self._language_tokenizers[language]

    def get_language_token_info(self, language: str) -> Tuple[str, int]:
        """Return (language_token_str, token_id) for the given language."""
        if not self._initialized:
            self.initialize()
        lang_tokens = self.preprocessing_config.get("language_tokens", {})
        tok_str = lang_tokens.get(language)
        if not tok_str:
            raise ModelLoadError(f"Missing language control token in preprocessing_config for '{language}'.")
        sp = self.get_tokenizer(language)
        tok_id = int(sp.piece_to_id(tok_str))
        unk_id = int(self.preprocessing_config.get("special_tokens", {}).get("UNK", 1))
        if tok_id == unk_id:
            raise ModelLoadError(
                f"Language token '{tok_str}' resolved to UNK in tokenizer for '{language}'."
            )
        return tok_str, tok_id

    def get_special_tokens(self) -> Dict[str, int]:
        if not self._initialized:
            self.initialize()
        specials = self.preprocessing_config.get("special_tokens", {})
        return {
            "PAD": int(specials.get("PAD", 0)),
            "UNK": int(specials.get("UNK", 1)),
            "BOS": int(specials.get("BOS", 2)),
            "EOS": int(specials.get("EOS", 3)),
        }

    def get_seq_limits(self, language: str, variant: str = "attention") -> Tuple[int, int]:
        """Read sequence limits from cached checkpoint if loaded, else preprocessing_config.json."""
        if not self._initialized:
            self.initialize()
        key = (language, variant)
        if key in self._model_cache:
            bundle = self._model_cache[key]
            return bundle.max_src_len, bundle.max_tgt_len

        cfg_limits = self.preprocessing_config.get("seq_limits", {}).get(language)
        if not cfg_limits:
            raise InputValidationError(f"No sequence limits configured for language '{language}'.")
        return int(cfg_limits["max_src_len"]), int(cfg_limits["max_tgt_len"])

    def get_checkpoint_path(self, language: str, variant: str = "attention") -> Path:
        filename = CHECKPOINT_FILENAMES.get(variant)
        if not filename:
            raise InputValidationError(
                f"Unsupported model variant '{variant}'. Supported variants: {', '.join(CHECKPOINT_FILENAMES)}."
            )
        return self.settings.models_dir / language / filename

    def list_available_variants(self, language: str) -> List[str]:
        available: List[str] = []
        for variant, filename in CHECKPOINT_FILENAMES.items():
            if (self.settings.models_dir / language / filename).is_file():
                available.append(variant)
        return available

    def get_model(self, language: str, variant: str = "attention") -> LoadedModelBundle:
        """Return cached LoadedModelBundle, loading from disk on cache miss with LRU eviction."""
        if language not in SUPPORTED_LANGUAGES:
            raise InputValidationError(f"Unsupported language '{language}'.")

        with self._lock:
            if not self._initialized:
                self.initialize()

            cache_key = (language, variant)
            if cache_key in self._model_cache:
                self._model_cache.move_to_end(cache_key)
                return self._model_cache[cache_key]

            ckpt_path = self.get_checkpoint_path(language, variant)
            if not ckpt_path.is_file():
                available = self.list_available_variants(language)
                if available and variant != "attention":
                    raise InputValidationError(
                        f"Variant '{variant}' is not available for language '{language}'. "
                        f"Available variants for '{language}': {', '.join(available)}.",
                        details={"language": language, "variant": variant, "available_variants": available},
                    )
                raise ArtifactMissingError(
                    f"Model checkpoint for language='{language}', variant='{variant}' is missing at "
                    f"expected path: {ckpt_path}",
                    details={"language": language, "variant": variant, "missing_file": str(ckpt_path)},
                )

            # Evict least-recently-used checkpoint before loading a new ~204 MB model if cache is full
            while len(self._model_cache) >= self.settings.max_cached_models:
                evicted_key, evicted_bundle = self._model_cache.popitem(last=False)
                del evicted_bundle
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                logger.info("Evicted model from LRU cache: %s/%s", evicted_key[0], evicted_key[1])

            bundle = self._load_checkpoint_bundle(language, variant, ckpt_path)
            self._model_cache[cache_key] = bundle
            logger.info(
                "Loaded checkpoint '%s/%s' (use_attention=%s, max_src=%d, max_tgt=%d) onto %s",
                language,
                variant,
                bundle.use_attention,
                bundle.max_src_len,
                bundle.max_tgt_len,
                self.device.type,
            )
            return bundle

    def _load_checkpoint_bundle(
        self, language: str, variant: str, ckpt_path: Path
    ) -> LoadedModelBundle:
        assert self._model_cls is not None
        try:
            checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to read PyTorch checkpoint at {ckpt_path}: {exc}",
                details={"file": str(ckpt_path)},
            ) from exc

        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ModelLoadError(
                f"Checkpoint at {ckpt_path} does not contain expected 'model_state_dict' key.",
                details={"file": str(ckpt_path)},
            )

        ckpt_model_cfg: Dict[str, Any] = dict(self.base_model_config)
        ckpt_model_cfg.update(checkpoint.get("model_config", {}))

        use_attention = bool(checkpoint.get("use_attention", variant != "baseline"))
        cfg_seq_limits = self.preprocessing_config.get("seq_limits", {}).get(language, {})
        ckpt_seq_limits = checkpoint.get("seq_limits", cfg_seq_limits)

        max_src_len = int(ckpt_seq_limits.get("max_src_len", cfg_seq_limits.get("max_src_len", 400)))
        max_tgt_len = int(ckpt_seq_limits.get("max_tgt_len", cfg_seq_limits.get("max_tgt_len", 64)))

        try:
            model = self._model_cls(**ckpt_model_cfg, use_attention=use_attention)
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            model.to(self.device)
            model.eval()
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to instantiate Seq2SeqSummarizer for '{language}/{variant}': {exc}",
                details={"file": str(ckpt_path)},
            ) from exc

        label = VARIANT_LABELS.get(
            variant,
            "BiLSTM + Bahdanau Attention" if use_attention else "BiLSTM Baseline",
        )
        return LoadedModelBundle(
            language=language,
            variant=variant,
            label=label,
            model=model,
            use_attention=use_attention,
            max_src_len=max_src_len,
            max_tgt_len=max_tgt_len,
            model_config=ckpt_model_cfg,
            checkpoint_path=ckpt_path,
        )

    def get_health_snapshot(self) -> Dict[str, Any]:
        """Build health and readiness metadata without forcing checkpoint loads."""
        available_ckpts: Dict[str, List[str]] = {}
        missing_primary: List[str] = []

        for lang in SUPPORTED_LANGUAGES:
            variants = self.list_available_variants(lang)
            available_ckpts[lang] = variants
            if "attention" not in variants:
                missing_primary.append(str(self.get_checkpoint_path(lang, "attention")))

        tok_names = sorted(p.name for p in self._tokenizers_by_path.keys())
        cached_keys = [f"{lang}/{var}" for (lang, var) in self._model_cache.keys()]
        ready = bool(self._initialized and len(tok_names) >= 2 and not missing_primary)

        return {
            "ready": ready,
            "tokenizers_loaded": tok_names,
            "cached_models": cached_keys,
            "max_cached_models": self.settings.max_cached_models,
            "available_checkpoints": available_ckpts,
            "missing_primary_checkpoints": missing_primary,
            "device": {
                "configured_device": self.settings.device,
                "active_device": self.device.type,
                "cuda_available": torch.cuda.is_available(),
                "device_name": self.device_name,
                "fallback_reason": self.fallback_reason,
            },
        }

    def get_models_catalog(self) -> Dict[str, Any]:
        """Return detailed language, variant, and architecture metadata for GET /api/models."""
        if not self._initialized:
            self.initialize()

        languages_info: List[Dict[str, Any]] = []
        lang_tokens = self.preprocessing_config.get("language_tokens", {})
        for lang in SUPPORTED_LANGUAGES:
            meta = LANGUAGE_METADATA[lang]
            max_src, max_tgt = self.get_seq_limits(lang, "attention")
            languages_info.append(
                {
                    "id": lang,
                    "name": meta["name"],
                    "native_name": meta["native_name"],
                    "direction": meta["direction"],
                    "language_token": lang_tokens.get(lang, ""),
                    "max_src_len": max_src,
                    "max_tgt_len": max_tgt,
                    "default_variant": "attention",
                    "available_variants": self.list_available_variants(lang),
                }
            )

        variants_info = [
            {
                "id": "attention",
                "label": VARIANT_LABELS["attention"],
                "use_attention": True,
                "is_default": True,
                "description": (
                    "Primary production model: 2-layer BiLSTM encoder with state bridge and "
                    "Bahdanau additive attention over encoder states."
                ),
            },
            {
                "id": "baseline",
                "label": VARIANT_LABELS["baseline"],
                "use_attention": False,
                "is_default": False,
                "description": (
                    "Experimental baseline: 2-layer BiLSTM encoder-decoder relying solely on "
                    "the bridged final hidden/cell state without attention."
                ),
            },
        ]
        # Expose attention_v2 in catalog if present on disk
        if any("attention_v2" in item["available_variants"] for item in languages_info):
            variants_info.append(
                {
                    "id": "attention_v2",
                    "label": VARIANT_LABELS["attention_v2"],
                    "use_attention": True,
                    "is_default": False,
                    "description": (
                        "Optional experimental MSA Arabic checkpoint trained with max_src_len=200."
                    ),
                }
            )

        return {
            "available_languages": languages_info,
            "model_architecture": (
                "Custom Seq2Seq (2-Layer BiLSTM Encoder + Linear Tanh State Bridge + "
                "2-Layer LSTM Decoder + Bahdanau Additive Attention)"
            ),
            "architecture_config": self.base_model_config,
            "available_variants": variants_info,
            "default_model": VARIANT_LABELS["attention"],
            "default_variant": "attention",
            "default_inference_settings": {
                "repetition_penalty": self.settings.default_repetition_penalty,
                "no_repeat_bigram": self.settings.default_no_repeat_bigram,
            },
            "benchmark_note": (
                "All production inference runs on custom-trained Seq2Seq checkpoints. "
                "mT5_multilingual_XLSum was used strictly as an offline evaluation benchmark "
                "and is never loaded by this service."
            ),
        }


_model_manager_singleton: Optional[ModelManager] = None
_singleton_lock = threading.Lock()


def get_model_manager() -> ModelManager:
    """Return process-wide singleton ModelManager."""
    global _model_manager_singleton
    if _model_manager_singleton is None:
        with _singleton_lock:
            if _model_manager_singleton is None:
                _model_manager_singleton = ModelManager()
    return _model_manager_singleton
