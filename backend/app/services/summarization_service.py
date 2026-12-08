"""Summarization and tokenization service powered by the winning mBART-large-50 checkpoint."""

from __future__ import annotations

import time
from typing import List

import torch

from backend.app.core.config import LANGUAGE_META, MODEL_DISPLAY_NAME, get_settings
from backend.app.core.exceptions import InputTooLongError, SummerizError
from backend.app.schemas.request import SummarizeRequest, TokenizeRequest
from backend.app.schemas.response import SummarizeResponse, TokenizeResponse
from backend.app.services.model_loader import ModelManager
from backend.app.utils.text_processing import clean_text, detect_language


def compute_compression_ratio(input_tokens: int, summary_tokens: int) -> float:
    """Return percentage token reduction: (1 - summary_tokens / input_tokens) * 100."""
    if input_tokens <= 0:
        return 0.0
    ratio = (1.0 - (summary_tokens / input_tokens)) * 100.0
    return round(max(0.0, min(100.0, ratio)), 2)


class SummarizationService:
    """Executes validated, non-truncating abstractive summarization."""

    def __init__(self, model_manager: ModelManager) -> None:
        self.model_manager = model_manager
        self.settings = model_manager.settings

    def tokenize(self, payload: TokenizeRequest) -> TokenizeResponse:
        text = payload.text or ""
        detected = detect_language(text) if text.strip() else "english"
        resolved = detected if payload.language == "auto" else payload.language
        cleaned = clean_text(text, resolved)
        token_count, source = self.model_manager.count_tokens(cleaned, resolved)

        return TokenizeResponse(
            token_count=token_count,
            word_count=len(cleaned.split()) if cleaned else 0,
            char_count=len(text),
            detected_language=detected,
            max_input_tokens=self.settings.max_input_tokens,
            max_chunked_input_tokens=self.settings.max_chunked_input_tokens,
            exceeds_single_pass_limit=token_count > self.settings.max_input_tokens,
            tokenizer_source=source,
        )

    def _generate_one(
        self,
        model,
        tokenizer,
        prefixed_text: str,
        mbart_lang: str,
        max_new_tokens: int,
        num_beams: int,
        repetition_penalty: float,
    ) -> str:
        tokenizer.src_lang = mbart_lang
        forced_bos = tokenizer.lang_code_to_id[mbart_lang]
        encoded = tokenizer(
            prefixed_text,
            max_length=self.settings.max_input_tokens,
            truncation=True,
            return_tensors="pt",
        ).to(self.model_manager.device)

        with torch.inference_mode():
            if self.model_manager.amp_dtype is not None and self.model_manager.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=self.model_manager.amp_dtype):
                    output_ids = model.generate(
                        **encoded,
                        forced_bos_token_id=forced_bos,
                        max_new_tokens=max_new_tokens,
                        num_beams=num_beams,
                        no_repeat_ngram_size=self.settings.default_no_repeat_ngram_size,
                        repetition_penalty=repetition_penalty,
                        length_penalty=self.settings.default_length_penalty,
                        early_stopping=True,
                    )
            else:
                output_ids = model.generate(
                    **encoded,
                    forced_bos_token_id=forced_bos,
                    max_new_tokens=max_new_tokens,
                    num_beams=num_beams,
                    no_repeat_ngram_size=self.settings.default_no_repeat_ngram_size,
                    repetition_penalty=repetition_penalty,
                    length_penalty=self.settings.default_length_penalty,
                    early_stopping=True,
                )

        return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    def summarize(self, payload: SummarizeRequest) -> SummarizeResponse:
        t0 = time.perf_counter()

        detected = detect_language(payload.text)
        resolved_lang = detected if payload.language == "auto" else payload.language
        meta = LANGUAGE_META[resolved_lang]
        cleaned = clean_text(payload.text, resolved_lang)

        if not cleaned:
            raise SummerizError(
                message="Input text became empty after cleaning invisible characters.",
                code="EMPTY_AFTER_CLEANING",
                status_code=422,
            )

        model, tokenizer = self.model_manager.get_model_and_tokenizer()

        # Exact token counting using the winning checkpoint's tokenizer
        tokenizer.src_lang = meta["mbart_lang"]
        raw_token_ids: List[int] = tokenizer.encode(cleaned, add_special_tokens=False)
        input_tokens = len(tokenizer.encode(meta["prefix"] + cleaned, add_special_tokens=True))

        max_single = self.settings.max_input_tokens
        max_chunked = self.settings.max_chunked_input_tokens

        # Never silently truncate user input
        if input_tokens > max_single and not payload.use_chunking:
            raise InputTooLongError(
                message=(
                    f"Input length ({input_tokens} tokens) exceeds the model's single-pass limit "
                    f"({max_single} tokens). Shorten the text or enable long-text chunking "
                    f"(supported up to {max_chunked} tokens)."
                ),
                details={
                    "input_tokens": input_tokens,
                    "max_input_tokens": max_single,
                    "max_chunked_input_tokens": max_chunked,
                },
            )

        if input_tokens > max_chunked:
            raise InputTooLongError(
                message=(
                    f"Input length ({input_tokens} tokens) exceeds the maximum supported chunked limit "
                    f"({max_chunked} tokens). Please shorten the document."
                ),
                details={
                    "input_tokens": input_tokens,
                    "max_chunked_input_tokens": max_chunked,
                },
            )

        warning = None
        if input_tokens <= max_single:
            summary = self._generate_one(
                model=model,
                tokenizer=tokenizer,
                prefixed_text=meta["prefix"] + cleaned,
                mbart_lang=meta["mbart_lang"],
                max_new_tokens=payload.max_summary_tokens,
                num_beams=payload.num_beams,
                repetition_penalty=payload.repetition_penalty,
            )
            chunks_used = 1
        else:
            # Verified 2-stage overlapping hierarchical chunking
            chunk_size = self.settings.chunk_size_tokens
            overlap = self.settings.chunk_overlap_tokens
            step = max(1, chunk_size - overlap)
            chunk_summaries: List[str] = []
            for start in range(0, len(raw_token_ids), step):
                chunk_text = tokenizer.decode(
                    raw_token_ids[start : start + chunk_size],
                    skip_special_tokens=True,
                )
                chunk_summaries.append(
                    self._generate_one(
                        model=model,
                        tokenizer=tokenizer,
                        prefixed_text=meta["prefix"] + chunk_text,
                        mbart_lang=meta["mbart_lang"],
                        max_new_tokens=min(72, payload.max_summary_tokens),
                        num_beams=payload.num_beams,
                        repetition_penalty=payload.repetition_penalty,
                    )
                )
                if start + chunk_size >= len(raw_token_ids):
                    break

            chunks_used = len(chunk_summaries)
            summary = self._generate_one(
                model=model,
                tokenizer=tokenizer,
                prefixed_text=meta["prefix"] + " ".join(chunk_summaries),
                mbart_lang=meta["mbart_lang"],
                max_new_tokens=payload.max_summary_tokens,
                num_beams=payload.num_beams,
                repetition_penalty=payload.repetition_penalty,
            )
            warning = (
                f"Long input ({input_tokens} tokens) was processed using 2-stage overlapping "
                f"hierarchical summarization across {chunks_used} chunks."
            )

        summary_tokens = len(tokenizer.encode(summary, add_special_tokens=False))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return SummarizeResponse(
            success=True,
            summary=summary,
            language=resolved_lang,
            detected_language=detected,
            input_tokens=input_tokens,
            summary_tokens=summary_tokens,
            max_input_tokens=max_single,
            max_summary_tokens=payload.max_summary_tokens,
            compression_ratio=compute_compression_ratio(input_tokens, summary_tokens),
            chunks_used=chunks_used,
            processing_time_ms=elapsed_ms,
            model=MODEL_DISPLAY_NAME,
            warning=warning,
        )
