"""Summarization inference service preserving notebook preprocessing and decoding behavior."""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

import torch

from backend.app.core.exceptions import InferenceExecutionError, InputValidationError
from backend.app.core.logging import logger
from backend.app.schemas.request import SummarizeRequest
from backend.app.schemas.response import SummarizeResponse
from backend.app.services.model_loader import LoadedModelBundle, ModelManager, get_model_manager
from backend.app.utils.text_processing import normalize_text


class SummarizationService:
    """Executes preprocessing, token length checks, and Seq2Seq greedy/anti-repetition decoding."""

    def __init__(self, model_manager: Optional[ModelManager] = None) -> None:
        self.model_manager = model_manager or get_model_manager()

    def summarize(self, request: SummarizeRequest) -> SummarizeResponse:
        """Generate an abstractive summary for the validated request."""
        cleaned_text = normalize_text(request.text)
        if not cleaned_text:
            raise InputValidationError(
                "Input text contains no valid readable characters after HTML/whitespace normalization."
            )

        bundle = self.model_manager.get_model(request.language, request.variant)
        tokenizer = self.model_manager.get_tokenizer(request.language)
        _, lang_token_id = self.model_manager.get_language_token_info(request.language)
        specials = self.model_manager.get_special_tokens()

        pad_id = specials["PAD"]
        unk_id = specials["UNK"]
        bos_id = specials["BOS"]
        eos_id = specials["EOS"]

        src_ids, truncated, warning = self._encode_source(
            cleaned_text=cleaned_text,
            tokenizer=tokenizer,
            lang_token_id=lang_token_id,
            eos_id=eos_id,
            max_src_len=bundle.max_src_len,
            language=request.language,
            allow_truncation=request.allow_truncation,
        )

        start_perf = time.perf_counter()
        try:
            generated_ids = self._decode_sequence(
                bundle=bundle,
                src_ids=src_ids,
                pad_id=pad_id,
                unk_id=unk_id,
                bos_id=bos_id,
                eos_id=eos_id,
                lang_token_id=lang_token_id,
                repetition_penalty=request.repetition_penalty,
                no_repeat_bigram=request.no_repeat_bigram,
            )
            summary_text = tokenizer.decode_ids(generated_ids).strip()
        except Exception as exc:
            raise InferenceExecutionError(
                "Model inference failed while generating the summary.",
                details={"language": request.language, "variant": request.variant},
            ) from exc

        elapsed_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)

        # Privacy-safe operational log (never logs user input text or generated summary)
        logger.info(
            "Summarization completed | lang=%s variant=%s in_tokens=%d out_tokens=%d truncated=%s time_ms=%.2f",
            request.language,
            request.variant,
            len(src_ids),
            len(generated_ids),
            truncated,
            elapsed_ms,
        )

        return SummarizeResponse(
            success=True,
            language=request.language,
            original_text=request.text,
            summary=summary_text,
            processing_time_ms=elapsed_ms,
            model=bundle.label,
            variant=bundle.variant,
            input_tokens=len(src_ids),
            summary_tokens=len(generated_ids),
            max_src_len=bundle.max_src_len,
            truncated=truncated,
            warning=warning,
        )

    @staticmethod
    def _encode_source(
        cleaned_text: str,
        tokenizer,
        lang_token_id: int,
        eos_id: int,
        max_src_len: int,
        language: str,
        allow_truncation: bool,
    ) -> Tuple[List[int], bool, Optional[str]]:
        """Encode source sequence as [<SUM_LANG>] + pieces + [<EOS>] without silent truncation."""
        content_ids: List[int] = list(tokenizer.encode_as_ids(cleaned_text))
        if not content_ids:
            raise InputValidationError(
                "Input text could not be tokenized into valid subword tokens."
            )

        raw_total_len = len(content_ids) + 2  # +1 for <SUM_LANG>, +1 for <EOS>
        max_content_len = max_src_len - 2

        if raw_total_len > max_src_len:
            if not allow_truncation:
                raise InputValidationError(
                    f"Input text is {raw_total_len} tokens long, which exceeds the {language.capitalize()} "
                    f"model limit of {max_src_len} tokens. Please shorten your text or enable explicit "
                    f"truncation.",
                    code="INPUT_TOO_LONG",
                    details={
                        "language": language,
                        "input_tokens": raw_total_len,
                        "max_src_len": max_src_len,
                    },
                )
            content_ids = content_ids[:max_content_len]
            warning = (
                f"Input length ({raw_total_len} tokens) exceeded the {language.capitalize()} model "
                f"capacity and was explicitly truncated to {max_src_len} tokens."
            )
            return [lang_token_id, *content_ids, eos_id], True, warning

        return [lang_token_id, *content_ids, eos_id], False, None

    def _decode_sequence(
        self,
        bundle: LoadedModelBundle,
        src_ids: List[int],
        pad_id: int,
        unk_id: int,
        bos_id: int,
        eos_id: int,
        lang_token_id: int,
        repetition_penalty: float,
        no_repeat_bigram: bool,
    ) -> List[int]:
        """Run greedy decoding with configurable repetition penalty and bigram blocking."""
        device = self.model_manager.device
        model = bundle.model
        model.eval()

        with torch.inference_mode():
            src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)
            src_lens = torch.tensor([len(src_ids)], dtype=torch.long, device="cpu")
            src_mask = src_tensor != pad_id

            enc_outputs, hidden = model.encoder(src_tensor, src_lens)
            input_tok = torch.tensor([bos_id], dtype=torch.long, device=device)

            generated_ids: List[int] = []
            seen_tokens: set[int] = set()
            # Map token_a -> set of token_b that immediately followed token_a
            bigram_continuations: dict[int, set[int]] = {}

            for _ in range(bundle.max_tgt_len):
                logits, hidden, _ = model.decoder.forward_step(
                    input_tok, hidden, enc_outputs, src_mask
                )
                scores = logits[0].clone()

                # Block non-printable control tokens during generation
                scores[pad_id] = -1e9
                scores[unk_id] = -1e9
                scores[bos_id] = -1e9
                scores[lang_token_id] = -1e9

                if repetition_penalty > 1.0 and seen_tokens:
                    for tok_id in seen_tokens:
                        if scores[tok_id] > 0:
                            scores[tok_id] = scores[tok_id] / repetition_penalty
                        else:
                            scores[tok_id] = scores[tok_id] * repetition_penalty

                if no_repeat_bigram and generated_ids:
                    prev_tok = generated_ids[-1]
                    banned_next = bigram_continuations.get(prev_tok)
                    if banned_next:
                        for banned_id in banned_next:
                            scores[banned_id] = -1e9

                next_tok = int(scores.argmax(dim=-1).item())
                if next_tok == eos_id:
                    break

                if generated_ids:
                    prev_tok = generated_ids[-1]
                    bigram_continuations.setdefault(prev_tok, set()).add(next_tok)

                generated_ids.append(next_tok)
                seen_tokens.add(next_tok)
                input_tok = torch.tensor([next_tok], dtype=torch.long, device=device)

            return generated_ids
