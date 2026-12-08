"""Custom exceptions and FastAPI error handlers."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from backend.app.core.logging import logger

HTTP_422_UNPROCESSABLE = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422)


class SummerizError(Exception):
    """Base application exception."""

    def __init__(
        self,
        message: str,
        code: str = "APPLICATION_ERROR",
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details or {}


class InputValidationError(SummerizError):
    """Raised when user request fails domain or length validation."""

    def __init__(self, message: str, code: str = "VALIDATION_ERROR", details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(
            message=message,
            code=code,
            status_code=HTTP_422_UNPROCESSABLE,
            details=details,
        )


class InputTooLongError(InputValidationError):
    """Raised when input exceeds single-pass or chunked token limits."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message=message, code="INPUT_TOO_LONG", details=details)


class ModelUnavailableError(SummerizError):
    """Raised when the winning model checkpoint is not loaded."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(
            message=message,
            code="MODEL_NOT_LOADED",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            details=details,
        )


class ArtifactMissingError(SummerizError):
    """Raised when a required model checkpoint, tokenizer, or config file is missing."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(
            message=message,
            code="ARTIFACT_MISSING",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            details=details,
        )


class ModelLoadError(SummerizError):
    """Raised when loading a model or tokenizer fails."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(
            message=message,
            code="MODEL_LOAD_ERROR",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            details=details,
        )


class InferenceExecutionError(SummerizError):
    """Raised when tensor inference fails unexpectedly."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(
            message=message,
            code="INFERENCE_ERROR",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            details=details,
        )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach consistent JSON exception handlers to the FastAPI instance."""

    @app.exception_handler(SummerizError)
    async def handle_summeriz_error(_: Request, exc: SummerizError) -> JSONResponse:
        logger.warning("Handled error [%s] (HTTP %s): %s", exc.code, exc.status_code, exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "success": False,
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                },
            },
        )

    @app.exception_handler(RequestValidationError)
    async def handle_pydantic_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", []) if part != "body")
            msg = err.get("msg", "Invalid value")
            errors.append({"field": loc or "request", "message": msg})

        primary_msg = errors[0]["message"] if errors else "Invalid request payload."
        if primary_msg.startswith("Value error, "):
            primary_msg = primary_msg[len("Value error, "):]

        logger.info("Request validation failed: %d issue(s)", len(errors))
        return JSONResponse(
            status_code=HTTP_422_UNPROCESSABLE,
            content={
                "success": False,
                "error": {
                    "code": "INVALID_REQUEST",
                    "message": primary_msg,
                    "details": {"issues": errors},
                },
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception: %s", exc.__class__.__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "success": False,
                "error": {
                    "code": "INTERNAL_SERVER_ERROR",
                    "message": "An unexpected error occurred while processing the summarization request.",
                    "details": {},
                },
            },
        )
