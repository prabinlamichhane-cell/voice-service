"""OpenAI-shaped error envelope + FastAPI exception handlers."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from voice_service.core.audio import AudioError
from voice_service.core.registry import RegistryError


class ServiceError(Exception):
    """A client-facing error rendered in OpenAI's error envelope."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        err_type: str = "invalid_request_error",
        code: str | None = None,
        param: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.err_type = err_type
        self.code = code
        self.param = param


def _envelope(err: ServiceError) -> JSONResponse:
    return JSONResponse(
        status_code=err.status_code,
        content={
            "error": {
                "message": err.message,
                "type": err.err_type,
                "param": err.param,
                "code": err.code,
            }
        },
    )


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ServiceError)
    async def _service(_: Request, exc: ServiceError) -> JSONResponse:
        return _envelope(exc)

    @app.exception_handler(RegistryError)
    async def _registry(_: Request, exc: RegistryError) -> JSONResponse:
        return _envelope(ServiceError(str(exc), status_code=400, code="not_found"))

    @app.exception_handler(AudioError)
    async def _audio(_: Request, exc: AudioError) -> JSONResponse:
        return _envelope(ServiceError(str(exc), status_code=400, code="invalid_audio"))
