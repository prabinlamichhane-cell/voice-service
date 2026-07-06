"""API-key auth dependency (OpenAI-style `Authorization: Bearer <key>`)."""

from __future__ import annotations

from fastapi import Request

from voice_service.config.settings import Settings, get_settings
from voice_service.transports.rest.errors import ServiceError


def require_api_key(request: Request) -> None:
    # Prefer the app's configured settings (set in lifespan); fall back to env.
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    if not settings.require_auth:
        return
    header = request.headers.get("authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else ""
    if not token or token not in settings.api_keys:
        raise ServiceError(
            "Invalid or missing API key.",
            status_code=401,
            err_type="authentication_error",
            code="invalid_api_key",
        )
