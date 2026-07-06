"""FastAPI app: lifespan warmup, health checks, REST transport, error handlers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from voice_service import __version__
from voice_service.config.settings import Settings, get_settings
from voice_service.core.registry import Registry
from voice_service.observability.logging import configure_logging, get_logger
from voice_service.transports.rest.errors import register_error_handlers
from voice_service.transports.rest.routes import router as rest_router


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)
    log = get_logger()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        log.info("startup.begin", fake_engines=settings.use_fake_engines)
        registry = Registry.from_config(settings)
        await registry.warmup()  # load models before serving; gates /readyz
        app.state.registry = registry
        app.state.settings = settings
        app.state.ready = True
        log.info("startup.ready", models=registry.model_ids())
        yield
        log.info("shutdown")

    app = FastAPI(
        title="Voice Service",
        version=__version__,
        description="OpenAI-compatible TTS/STT microservice.",
        lifespan=lifespan,
    )
    register_error_handlers(app)
    app.include_router(rest_router)

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        return JSONResponse({"status": "ok", "version": __version__})

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        ready = getattr(app.state, "ready", False)
        return JSONResponse(
            {"status": "ready" if ready else "starting"},
            status_code=200 if ready else 503,
        )

    return app


def run() -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "voice_service.main:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    run()
