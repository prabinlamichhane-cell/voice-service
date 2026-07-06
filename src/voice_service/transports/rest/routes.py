"""OpenAI-compatible REST routes. Thin adapter: translate wire <-> DTO, call core."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from typing import Any, cast

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse

from voice_service.core import audio as audiolib
from voice_service.core.dto import (
    ModelCard,
    ModelList,
    SpeechRequest,
    TranscriptionResponse,
    VerboseSegment,
    VerboseTranscriptionResponse,
)
from voice_service.core.registry import Registry
from voice_service.security.auth import require_api_key
from voice_service.transports.rest.errors import ServiceError

router = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])


def _registry(request: Request) -> Registry:
    return cast(Registry, request.app.state.registry)


async def _read_upload(file: UploadFile, max_mb: int) -> bytes:
    data = await file.read()
    if len(data) > max_mb * 1024 * 1024:
        raise ServiceError(
            f"Audio exceeds max upload size of {max_mb} MB.",
            status_code=413,
            code="file_too_large",
            param="file",
        )
    if not data:
        raise ServiceError("Empty audio file.", code="invalid_audio", param="file")
    return data


def _sse(event: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode()


# --------------------------------------------------------------------------- #
# STT — transcriptions / translations
# --------------------------------------------------------------------------- #


async def _transcribe(
    request: Request,
    file: UploadFile,
    model: str | None,
    language: str | None,
    response_format: str,
    stream: bool,
) -> Response:
    reg = _registry(request)
    settings = request.app.state.settings
    engine = reg.resolve_stt(model)
    raw = await _read_upload(file, settings.max_upload_mb)
    pcm16 = await asyncio.to_thread(audiolib.prepare_for_stt, raw)

    if stream:

        async def gen() -> AsyncIterator[bytes]:
            async for ev in engine.transcribe_segmented(pcm16, language=language):
                kind = (
                    "transcript.text.done" if ev.is_final else "transcript.text.delta"
                )
                payload = {"type": kind}
                payload["text" if ev.is_final else "delta"] = ev.text
                yield _sse(payload)
            yield b"data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    parts: list[str] = []
    last_lang = language
    async for ev in engine.transcribe_segmented(pcm16, language=language):
        parts.append(ev.text)
        last_lang = ev.language or last_lang
    text = " ".join(p for p in parts if p).strip()

    if response_format == "text":
        return Response(content=text, media_type="text/plain")
    if response_format == "verbose_json":
        duration = len(pcm16) / 2 / audiolib_target_sr()
        body = VerboseTranscriptionResponse(
            language=last_lang,
            duration=round(duration, 3),
            text=text,
            segments=[VerboseSegment(id=0, text=text)],
        )
        return JSONResponse(content=body.model_dump())
    return JSONResponse(content=TranscriptionResponse(text=text).model_dump())


def audiolib_target_sr() -> int:
    from voice_service.core.engines.base import STT_SAMPLE_RATE

    return STT_SAMPLE_RATE


@router.post("/audio/transcriptions")
async def transcriptions(
    request: Request,
    file: UploadFile = File(...),
    model: str | None = Form(None),
    language: str | None = Form(None),
    response_format: str = Form("json"),
    stream: bool = Form(False),
    temperature: float = Form(0.0),
    prompt: str | None = Form(None),
) -> Response:
    return await _transcribe(request, file, model, language, response_format, stream)


@router.post("/audio/translations")
async def translations(
    request: Request,
    file: UploadFile = File(...),
    model: str | None = Form(None),
    response_format: str = Form("json"),
    stream: bool = Form(False),
    temperature: float = Form(0.0),
) -> Response:
    # OmniASR CTC transcribes in the source language; true translation to English
    # needs a translating engine (roadmap). Best-effort transcription for now.
    return await _transcribe(request, file, model, "en", response_format, stream)


# --------------------------------------------------------------------------- #
# TTS — speech
# --------------------------------------------------------------------------- #


@router.post("/audio/speech")
async def speech(request: Request, body: SpeechRequest) -> Response:
    reg = _registry(request)
    engine = reg.resolve_tts(body.model)

    if body.reference_audio is not None:
        caps = engine.capabilities()
        if not caps.supports_cloning:
            raise ServiceError(
                f"Voice cloning is not supported by engine '{engine.id}'.",
                status_code=400,
                code="unsupported_feature",
                param="reference_audio",
            )

    voice = reg.resolve_voice(engine, body.voice)

    if body.stream_format == "sse":

        async def gen() -> AsyncIterator[bytes]:
            async for chunk in engine.synthesize_stream(
                body.input, voice=voice, speed=body.speed
            ):
                b64 = base64.b64encode(chunk.pcm).decode()
                yield _sse(
                    {
                        "type": "speech.audio.delta",
                        "audio": b64,
                        "sample_rate": chunk.sample_rate,
                    }
                )
            yield _sse({"type": "speech.audio.done"})
            yield b"data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    pcm, sr = await engine.synthesize(body.input, voice=voice, speed=body.speed)
    data, mime = await asyncio.to_thread(
        audiolib.encode_pcm16, pcm, sr, body.response_format
    )
    return Response(content=data, media_type=mime)


# --------------------------------------------------------------------------- #
# Introspection
# --------------------------------------------------------------------------- #


@router.get("/models")
async def list_models(request: Request) -> ModelList:
    reg = _registry(request)
    return ModelList(data=[ModelCard(id=mid) for mid in reg.model_ids()])


@router.get("/audio/capabilities")
async def capabilities(request: Request) -> JSONResponse:
    reg = _registry(request)
    return JSONResponse(content=reg.capabilities())
