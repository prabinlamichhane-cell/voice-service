"""Pydantic request/response models (OpenAI-compatible). See docs/discussion/005."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

TranscriptionFormat = Literal["json", "text", "verbose_json"]
SpeechFormat = Literal["wav", "flac", "ogg", "opus", "pcm"]


class TranscriptionResponse(BaseModel):
    text: str


class VerboseSegment(BaseModel):
    id: int
    text: str
    start: float | None = None
    end: float | None = None


class VerboseTranscriptionResponse(BaseModel):
    task: str = "transcribe"
    language: str | None = None
    duration: float | None = None
    text: str
    segments: list[VerboseSegment] = Field(default_factory=list)


class SpeechRequest(BaseModel):
    """Body of POST /v1/audio/speech."""

    model: str | None = None
    input: str = Field(..., min_length=1, max_length=8192)
    voice: str | None = None
    response_format: SpeechFormat = "wav"
    speed: float = Field(1.0, ge=0.25, le=4.0)
    language: str | None = None
    stream_format: Literal["audio", "sse"] = "audio"
    # Reserved for a future CloningCapable engine; rejected until one exists.
    reference_audio: str | None = None


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    owned_by: str = "voice-service"


class ModelList(BaseModel):
    object: str = "list"
    data: list[ModelCard]
