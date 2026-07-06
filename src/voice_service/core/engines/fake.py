"""Deterministic in-memory engines for local dev and tests — no models, no deps.

Enable with VOICE_SERVICE_USE_FAKE_ENGINES=true. Useful to exercise the whole
transport/core/streaming path without the ~1.4 GB of ONNX models.
"""

from __future__ import annotations

import math

from voice_service.core.engines.base import (
    SttCapabilities,
    SttEngine,
    TranscriptEvent,
    TtsCapabilities,
    TtsEngine,
    VoiceInfo,
)


class FakeSttEngine(SttEngine):
    def __init__(self, engine_id: str = "fake-stt", languages: list[str] | None = None):
        self.id = engine_id
        self._languages = languages or ["en", "ne"]
        self.max_audio_seconds = 40.0

    async def warmup(self) -> None:  # noqa: D102
        return None

    def capabilities(self) -> SttCapabilities:
        return SttCapabilities(
            languages=self._languages,
            streaming=True,
            max_audio_seconds=self.max_audio_seconds,
        )

    async def transcribe(
        self, pcm16_16k: bytes, *, language: str | None = None
    ) -> TranscriptEvent:
        seconds = len(pcm16_16k) / 2 / 16000
        lang = language or "en"
        return TranscriptEvent(
            text=f"[fake transcript lang={lang} {seconds:.2f}s]",
            is_final=True,
            language=lang,
        )


class FakeTtsEngine(TtsEngine):
    SAMPLE_RATE = 22050

    def __init__(self, engine_id: str = "fake-tts"):
        self.id = engine_id
        self._voices = [
            VoiceInfo("en_US-amy-medium", "en", 1),
            VoiceInfo("ne_NP-google-medium", "ne", 18),
        ]

    async def warmup(self) -> None:  # noqa: D102
        return None

    def capabilities(self) -> TtsCapabilities:
        return TtsCapabilities(
            languages=["en", "ne"],
            voices=self._voices,
            sample_rate=self.SAMPLE_RATE,
            streaming=True,
            supports_cloning=False,
        )

    async def synthesize(
        self, text: str, *, voice: str, speed: float = 1.0
    ) -> tuple[bytes, int]:
        # ~60 ms of a 220 Hz sine per character — deterministic, non-empty audio.
        n = max(1, int(len(text) * 0.06 * self.SAMPLE_RATE / max(speed, 0.1)))
        freq = 220.0
        buf = bytearray()
        for i in range(n):
            sample = int(
                0.2 * 32767 * math.sin(2 * math.pi * freq * i / self.SAMPLE_RATE)
            )
            buf += int(sample).to_bytes(2, "little", signed=True)
        return bytes(buf), self.SAMPLE_RATE
