"""OmniASR CTC-300M v2 STT engine via sherpa-onnx (offline CTC, ONNX Runtime).

Offline recognizer with a ~40 s input cap; streaming is realised by segmenting
in the base class. sherpa-onnx is imported lazily so the package loads without it.
See docs/discussion/006.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from voice_service.core.audio import pcm16_to_float
from voice_service.core.engines.base import (
    STT_SAMPLE_RATE,
    SttCapabilities,
    SttEngine,
    TranscriptEvent,
)


class SherpaOnnxSttEngine(SttEngine):
    def __init__(
        self,
        *,
        engine_id: str,
        model: Path,
        tokens: Path,
        languages: list[str],
        num_threads: int = 4,
        max_audio_seconds: float = 40.0,
    ) -> None:
        self.id = engine_id
        self._model = Path(model)
        self._tokens = Path(tokens)
        self._languages = languages
        self._num_threads = num_threads
        self.max_audio_seconds = max_audio_seconds
        self._recognizer: Any | None = None

    async def warmup(self) -> None:
        await asyncio.to_thread(self._load)

    def _load(self) -> None:
        if self._recognizer is not None:
            return
        if not self._model.exists() or not self._tokens.exists():
            raise FileNotFoundError(
                f"OmniASR model files not found: {self._model} / {self._tokens}. "
                "Copy them into models/ (see models/README.md)."
            )
        import sherpa_onnx  # lazy: heavy native dep

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
            model=str(self._model),
            tokens=str(self._tokens),
            num_threads=self._num_threads,
        )

    def capabilities(self) -> SttCapabilities:
        return SttCapabilities(
            languages=self._languages,
            streaming=True,  # via segmented offline decode
            max_audio_seconds=self.max_audio_seconds,
            supports_timestamps=False,
        )

    async def transcribe(
        self, pcm16_16k: bytes, *, language: str | None = None
    ) -> TranscriptEvent:
        if self._recognizer is None:
            await self.warmup()
        text = await asyncio.to_thread(self._decode, pcm16_16k)
        return TranscriptEvent(text=text, is_final=True, language=language)

    def _decode(self, pcm16_16k: bytes) -> str:
        assert self._recognizer is not None
        samples = pcm16_to_float(pcm16_16k)
        stream = self._recognizer.create_stream()
        stream.accept_waveform(STT_SAMPLE_RATE, samples)
        self._recognizer.decode_stream(stream)
        return str(stream.result.text).strip()
