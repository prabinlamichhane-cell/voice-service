"""Engine interface — the stable boundary between the app core and models.

Keep this minimal and transport-agnostic. Extra capabilities (e.g. voice
cloning) are expressed as separate mixins, never bolted onto the base — so a
v1 engine never has to fake a feature it lacks. See docs/discussion/004.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field


@dataclass(frozen=True)
class AudioChunk:
    """A chunk of mono 16-bit little-endian PCM audio."""

    pcm: bytes
    sample_rate: int


@dataclass(frozen=True)
class Segment:
    text: str
    start: float | None = None
    end: float | None = None


@dataclass(frozen=True)
class TranscriptEvent:
    """One transcription result. `is_final=False` marks an interim partial."""

    text: str
    is_final: bool = True
    language: str | None = None
    segments: list[Segment] = field(default_factory=list)


@dataclass(frozen=True)
class SttCapabilities:
    languages: list[str]
    streaming: bool
    max_audio_seconds: float | None = None
    supports_timestamps: bool = False


@dataclass(frozen=True)
class VoiceInfo:
    name: str
    language: str
    speakers: int = 1


@dataclass(frozen=True)
class TtsCapabilities:
    languages: list[str]
    voices: list[VoiceInfo]
    sample_rate: int
    streaming: bool = True
    supports_cloning: bool = False


# Target sample rate for all STT engines. The audio layer resamples to this
# before calling transcribe(); engines can assume 16 kHz mono PCM16 input.
STT_SAMPLE_RATE = 16000


class SttEngine(ABC):
    """Speech-to-text engine. Input is always 16 kHz mono PCM16 bytes."""

    id: str
    max_audio_seconds: float | None = None

    @abstractmethod
    async def warmup(self) -> None:
        """Load models / run a dummy inference so the first request is warm."""

    @abstractmethod
    def capabilities(self) -> SttCapabilities: ...

    @abstractmethod
    async def transcribe(
        self, pcm16_16k: bytes, *, language: str | None = None
    ) -> TranscriptEvent:
        """Transcribe a single (<= max_audio_seconds) chunk of 16 kHz PCM16."""

    async def transcribe_segmented(
        self, pcm16_16k: bytes, *, language: str | None = None
    ) -> AsyncIterator[TranscriptEvent]:
        """Stream transcripts by splitting long audio into decodable segments.

        v1 uses fixed-size time windows bounded by ``max_audio_seconds``; a
        future engine can override this with VAD endpointing or a native online
        model without changing the interface (docs/discussion/003).
        """
        from voice_service.core.audio import split_pcm16

        max_s = self.max_audio_seconds or 30.0
        segments = split_pcm16(pcm16_16k, STT_SAMPLE_RATE, max_seconds=max_s)
        total = len(segments)
        if total == 0:
            yield TranscriptEvent(text="", is_final=True, language=language)
            return
        for i, seg in enumerate(segments):
            result = await self.transcribe(seg, language=language)
            yield TranscriptEvent(
                text=result.text,
                is_final=(i == total - 1),
                language=result.language or language,
                segments=result.segments,
            )


class TtsEngine(ABC):
    """Text-to-speech engine. Output is mono PCM16 at capabilities().sample_rate."""

    id: str

    @abstractmethod
    async def warmup(self) -> None: ...

    @abstractmethod
    def capabilities(self) -> TtsCapabilities: ...

    @abstractmethod
    async def synthesize(
        self, text: str, *, voice: str, speed: float = 1.0
    ) -> tuple[bytes, int]:
        """Synthesize the full text. Returns (pcm16_bytes, sample_rate)."""

    async def synthesize_stream(
        self, text: str, *, voice: str, speed: float = 1.0
    ) -> AsyncIterator[AudioChunk]:
        """Stream audio sentence-by-sentence for low time-to-first-audio."""
        from voice_service.core.audio import split_sentences

        for sentence in split_sentences(text):
            pcm, sr = await self.synthesize(sentence, voice=voice, speed=speed)
            if pcm:
                yield AudioChunk(pcm=pcm, sample_rate=sr)


class CloningCapable(ABC):
    """Optional mixin for engines that can clone a voice from a reference clip.

    v1 engines (Piper) do NOT implement this. The core reports
    supports_cloning=false and rejects cloning requests with a clear error
    until a CloningCapable engine (e.g. OmniVoice, GPU) is registered.
    """

    @abstractmethod
    async def synthesize_cloned(
        self, text: str, *, reference_audio: bytes, language: str | None = None
    ) -> tuple[bytes, int]: ...
