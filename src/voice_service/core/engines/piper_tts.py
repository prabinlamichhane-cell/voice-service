"""Piper TTS engine (VITS -> ONNX, CPU). One PiperVoice per configured voice.

piper-tts is imported lazily so the package loads without it. Piper output is
22050 Hz mono PCM16. See docs/discussion/006.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from voice_service.core.engines.base import (
    TtsCapabilities,
    TtsEngine,
    VoiceInfo,
)


@dataclass(frozen=True)
class PiperVoiceConfig:
    name: str
    language: str
    model: Path
    speakers: int = 1


class PiperTtsEngine(TtsEngine):
    def __init__(
        self,
        *,
        engine_id: str,
        voices: list[PiperVoiceConfig],
        sample_rate: int = 22050,
    ) -> None:
        self.id = engine_id
        self._configs = {v.name: v for v in voices}
        self._sample_rate = sample_rate
        self._loaded: dict[str, Any] = {}

    async def warmup(self) -> None:
        # Load every configured voice so the first request is warm.
        for name in self._configs:
            await asyncio.to_thread(self._load_voice, name)

    def _load_voice(self, name: str) -> Any:
        if name in self._loaded:
            return self._loaded[name]
        cfg = self._configs[name]
        model = Path(cfg.model)
        config = model.with_suffix(model.suffix + ".json")  # voice.onnx.json
        if not model.exists() or not config.exists():
            raise FileNotFoundError(
                f"Piper voice files not found: {model} / {config}. "
                "Copy them into models/ (see models/README.md)."
            )
        from piper import PiperVoice  # lazy: heavy native dep

        voice = PiperVoice.load(str(model), config_path=str(config))
        self._loaded[name] = voice
        return voice

    def capabilities(self) -> TtsCapabilities:
        voices = [
            VoiceInfo(c.name, c.language, c.speakers) for c in self._configs.values()
        ]
        languages = sorted({c.language for c in self._configs.values()})
        return TtsCapabilities(
            languages=languages,
            voices=voices,
            sample_rate=self._sample_rate,
            streaming=True,
            supports_cloning=False,
        )

    async def synthesize(
        self, text: str, *, voice: str, speed: float = 1.0
    ) -> tuple[bytes, int]:
        if voice not in self._configs:
            raise KeyError(voice)
        return await asyncio.to_thread(self._synthesize, text, voice, speed)

    def _synthesize(self, text: str, voice: str, speed: float) -> tuple[bytes, int]:
        piper_voice = self._load_voice(voice)
        from piper import SynthesisConfig

        # Piper's length_scale is inverse to speed (larger = slower).
        syn = SynthesisConfig(length_scale=1.0 / max(speed, 0.1))
        pcm = bytearray()
        sample_rate = self._sample_rate
        for chunk in piper_voice.synthesize(text, syn_config=syn):
            pcm += chunk.audio_int16_bytes
            sample_rate = chunk.sample_rate
        return bytes(pcm), sample_rate
