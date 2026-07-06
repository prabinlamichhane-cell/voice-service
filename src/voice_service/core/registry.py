"""Engine & voice registry: loads config, builds engines, resolves requests.

The single place that turns a request's (model, voice, language) into a concrete
engine. Adding an engine type is a new branch here + an interface impl — no
transport or route change (docs/ARD §4).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from voice_service.config.settings import Settings
from voice_service.core.engines.base import SttEngine, TtsEngine


class RegistryError(Exception):
    """Raised on unknown/misconfigured engine, voice, or capability."""


class Registry:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._stt: dict[str, SttEngine] = {}
        self._tts: dict[str, TtsEngine] = {}
        self._default_stt: str | None = None
        self._default_tts: str | None = None
        self._voice_to_tts: dict[str, str] = {}  # voice name -> tts engine id
        self._voice_aliases: dict[str, str] = {}
        self._model_aliases: dict[str, str] = {}

    # ---- construction -------------------------------------------------

    @classmethod
    def from_config(cls, settings: Settings) -> Registry:
        reg = cls(settings)
        raw = yaml.safe_load(Path(settings.engines_config).read_text()) or {}
        reg._voice_aliases = dict(raw.get("voice_aliases", {}))
        reg._model_aliases = dict(raw.get("model_aliases", {}))
        if settings.use_fake_engines:
            reg._build_fakes()
        else:
            reg._build_real(raw)
        return reg

    def _build_fakes(self) -> None:
        from voice_service.core.engines.fake import FakeSttEngine, FakeTtsEngine

        stt = FakeSttEngine(engine_id="omniasr-ctc-v2")
        tts = FakeTtsEngine(engine_id="piper")
        self._stt[stt.id] = stt
        self._tts[tts.id] = tts
        self._default_stt = stt.id
        self._default_tts = tts.id
        for v in tts.capabilities().voices:
            self._voice_to_tts[v.name] = tts.id

    def _build_real(self, raw: dict[str, Any]) -> None:
        from voice_service.core.engines.piper_tts import (
            PiperTtsEngine,
            PiperVoiceConfig,
        )
        from voice_service.core.engines.sherpa_onnx_stt import SherpaOnnxSttEngine

        for spec in raw.get("stt", []):
            if spec.get("impl") != "sherpa_onnx":
                raise RegistryError(f"Unknown stt impl: {spec.get('impl')!r}")
            stt_engine = SherpaOnnxSttEngine(
                engine_id=spec["id"],
                model=self._settings.resolve_model_path(spec["model"]),
                tokens=self._settings.resolve_model_path(spec["tokens"]),
                languages=spec.get("languages", []),
                num_threads=spec.get("num_threads", 4),
                max_audio_seconds=spec.get("max_audio_seconds", 40.0),
            )
            self._stt[stt_engine.id] = stt_engine
            if spec.get("default") or self._default_stt is None:
                self._default_stt = stt_engine.id

        for spec in raw.get("tts", []):
            if spec.get("impl") != "piper":
                raise RegistryError(f"Unknown tts impl: {spec.get('impl')!r}")
            voices = [
                PiperVoiceConfig(
                    name=v["name"],
                    language=v["lang"],
                    model=self._settings.resolve_model_path(v["model"]),
                    speakers=v.get("speakers", 1),
                )
                for v in spec.get("voices", [])
            ]
            tts_engine = PiperTtsEngine(
                engine_id=spec["id"],
                voices=voices,
                sample_rate=spec.get("sample_rate", 22050),
            )
            self._tts[tts_engine.id] = tts_engine
            if spec.get("default") or self._default_tts is None:
                self._default_tts = tts_engine.id
            for v in voices:
                self._voice_to_tts[v.name] = tts_engine.id

    # ---- lifecycle ----------------------------------------------------

    async def warmup(self) -> None:
        for stt_engine in self._stt.values():
            await stt_engine.warmup()
        for tts_engine in self._tts.values():
            await tts_engine.warmup()

    # ---- resolution ---------------------------------------------------

    def resolve_stt(self, model: str | None) -> SttEngine:
        engine_id = self._model_aliases.get(model or "", model) or self._default_stt
        if engine_id is None:
            raise RegistryError("No STT engine configured.")
        try:
            return self._stt[engine_id]
        except KeyError as e:
            raise RegistryError(f"Unknown STT model '{model}'.") from e

    def resolve_tts(self, model: str | None) -> TtsEngine:
        engine_id = self._model_aliases.get(model or "", model) or self._default_tts
        if engine_id is None:
            raise RegistryError("No TTS engine configured.")
        try:
            return self._tts[engine_id]
        except KeyError as e:
            raise RegistryError(f"Unknown TTS model '{model}'.") from e

    def resolve_voice(self, engine: TtsEngine, voice: str | None) -> str:
        available = {v.name for v in engine.capabilities().voices}
        if voice is None:
            if not available:
                raise RegistryError("TTS engine has no voices.")
            return next(iter(v.name for v in engine.capabilities().voices))
        resolved = self._voice_aliases.get(voice, voice)
        if resolved not in available:
            raise RegistryError(
                f"Unknown voice '{voice}'. Available: {sorted(available)}."
            )
        return resolved

    # ---- introspection ------------------------------------------------

    def capabilities(self) -> dict[str, Any]:
        return {
            "stt": [
                {
                    "id": e.id,
                    "default": e.id == self._default_stt,
                    **_stt_caps(e),
                }
                for e in self._stt.values()
            ],
            "tts": [
                {
                    "id": e.id,
                    "default": e.id == self._default_tts,
                    **_tts_caps(e),
                }
                for e in self._tts.values()
            ],
        }

    def model_ids(self) -> list[str]:
        return sorted({*self._stt.keys(), *self._tts.keys()})


def _stt_caps(e: SttEngine) -> dict[str, Any]:
    c = e.capabilities()
    return {
        "languages": c.languages,
        "streaming": c.streaming,
        "max_audio_seconds": c.max_audio_seconds,
        "supports_timestamps": c.supports_timestamps,
    }


def _tts_caps(e: TtsEngine) -> dict[str, Any]:
    c = e.capabilities()
    return {
        "languages": c.languages,
        "sample_rate": c.sample_rate,
        "streaming": c.streaming,
        "supports_cloning": c.supports_cloning,
        "voices": [
            {"name": v.name, "language": v.language, "speakers": v.speakers}
            for v in c.voices
        ],
    }
