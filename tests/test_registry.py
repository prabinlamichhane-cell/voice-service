from __future__ import annotations

import pytest

from voice_service.config.settings import Settings
from voice_service.core.registry import Registry, RegistryError


@pytest.fixture
def registry() -> Registry:
    return Registry.from_config(Settings(use_fake_engines=True))


def test_default_engines_resolve(registry: Registry):
    assert registry.resolve_stt(None).id == "omniasr-ctc-v2"
    assert registry.resolve_tts(None).id == "piper"


def test_model_aliases(registry: Registry):
    # whisper-1 -> omniasr-ctc-v2, tts-1 -> piper (from config/engines.yaml)
    assert registry.resolve_stt("whisper-1").id == "omniasr-ctc-v2"
    assert registry.resolve_tts("tts-1").id == "piper"


def test_unknown_model_raises(registry: Registry):
    with pytest.raises(RegistryError):
        registry.resolve_stt("does-not-exist")


def test_voice_resolution_and_alias(registry: Registry):
    tts = registry.resolve_tts(None)
    assert registry.resolve_voice(tts, "en_US-amy-medium") == "en_US-amy-medium"
    # alloy -> en_US-amy-medium (voice alias from config)
    assert registry.resolve_voice(tts, "alloy") == "en_US-amy-medium"


def test_unknown_voice_raises(registry: Registry):
    tts = registry.resolve_tts(None)
    with pytest.raises(RegistryError):
        registry.resolve_voice(tts, "nonexistent-voice")


def test_capabilities_shape(registry: Registry):
    caps = registry.capabilities()
    assert caps["stt"] and caps["tts"]
    assert caps["tts"][0]["supports_cloning"] is False
    assert any(v["name"] == "en_US-amy-medium" for v in caps["tts"][0]["voices"])
