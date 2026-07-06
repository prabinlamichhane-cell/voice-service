from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from voice_service.config.settings import Settings
from voice_service.main import create_app


@pytest.fixture
def settings() -> Settings:
    return Settings(use_fake_engines=True, require_auth=False)


@pytest.fixture
def client(settings: Settings) -> TestClient:
    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture
def wav_bytes() -> bytes:
    """1 second of 440 Hz sine at 16 kHz, mono, as a WAV file."""
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    audio = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()
