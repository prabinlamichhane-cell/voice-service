from __future__ import annotations

from fastapi.testclient import TestClient

from voice_service.config.settings import Settings
from voice_service.main import create_app


def test_health_and_ready(client: TestClient):
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.get("/readyz").json()["status"] == "ready"


def test_transcription_json(client: TestClient, wav_bytes: bytes):
    resp = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", wav_bytes, "audio/wav")},
        data={"language": "ne"},
    )
    assert resp.status_code == 200
    assert "lang=ne" in resp.json()["text"]


def test_transcription_verbose_json(client: TestClient, wav_bytes: bytes):
    resp = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", wav_bytes, "audio/wav")},
        data={"response_format": "verbose_json"},
    )
    body = resp.json()
    assert body["task"] == "transcribe"
    assert body["duration"] > 0
    assert body["segments"]


def test_transcription_streaming_sse(client: TestClient, wav_bytes: bytes):
    resp = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", wav_bytes, "audio/wav")},
        data={"stream": "true"},
    )
    assert resp.status_code == 200
    assert "transcript.text.done" in resp.text
    assert "[DONE]" in resp.text


def test_transcription_rejects_garbage_audio(client: TestClient):
    resp = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"not audio", "audio/wav")},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "invalid_audio"


def test_speech_wav(client: TestClient):
    resp = client.post(
        "/v1/audio/speech",
        json={"input": "Hello there.", "voice": "en_US-amy-medium"},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"
    assert resp.content[:4] == b"RIFF"


def test_speech_pcm_and_speed(client: TestClient):
    resp = client.post(
        "/v1/audio/speech",
        json={"input": "Hi.", "response_format": "pcm", "speed": 2.0},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/L16"
    assert len(resp.content) > 0


def test_speech_sse_stream(client: TestClient):
    resp = client.post(
        "/v1/audio/speech",
        json={"input": "One. Two. Three.", "stream_format": "sse"},
    )
    assert resp.status_code == 200
    assert "speech.audio.delta" in resp.text
    assert "speech.audio.done" in resp.text


def test_speech_cloning_unsupported(client: TestClient):
    resp = client.post(
        "/v1/audio/speech",
        json={"input": "Clone me", "reference_audio": "Zm9v"},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "unsupported_feature"


def test_models_and_capabilities(client: TestClient):
    assert client.get("/v1/models").json()["object"] == "list"
    caps = client.get("/v1/audio/capabilities").json()
    assert caps["tts"][0]["supports_cloning"] is False


def test_auth_required():
    settings = Settings(use_fake_engines=True, require_auth=True, api_keys=["secret"])
    with TestClient(create_app(settings)) as c:
        assert c.get("/v1/models").status_code == 401
        ok = c.get("/v1/models", headers={"Authorization": "Bearer secret"})
        assert ok.status_code == 200
