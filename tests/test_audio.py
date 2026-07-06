from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf

from voice_service.core import audio as a


def _wav(freq: float, sr: int, seconds: float) -> bytes:
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    sig = (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, sig, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_decode_mono_and_samplerate():
    audio, sr = a.decode_to_float_mono(_wav(440, 22050, 0.5))
    assert sr == 22050
    assert audio.ndim == 1
    assert len(audio) == pytest.approx(11025, abs=2)


def test_prepare_for_stt_resamples_to_16k():
    pcm = a.prepare_for_stt(_wav(440, 44100, 1.0), target_sr=16000)
    # 1 second at 16 kHz, PCM16 => 16000 samples * 2 bytes
    assert len(pcm) == pytest.approx(16000 * 2, abs=8)


def test_pcm_roundtrip():
    audio = (0.3 * np.sin(np.linspace(0, 6.28, 1000))).astype(np.float32)
    back = a.pcm16_to_float(a.float_to_pcm16(audio))
    assert np.allclose(audio, back, atol=1e-3)


def test_encode_wav_and_pcm():
    pcm = a.float_to_pcm16(np.zeros(16000, dtype=np.float32))
    wav, mime = a.encode_pcm16(pcm, 16000, "wav")
    assert mime == "audio/wav"
    assert wav[:4] == b"RIFF"
    raw, mime2 = a.encode_pcm16(pcm, 16000, "pcm")
    assert mime2 == "audio/L16"
    assert raw == pcm


def test_encode_rejects_unknown_format():
    with pytest.raises(a.AudioError):
        a.encode_pcm16(b"\x00\x00", 16000, "mp3xyz")


def test_split_pcm16_windows():
    sr = 16000
    pcm = b"\x00\x00" * sr * 5  # 5 seconds
    windows = a.split_pcm16(pcm, sr, max_seconds=2.0)
    assert len(windows) == 3  # 2 + 2 + 1
    assert sum(len(w) for w in windows) == len(pcm)


def test_split_sentences_latin_and_devanagari():
    assert a.split_sentences("Hello world. How are you?") == [
        "Hello world.",
        "How are you?",
    ]
    assert a.split_sentences("नमस्ते। कस्तो छ?") == ["नमस्ते।", "कस्तो छ?"]
    assert a.split_sentences("   ") == []
