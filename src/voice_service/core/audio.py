"""Audio pre/post-processing: decode, resample, encode, segment, sentence-split.

All STT input is normalised to 16 kHz mono PCM16; TTS output is encoded to the
requested container. Kept dependency-light (soundfile + soxr + numpy).
"""

from __future__ import annotations

import io
import re

import numpy as np
import soundfile as sf
import soxr

# response_format -> (soundfile format/subtype or "pcm", MIME type)
_ENCODERS: dict[str, tuple[str | None, str | None, str]] = {
    "wav": ("WAV", "PCM_16", "audio/wav"),
    "flac": ("FLAC", "PCM_16", "audio/flac"),
    "ogg": ("OGG", "VORBIS", "audio/ogg"),
    "opus": ("OGG", "OPUS", "audio/opus"),
    "pcm": (None, None, "audio/L16"),
}

SUPPORTED_TTS_FORMATS = tuple(_ENCODERS.keys())


class AudioError(ValueError):
    """Raised when audio cannot be decoded or encoded."""


def decode_to_float_mono(data: bytes) -> tuple[np.ndarray, int]:
    """Decode arbitrary audio bytes to (float32 mono samples in [-1, 1], sr)."""
    try:
        audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except (RuntimeError, sf.LibsndfileError) as e:
        raise AudioError(
            "Could not decode audio. Supported: WAV, FLAC, OGG "
            "(MP3 requires a libsndfile build with MP3 support)."
        ) from e
    mono = audio.mean(axis=1)  # downmix to mono
    return mono.astype(np.float32), int(sr)


def resample(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return audio
    return np.asarray(soxr.resample(audio, src_sr, dst_sr), dtype=np.float32)


def float_to_pcm16(audio: np.ndarray) -> bytes:
    clipped = np.clip(audio, -1.0, 1.0)
    return bytes((clipped * 32767.0).astype("<i2").tobytes())


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def prepare_for_stt(data: bytes, target_sr: int = 16000) -> bytes:
    """Decode any input to 16 kHz mono PCM16 bytes for an STT engine."""
    audio, sr = decode_to_float_mono(data)
    audio = resample(audio, sr, target_sr)
    return float_to_pcm16(audio)


def encode_pcm16(pcm: bytes, sample_rate: int, fmt: str) -> tuple[bytes, str]:
    """Encode mono PCM16 bytes into the requested format. Returns (bytes, mime)."""
    fmt = fmt.lower()
    if fmt not in _ENCODERS:
        raise AudioError(
            f"Unsupported response_format '{fmt}'. "
            f"Supported: {', '.join(SUPPORTED_TTS_FORMATS)}."
        )
    sf_format, subtype, mime = _ENCODERS[fmt]
    if sf_format is None:  # raw PCM
        return pcm, mime
    audio = pcm16_to_float(pcm)
    buf = io.BytesIO()
    try:
        with sf.SoundFile(
            buf,
            mode="w",
            samplerate=sample_rate,
            channels=1,
            format=sf_format,
            subtype=subtype,
        ) as f:
            f.write(audio)
    except (RuntimeError, sf.LibsndfileError) as e:
        raise AudioError(
            f"This libsndfile build cannot encode '{fmt}'. Try 'wav' or 'pcm'."
        ) from e
    return buf.getvalue(), mime


def split_pcm16(pcm: bytes, sample_rate: int, *, max_seconds: float) -> list[bytes]:
    """Split PCM16 bytes into <= max_seconds windows (2 bytes/sample, mono)."""
    if not pcm:
        return []
    bytes_per_window = int(max_seconds * sample_rate) * 2
    if bytes_per_window <= 0 or len(pcm) <= bytes_per_window:
        return [pcm]
    return [pcm[i : i + bytes_per_window] for i in range(0, len(pcm), bytes_per_window)]


_SENTENCE_RE = re.compile(r"[^.!?।॥\n]+[.!?।॥\n]*", re.UNICODE)


def split_sentences(text: str) -> list[str]:
    """Split text into sentences for streamed TTS.

    Handles Latin (. ! ?) and Devanagari (। ॥) terminators. Falls back to the
    whole string if no boundaries are found.
    """
    text = text.strip()
    if not text:
        return []
    parts = [m.group().strip() for m in _SENTENCE_RE.finditer(text)]
    parts = [p for p in parts if p]
    return parts or [text]
