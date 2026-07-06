"""Streamlit UI for the Voice Service.

Talks to the running service over its OpenAI-compatible REST API, with optional
SSE streaming for both STT (live partial transcripts) and TTS (audio chunks as
generated).
Run:  streamlit run ui/streamlit_app.py
Set the service URL via env VOICE_SERVICE_URL (default http://localhost:8000).
"""

from __future__ import annotations

import base64
import io
import json
import os
import wave
from collections.abc import Iterator

import httpx
import streamlit as st

DEFAULT_URL = os.environ.get("VOICE_SERVICE_URL", "http://localhost:8000")
TIMEOUT = 180

st.set_page_config(page_title="Voice Service", page_icon="🎙️", layout="centered")


def _headers() -> dict[str, str]:
    key = st.session_state.get("api_key", "")
    return {"Authorization": f"Bearer {key}"} if key else {}


def iter_sse(resp: httpx.Response) -> Iterator[dict | None]:
    """Yield parsed SSE `data:` payloads; None marks the terminal [DONE]."""
    for line in resp.iter_lines():
        if not line or not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload == "[DONE]":
            yield None
            return
        try:
            yield json.loads(payload)
        except json.JSONDecodeError:
            continue


def pcm_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


@st.cache_data(ttl=30, show_spinner=False)
def fetch_capabilities(base: str, key: str) -> dict | None:
    try:
        hdr = {"Authorization": f"Bearer {key}"} if key else {}
        r = httpx.get(f"{base}/v1/audio/capabilities", headers=hdr, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def service_ready(base: str) -> bool:
    try:
        return httpx.get(f"{base}/readyz", timeout=5).status_code == 200
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Sidebar — connection
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Connection")
    base_url = st.text_input("Service URL", value=DEFAULT_URL).rstrip("/")
    st.session_state["api_key"] = st.text_input(
        "API key (optional)", type="password", value=st.session_state.get("api_key", "")
    )
    if service_ready(base_url):
        st.success("Service ready ✅")
    else:
        st.error("Service not reachable / warming up ⏳")
    caps = fetch_capabilities(base_url, st.session_state["api_key"])
    if caps:
        stt_langs = sorted(
            {lang for e in caps.get("stt", []) for lang in e.get("languages", [])}
        )
        voices = [v["name"] for e in caps.get("tts", []) for v in e.get("voices", [])]
    else:
        stt_langs, voices = ["en", "ne"], ["en_US-amy-medium", "ne_NP-google-medium"]
    st.caption("Powered by OmniASR (sherpa-onnx) + Piper")

st.title("🎙️ Voice Service")
st.caption("Speech-to-Text and Text-to-Speech · English + Nepali")

tab_stt, tab_tts = st.tabs(["🗣️ Speech → Text", "🔊 Text → Speech"])

# --------------------------------------------------------------------------- #
# STT
# --------------------------------------------------------------------------- #
with tab_stt:
    st.subheader("Transcribe audio")
    source = st.radio(
        "Audio source", ["Upload file", "Record from mic"], horizontal=True
    )

    audio_bytes: bytes | None = None
    filename = "audio.wav"
    if source == "Upload file":
        up = st.file_uploader("Upload audio", type=["wav", "mp3", "flac", "ogg", "m4a"])
        if up is not None:
            audio_bytes = up.getvalue()
            filename = up.name
            st.audio(audio_bytes)
    else:
        rec = st.audio_input("Record from your microphone")
        if rec is not None:
            audio_bytes = rec.getvalue()
            filename = "recording.wav"

    col1, col2 = st.columns(2)
    lang_choice = col1.selectbox("Language", ["auto", *stt_langs])
    stream_stt = col2.checkbox(
        "Stream (live partials)",
        value=True,
        help="Show the transcript build up per segment as the audio is decoded.",
    )

    if st.button("Transcribe", type="primary", disabled=audio_bytes is None):
        data: dict[str, str] = {}
        if lang_choice != "auto":
            data["language"] = lang_choice
        files = {"file": (filename, audio_bytes, "audio/wav")}
        try:
            if stream_stt:
                out = st.empty()
                parts: list[str] = []
                with httpx.stream(
                    "POST",
                    f"{base_url}/v1/audio/transcriptions",
                    files=files,
                    data={**data, "stream": "true"},
                    headers=_headers(),
                    timeout=TIMEOUT,
                ) as resp:
                    if resp.status_code != 200:
                        st.error(f"{resp.status_code}: {resp.read().decode()}")
                    else:
                        for ev in iter_sse(resp):
                            if ev is None:
                                break
                            if ev.get("type") == "transcript.text.delta":
                                parts.append(ev.get("delta", ""))
                            elif ev.get("type") == "transcript.text.done":
                                parts.append(ev.get("text", ""))
                            out.text_area(
                                "Transcript (live)",
                                " ".join(p for p in parts if p).strip(),
                                height=160,
                            )
            else:
                with st.spinner("Transcribing…"):
                    r = httpx.post(
                        f"{base_url}/v1/audio/transcriptions",
                        files=files,
                        data=data,
                        headers=_headers(),
                        timeout=TIMEOUT,
                    )
                if r.status_code != 200:
                    st.error(f"{r.status_code}: {r.text}")
                else:
                    st.text_area("Transcript", r.json().get("text", ""), height=160)
        except Exception as e:  # noqa: BLE001
            st.error(f"Request failed: {e}")

# --------------------------------------------------------------------------- #
# TTS
# --------------------------------------------------------------------------- #
with tab_tts:
    st.subheader("Synthesize speech")
    text = st.text_area(
        "Text",
        value="Namaste! नेपाल एक सुन्दर देश हो। This is streamed sentence by sentence.",
        height=140,
        max_chars=8192,
    )
    c1, c2, c3 = st.columns(3)
    voice = c1.selectbox("Voice", voices or ["en_US-amy-medium"])
    speed = c2.slider("Speed", 0.5, 2.0, 1.0, 0.1)
    stream_tts = c3.checkbox(
        "Stream (SSE)",
        value=True,
        help="Receive audio chunks as Piper generates them (per sentence).",
    )

    if st.button("Synthesize", type="primary", disabled=not text.strip()):
        try:
            if stream_tts:
                status = st.empty()
                pcm = bytearray()
                sr = 22050
                chunks = 0
                with httpx.stream(
                    "POST",
                    f"{base_url}/v1/audio/speech",
                    json={
                        "input": text,
                        "voice": voice,
                        "speed": speed,
                        "stream_format": "sse",
                    },
                    headers=_headers(),
                    timeout=TIMEOUT,
                ) as resp:
                    if resp.status_code != 200:
                        st.error(f"{resp.status_code}: {resp.read().decode()}")
                    else:
                        for ev in iter_sse(resp):
                            if ev is None:
                                break
                            if ev.get("type") == "speech.audio.delta":
                                pcm += base64.b64decode(ev["audio"])
                                sr = ev.get("sample_rate", sr)
                                chunks += 1
                                status.info(
                                    f"🔊 streaming… {chunks} chunk(s), "
                                    f"{len(pcm) / 2 / sr:.1f}s buffered"
                                )
                        if pcm:
                            status.success(
                                f"Done — {chunks} chunk(s), {len(pcm) / 2 / sr:.1f}s"
                            )
                            wav = pcm_to_wav(bytes(pcm), sr)
                            st.audio(wav, format="audio/wav")
                            st.download_button(
                                "Download audio", wav, "speech.wav", "audio/wav"
                            )
            else:
                with st.spinner("Synthesizing…"):
                    r = httpx.post(
                        f"{base_url}/v1/audio/speech",
                        json={
                            "input": text,
                            "voice": voice,
                            "speed": speed,
                            "response_format": "wav",
                        },
                        headers=_headers(),
                        timeout=TIMEOUT,
                    )
                if r.status_code != 200:
                    st.error(f"{r.status_code}: {r.text}")
                else:
                    st.audio(r.content, format="audio/wav")
                    st.download_button(
                        "Download audio", r.content, "speech.wav", "audio/wav"
                    )
        except Exception as e:  # noqa: BLE001
            st.error(f"Request failed: {e}")
