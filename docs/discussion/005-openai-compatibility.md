# Discussion 005 — OpenAI API Compatibility Mapping

**Status:** Reference — the compatibility contract
**Date:** 2026-07-06

---

## Goal

Existing OpenAI-SDK code should work against our service by **changing only the base URL** (and API key). We implement OpenAI's audio endpoints faithfully, add a small namespaced **extension** surface for what OpenAI doesn't cover (capabilities, Nepali specifics), and never break the documented shapes.

```python
# Client change is just this:
client = OpenAI(base_url="https://voice.internal.amnil/v1", api_key="...")
```

---

## Endpoint mapping

| OpenAI endpoint | We support | Notes |
|-----------------|-----------|-------|
| `POST /v1/audio/transcriptions` | ✅ | STT; batch + streaming (SSE) |
| `POST /v1/audio/translations` | ✅ | STT → English (where model supports) |
| `POST /v1/audio/speech` | ✅ | TTS; batch + streaming (chunked/SSE) |
| `GET  /v1/models` | ✅ | list our models (engine ids) |
| `GET  /v1/audio/capabilities` | ➕ extension | languages/voices/features (non-OpenAI, namespaced) |

---

## STT — `POST /v1/audio/transcriptions`

**Request (`multipart/form-data`):**
| Field | OpenAI | Ours |
|-------|--------|------|
| `file` | audio file | ✅ WAV/MP3/FLAC (resampled to 16 kHz internally) |
| `model` | e.g. `whisper-1` | our engine id (e.g. `omniasr-sherpa`); accept `whisper-1` as alias to default |
| `language` | ISO-639-1 | ✅ `ne`, `en` (+ auto where supported) |
| `response_format` | `json\|text\|srt\|verbose_json\|vtt` | ✅ `json`, `text`, `verbose_json`; `srt`/`vtt` where timestamps available |
| `temperature` | float | accepted (may be no-op for deterministic engines) |
| `stream` | bool | ✅ → SSE |
| `timestamp_granularities[]` | `word\|segment` | supported when the engine emits timestamps |

**Non-streaming response (`json`):**
```json
{ "text": "नमस्ते, कस्तो छ?" }
```
**`verbose_json`:** adds `language`, `duration`, `segments[]` (and `words[]` if requested) — populated when the engine provides timestamps.

**Streaming (`stream=true`) — SSE:**
```
data: {"type":"transcript.text.delta","delta":"नम"}
data: {"type":"transcript.text.delta","delta":"स्ते"}
data: {"type":"transcript.text.done","text":"नमस्ते"}
data: [DONE]
```
(Event names mirror OpenAI's streaming transcription.)

---

## TTS — `POST /v1/audio/speech`

**Request (`application/json`):**
| Field | OpenAI | Ours |
|-------|--------|------|
| `model` | `tts-1`, `gpt-4o-mini-tts` | our engine id (e.g. `piper`); accept `tts-1` as alias |
| `input` | text | ✅ |
| `voice` | `alloy`, `nova`, … | our voice ids (e.g. `ne_NP-default`, `en_US-default`); map OpenAI voice names → nearest default |
| `response_format` | `mp3\|opus\|aac\|flac\|wav\|pcm` | ✅ `mp3`, `opus`, `wav`, `pcm` (subset per encoders available) |
| `speed` | 0.25–4.0 | ✅ mapped to Piper length-scale |
| `stream_format` | `audio\|sse` | ✅ `audio` (chunked bytes) default; `sse` optional |
| `language` | (n/a) | ➕ extension: explicit `ne`/`en` when voice is ambiguous |
| `reference_audio` | (n/a) | ➕ **reserved** for cloning; `400 unsupported_feature` until a cloning engine is registered ([Disc 004](./004-model-abstraction-voice-cloning.md)) |

**Non-streaming response:** raw audio bytes, `Content-Type` per format (e.g. `audio/mpeg`).
**Streaming:** chunked audio bytes as generated (low time-to-first-audio), or SSE audio events when `stream_format=sse`.

---

## Errors — OpenAI-shaped

```json
{ "error": { "message": "Voice cloning is not supported by engine 'piper'.",
             "type": "invalid_request_error",
             "param": "reference_audio",
             "code": "unsupported_feature" } }
```
Use OpenAI's error envelope so SDK error handling works unchanged.

---

## Compatibility guardrails

- **Accept OpenAI model/voice names as aliases** to our defaults so unmodified sample code runs (`whisper-1`→default STT, `tts-1`→Piper, `alloy`→a default voice).
- **Extensions are additive & namespaced** (`/v1/audio/capabilities`, extra body fields) — never change the meaning of a standard field.
- **Version our API** so future divergence from OpenAI is explicit.
- **Document the subset:** formats/features we don't support return clear errors, not silent wrong behavior.

---

## Decision

Implement OpenAI's `transcriptions` / `translations` / `speech` faithfully (batch + streaming), alias OpenAI model/voice names to our defaults, and add only additive, namespaced extensions (capabilities, `language`, reserved `reference_audio`). Drop-in for existing clients; honest about the supported subset.
