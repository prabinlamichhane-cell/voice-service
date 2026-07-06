# Voice Service

Modular, low-latency **TTS + STT microservice** with **OpenAI-compatible** REST APIs,
streaming + non-streaming, a pluggable engine layer (ONNX today, GPU/cloud/voice-cloning
later), running **sherpa-onnx OmniASR** (STT) and **Piper** (TTS) for **English + Nepali**.

📚 Full design docs: [`docs/`](./docs/) — [BRD](./docs/BRD/BRD.md) ·
[PRD](./docs/PRD/PRD.md) · [ARD](./docs/ARD/ARD.md) · [discussions](./docs/discussion/).

## Quick start

```bash
# 1. Install (base deps only — runs with fake engines, no models needed)
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"

# 2a. Run against fake engines (no models, great for dev/integration)
VOICE_SERVICE_USE_FAKE_ENGINES=true voice-service

# 2b. Run for real: install engine runtimes + ensure models/ is populated
uv pip install -e ".[engines]"      # sherpa-onnx + piper-tts
voice-service                        # loads models/ (see models/README.md)
```

Server listens on `:8000` (`VOICE_SERVICE_PORT`). Warmup loads models at startup;
`/readyz` returns 503 until warm.

## API (OpenAI-compatible)

| Method & path | Purpose |
|---------------|---------|
| `POST /v1/audio/transcriptions` | STT (multipart). `stream=true` → SSE partials. |
| `POST /v1/audio/translations` | STT → English (best-effort; see docs). |
| `POST /v1/audio/speech` | TTS (JSON). `stream_format=sse` → streamed audio. |
| `GET  /v1/models` | List engine ids. |
| `GET  /v1/audio/capabilities` | Languages, voices, features (extension). |
| `GET  /healthz`, `/readyz` | Health / readiness. |

```bash
# Transcribe
curl -s localhost:8000/v1/audio/transcriptions -F file=@clip.wav -F language=ne

# Synthesize
curl -s localhost:8000/v1/audio/speech \
  -H 'content-type: application/json' \
  -d '{"input":"नमस्ते","voice":"ne_NP-google-medium","response_format":"wav"}' \
  --output out.wav
```

Point any OpenAI client at `http://localhost:8000/v1` — model/voice names like
`whisper-1`, `tts-1`, `alloy` are aliased to our defaults.

## Configuration

- **Engines & voices:** [`config/engines.yaml`](./config/engines.yaml).
- **Runtime:** env vars prefixed `VOICE_SERVICE_` (see [`.env.example`](./.env.example)).
- **Models:** [`models/`](./models/) (gitignored weights; see `models/README.md`).

## Architecture (one core, swappable edges)

```
REST (OpenAI-compat)  ─┐
                        ├─► app core (DTO, validation, audio, routing)
gRPC (v1.1, planned)  ─┘        └─► engine interface ─► sherpa-onnx STT / Piper TTS
                                                        └─ (future: OmniVoice GPU + cloning)
```

Transports are thin adapters; all logic lives in the core. A new engine implements
the interface and registers in config — **no API change**. See [ARD](./docs/ARD/ARD.md).

## Development

```bash
pytest            # runs against fake engines — no models required
ruff check . && black --check . && mypy src
```

## Status

**v1 (this scaffold):** REST + SSE, sherpa-onnx STT + Piper TTS, English + Nepali, CPU.
**Next:** gRPC transport (v1.1), GPU + voice cloning via OmniVoice (v2), custom voice
training (POC) — see the [PRD roadmap](./docs/PRD/PRD.md).
