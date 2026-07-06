# Product Requirements Document (PRD) — Voice Service

**Version:** 0.1 (draft)
**Date:** 2026-07-06
**Owner:** anup.acharya@amniltech.com
**Related:** [BRD](../BRD/BRD.md) · [ARD](../ARD/ARD.md) · [Discussions](../discussion/)

---

## 1. Overview

A microservice exposing **Speech-to-Text (STT)** and **Text-to-Speech (TTS)** over **OpenAI-compatible** APIs, with **streaming and non-streaming** modes, dual transports (**REST** + **gRPC**), local **ONNX** models (sherpa-onnx OmniASR for STT, Piper for TTS) for **Nepali + English**, and a **modular engine layer** so future GPU models and **voice cloning** slot in without breaking consumers.

---

## 2. Goals & Non-Goals

### Goals
- OpenAI drop-in compatibility (change base URL, nothing else).
- Minimal latency; real-time-capable streaming for STT and TTS.
- Nepali + English at launch.
- Pluggable engines (ONNX now; GPU/cloud/cloning later).
- Both REST (public/compat) and gRPC (internal/streaming).

### Non-Goals (v1)
- Voice cloning (reserved by architecture, not shipped).
- GPU inference (escape hatch only).
- Browser gRPC-Web, telephony, audio storage.

---

## 3. Personas & User Stories

| Persona | Story |
|---------|-------|
| App developer | *As a developer, I POST an audio file to `/v1/audio/transcriptions` and get text back, using my existing OpenAI client, so I don't learn a new API.* |
| Real-time UX developer | *As a developer building live captions, I stream audio and receive partial transcripts with low latency.* |
| Chatbot developer | *As a chatbot dev, I send assistant text to `/v1/audio/speech` and stream audio bytes to the user as they're generated.* |
| PCA batch consumer | *As a batch pipeline, I transcribe many recordings efficiently via gRPC.* |
| Nepali-speaking end user | *As a user, I speak Nepali and hear natural Nepali responses.* |
| Platform operator | *As an operator, I see latency/throughput/error metrics and can swap models via config.* |

---

## 4. Functional Requirements

### 4.1 STT (Speech-to-Text)

| ID | Requirement |
|----|-------------|
| FR-STT-1 | Transcribe uploaded audio (WAV/MP3/FLAC; 16 kHz internal) to text. |
| FR-STT-2 | Support **Nepali** and **English**; accept explicit `language` and support auto-detect where the model allows. |
| FR-STT-3 | **Non-streaming (batch):** full file → full transcript (one response). |
| FR-STT-4 | **Streaming:** accept audio chunks; VAD-segment into ≤40 s utterances; emit a transcript per endpointed segment (utterance-granularity partials, since OmniASR CTC is offline). Word-level partials require a future online engine. |
| FR-STT-5 | OpenAI-compatible response shapes: `json`, `text`, `verbose_json` (segments/timestamps where available). |
| FR-STT-6 | Optional **VAD** (voice activity detection) to segment/endpoint streaming audio (sherpa-onnx provides Silero VAD). |
| FR-STT-7 | Return word/segment timestamps when the engine supports them. |

### 4.2 TTS (Text-to-Speech)

| ID | Requirement |
|----|-------------|
| FR-TTS-1 | Synthesize text → audio for **Nepali** and **English**. |
| FR-TTS-2 | **Non-streaming:** full text → complete audio file (WAV/MP3/Opus/PCM). |
| FR-TTS-3 | **Streaming:** emit audio bytes as generated (sentence/chunk granularity) for low time-to-first-audio. |
| FR-TTS-4 | Voice selection via a `voice` parameter mapped to Piper voice models. |
| FR-TTS-5 | Controls: speed/length-scale; sample-rate/format selection. |
| FR-TTS-6 | (Reserved) voice-cloning parameters (`reference_audio`) — accepted by schema, rejected with clear "unsupported" until an engine provides it. |

### 4.3 Cross-cutting

| ID | Requirement |
|----|-------------|
| FR-X-1 | **Two transports:** REST (+SSE/chunked) and gRPC (unary + streaming), same core logic. |
| FR-X-2 | **Model registry / config:** engines and voices declared in config; hot-selectable per request. |
| FR-X-3 | **Health/readiness** endpoints; model warm-up on startup (no cold-load on first request). |
| FR-X-4 | **Auth** (API key) + **rate limiting**. |
| FR-X-5 | **Observability:** structured logs, latency/throughput/error metrics, tracing (Langfuse/OTel). Never log raw audio or transcripts at info level. |
| FR-X-6 | **Capabilities endpoint:** list available engines, languages, voices, and features (e.g. cloning=false). |

---

## 5. API Surface (OpenAI-compatible)

> Full request/response mapping in [Discussion 005](../discussion/005-openai-compatibility.md).

### 5.1 STT — `POST /v1/audio/transcriptions`
- **Body:** `multipart/form-data` — `file`, `model`, `language`, `response_format`, `stream`, `temperature`.
- **Non-streaming response:** `{ "text": "...", ... }` (or `verbose_json` with segments).
- **Streaming (`stream=true`):** **SSE** — `transcript.text.delta` (partials) then `transcript.text.done` (final).

### 5.2 STT translation — `POST /v1/audio/translations`
- STT → English text (where the model supports translation).

### 5.3 TTS — `POST /v1/audio/speech`
- **Body:** `application/json` — `model`, `input`, `voice`, `response_format` (`mp3|opus|wav|pcm`), `speed`, `stream_format`.
- **Non-streaming:** audio bytes (full file).
- **Streaming:** chunked HTTP audio bytes (and/or SSE audio events) as generated.

### 5.4 Capabilities — `GET /v1/audio/capabilities` *(extension)*
- Lists engines, languages, voices, features. Not in OpenAI spec; namespaced as an extension.

### 5.5 gRPC service (internal)
```proto
service VoiceService {
  rpc Transcribe (TranscribeRequest) returns (TranscribeResponse);
  rpc TranscribeStream (stream AudioChunk) returns (stream TranscriptEvent);
  rpc Synthesize (SynthesizeRequest) returns (SynthesizeResponse);
  rpc SynthesizeStream (SynthesizeRequest) returns (stream AudioChunk);
  rpc GetCapabilities (Empty) returns (Capabilities);
}
```

---

## 6. Non-Functional Requirements

### 6.1 Latency (targets, CPU / ONNX, to validate on target hardware)

| Metric | Target |
|--------|--------|
| STT streaming **partial** latency (audio-in → partial-out) | ≤ 300 ms |
| STT batch **RTF** (real-time factor) | < 0.5 (2× faster than realtime) |
| TTS **time-to-first-audio** (streaming) | ≤ 300 ms |
| TTS **RTF** | < 0.5 |
| Service **overhead** (excl. inference) per request | ≤ 20 ms p50, ≤ 50 ms p99 |

> Latency budget breakdown and tactics in [Discussion 003](../discussion/003-streaming-strategy.md).

### 6.2 Other NFRs

| Area | Requirement |
|------|-------------|
| Throughput | Serve concurrent requests via warm engine pool + async offload; scale horizontally (stateless). |
| Availability | Stateless replicas behind LB; health/readiness gating. |
| Modularity | New engine = implement interface + register; **zero** public-API change. |
| Portability | Runs CPU-only; container image; no GPU required for v1. |
| Security | API-key auth; input validation (Pydantic); size limits; no audio/PII in logs; data stays on-prem. |
| Observability | Metrics (latency, RTF, QPS, errors), traces, structured logs. |
| Config | Env + settings file; models/voices declared, not hardcoded. |
| Consistency | FastAPI + Python + GitLab CI, matching the monorepo. |

---

## 7. Models (v1)

| Capability | Engine (model id) | Measured (CPU) | Notes |
|-----------|-------------------|----------------|-------|
| STT | **OmniASR CTC-300M v2** via sherpa-onnx (`csukuangfj2/sherpa-onnx-omnilingual-asr-…-300M-ctc-v2`) | RTF 0.29–0.40; EN 34.6% / NE 61.7% WER | ONNX Runtime, 16 kHz in, Apache-2.0. **Offline CTC, ≤40 s per inference** → streaming via VAD-chunking. Silero VAD for endpointing. |
| TTS | **Piper** (`rhasspy/piper-voices`) | RTF 0.06–0.12; EN 9–11% / NE 52–63% rt-WER | ONNX, **22050 Hz**, per-voice `.onnx`+`.onnx.json`. Voices: `en_US-amy`, `ne_NP-google` (18-spk), `ne_NP-chitwan`. No cloning. |
| TTS+cloning (**v2, GPU**) | **OmniVoice** (`k2-fsa/OmniVoice`) | GPU RTF 0.20–0.35; CPU unusable | Apache-2.0 diffusion-LM; **voice cloning from ~3 s reference**; reserved as future `CloningCapable` GPU engine. |

> All numbers are from the on-device benchmark report ([Discussion 006](../discussion/006-wav2vec2-to-onnx-pivot.md)). English is strong; **Nepali is moderate** (open validation). The prior **Wav2Vec2/XLS-R** research is retained only as a fine-tune→ONNX-export path and fallback, not the serving path. Model files are already transferred to `models/` (gitignored).

---

## 8. Roadmap

| Phase | Deliverable |
|-------|-------------|
| **v1** | REST (OpenAI-compat) + SSE/chunked streaming; sherpa-onnx STT + Piper TTS; Nepali+English; CPU; auth+obs. |
| **v1.1** | gRPC transport (unary + streaming) sharing the core; streaming STT for internal consumers. |
| **v1.2** | More languages (Hindi, Khmer); VAD endpointing; verbose timestamps. |
| **v2** | GPU engine option (e.g. OmniVoice/larger ASR); **voice cloning** engine; gRPC-Web for browsers. |
| **Custom voice training** (parallel track) | **Custom-trained voices** — fine-tune a bespoke Nepali Piper voice; optionally fine-tune OmniASR/Wav2Vec2 STT → export to ONNX. Offline job, drops into the registry with no API change. See [Discussion 007](../discussion/007-custom-voice-training.md). |

---

## 9. Open Questions

1. Exact sherpa-onnx OmniASR model variant/checkpoint for Nepali — validate WER vs prior Wav2Vec2 Nepali (91%).
2. Piper Nepali voice availability/quality — do we need to train/fine-tune a Nepali Piper voice?
3. Streaming STT: server-side VAD endpointing vs client-driven chunk boundaries?
4. Which voice-cloning engine is the v2 target (XTTS / OpenVoice / F5 / OmniVoice)? Drives the cloning interface shape.
5. Concurrency model: in-process engine pool vs out-of-process gRPC worker (see [ARD](../ARD/ARD.md) §concurrency).

*See [ARD](../ARD/ARD.md) for how these requirements are realized.*
