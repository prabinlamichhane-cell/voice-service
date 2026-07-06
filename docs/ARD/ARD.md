# Architecture / Reference Design Document (ARD) — Voice Service

**Version:** 0.1 (draft)
**Date:** 2026-07-06
**Owner:** anup.acharya@amniltech.com
**Related:** [BRD](../BRD/BRD.md) · [PRD](../PRD/PRD.md) · [Discussions](../discussion/)

---

## 1. Architectural Goals

1. **Modularity above all** — the model engine is a plug-in behind a stable interface. ONNX today; GPU/cloud/voice-cloning later, with **zero** change to consumers.
2. **Low latency** — warm sessions, quantized ONNX, streaming, minimal glue overhead.
3. **Dual transport** — REST (OpenAI-compatible, public) + gRPC (internal/streaming), sharing one core.
4. **Stateless & horizontally scalable** — no session state in the service; scale by replicas.
5. **Observable & secure** — metrics/traces/logs; on-prem, API-key auth, no PII in logs.

---

## 2. Layered Architecture (the key idea)

The whole design is four layers with **strict downward dependencies**. Business logic lives only in the Core. Transports and Engines are interchangeable adapters at the edges.

```
┌──────────────────────────────────────────────────────────────────────┐
│  TRANSPORT LAYER (adapters — no business logic)                        │
│  ┌────────────────────────────┐   ┌───────────────────────────────┐   │
│  │ REST (FastAPI)             │   │ gRPC (grpcio / protobuf)      │   │
│  │  /v1/audio/transcriptions  │   │  Transcribe / TranscribeStream│   │
│  │  /v1/audio/speech          │   │  Synthesize / SynthesizeStream│   │
│  │  SSE + chunked streaming   │   │  unary + bidi streaming       │   │
│  └────────────┬───────────────┘   └───────────────┬───────────────┘   │
│               └───────────────┬───────────────────┘                   │
├───────────────────────────────▼───────────────────────────────────────┤
│  APPLICATION CORE  (transport- & engine-agnostic)                      │
│   • DTOs (Pydantic)  • validation  • auth/rate-limit hooks             │
│   • request routing → engine selection (model registry)               │
│   • audio pre/post-processing (decode, resample→16k, encode)          │
│   • streaming orchestration (async generators)                        │
│   • observability (metrics, tracing, structured logs)                 │
├───────────────────────────────┬───────────────────────────────────────┤
│  ENGINE INTERFACE (abstract contracts — THE stable boundary)          │
│    SttEngine:  transcribe(), transcribe_stream()                       │
│    TtsEngine:  synthesize(), synthesize_stream()                       │
│    + Capabilities(), warmup()   + optional CloningCapable mixin        │
├──────────┬───────────────────┬───────────────────┬────────────────────┤
│  ENGINE IMPLEMENTATIONS (plug-ins, discovered via registry)           │
│  ┌────────────────┐ ┌──────────────┐ ┌───────────┐ ┌───────────────┐  │
│  │ SherpaOnnxStt  │ │  PiperTts    │ │ future:   │ │ future:       │  │
│  │ (OmniASR,ONNX) │ │  (ONNX)      │ │ GpuAsr    │ │ CloningTts    │  │
│  │ CPU            │ │  CPU         │ │ (OmniVoice│ │ (XTTS/F5/...) │  │
│  └────────────────┘ └──────────────┘ └───────────┘ └───────────────┘  │
│         │                  │            (in-proc OR out-of-proc gRPC worker)
│  ┌──────▼──────────────────▼──────────────────────────────────────┐   │
│  │ RUNTIME BACKENDS: ONNX Runtime (v1) | CUDA/TensorRT | remote API│   │
│  └─────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────────────┘
```

**Rule of thumb:** a transport translates wire ⇄ DTO and calls the Core; the Core validates/routes/pre-processes and calls an Engine; an Engine does inference. Nothing skips a layer.

---

## 3. Engine Interface (the extension seam)

The contract every model plugs into. Keep it **transport-agnostic**, **async**, and **streaming-first** (batch is a degenerate stream).

```python
# core/engines/base.py  (illustrative)
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass

@dataclass(frozen=True)
class AudioChunk:
    pcm: bytes          # 16-bit PCM, mono
    sample_rate: int

@dataclass(frozen=True)
class TranscriptEvent:
    text: str
    is_final: bool
    segments: list | None = None   # timestamps when supported

@dataclass(frozen=True)
class EngineCapabilities:
    languages: list[str]
    streaming: bool
    voices: list[str] | None = None
    supports_cloning: bool = False
    supports_timestamps: bool = False

class SttEngine(ABC):
    @abstractmethod
    async def warmup(self) -> None: ...
    @abstractmethod
    def capabilities(self) -> EngineCapabilities: ...
    @abstractmethod
    async def transcribe(self, audio: AudioChunk, *, language: str | None) -> TranscriptEvent: ...
    @abstractmethod
    def transcribe_stream(
        self, audio: AsyncIterator[AudioChunk], *, language: str | None
    ) -> AsyncIterator[TranscriptEvent]: ...

class TtsEngine(ABC):
    @abstractmethod
    async def warmup(self) -> None: ...
    @abstractmethod
    def capabilities(self) -> EngineCapabilities: ...
    @abstractmethod
    async def synthesize(self, text: str, *, voice: str, language: str | None, speed: float) -> bytes: ...
    @abstractmethod
    def synthesize_stream(
        self, text: str, *, voice: str, language: str | None, speed: float
    ) -> AsyncIterator[AudioChunk]: ...

# Optional capability, kept OUT of the base so v1 engines don't fake it:
class CloningCapable(ABC):
    @abstractmethod
    async def synthesize_cloned(
        self, text: str, *, reference_audio: bytes, language: str | None
    ) -> bytes: ...
```

**Why this shape works for the future:**
- A **GPU ASR** (OmniVoice/larger) implements `SttEngine` — the Core never knows the difference.
- **Voice cloning** is a *separate mixin* (`CloningCapable`). v1 Piper simply doesn't implement it; the Core reports `supports_cloning=false` and rejects cloning requests cleanly. When an XTTS/F5/OmniVoice engine arrives, it implements the mixin — no interface break.
- An engine can be **in-process** (ONNX) or an **out-of-process gRPC worker** (GPU box, or a Rust worker per [Discussion 002](../discussion/002-rust-vs-python.md)) behind the *same* interface via a `RemoteEngineProxy`.

---

## 4. Model Registry & Selection

- Engines + voices are declared in **config** (YAML/env), not hardcoded.
- On startup: instantiate configured engines, call `warmup()` (load ONNX sessions, run a dummy inference to JIT-warm), register by `model` id + language + capability.
- Per request: `model`/`voice`/`language` → registry resolves the engine. Unknown/unsupported → 4xx with a clear message.
- `GET /v1/audio/capabilities` reflects the registry (languages, voices, `supports_cloning`, etc.).

```yaml
# config/engines.yaml (illustrative — paths match the transferred models/ dir)
stt:
  - id: omniasr-ctc-v2                       # default STT
    impl: SherpaOnnxStt
    languages: [en, ne]                       # OmniASR supports 1600+; we expose en, ne (+ km later)
    model: models/sherpa-onnx/omniasr-ctc-300m-v2/model.onnx
    tokens: models/sherpa-onnx/omniasr-ctc-300m-v2/tokens.txt
    num_threads: 4
    mode: offline_ctc                         # NOT an online transducer — see note below
    max_audio_seconds: 40                     # HARD engine limit; segmenter must respect this
    vad: silero                               # endpointing for chunked/"streaming" decode
tts:
  - id: piper                                 # default TTS
    impl: PiperTts
    sample_rate: 22050
    voices:
      - {name: en_US-amy-medium,     lang: en, speakers: 1,  model: models/piper/en_US-amy-medium.onnx}
      - {name: ne_NP-google-medium,  lang: ne, speakers: 18, model: models/piper/ne_NP-google-medium.onnx}
      - {name: ne_NP-chitwan-medium, lang: ne, speakers: 1,  model: models/piper/ne_NP-chitwan-medium.onnx}
```

> **Critical model properties** (from [Discussion 006](../discussion/006-wav2vec2-to-onnx-pivot.md)): OmniASR CTC-300M v2 is an **offline CTC recognizer** (`sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(...)`), **not** a native online/streaming model, and it accepts **≤40 s of audio per inference**. Therefore the Core's audio layer **must** VAD-segment audio into ≤40 s (ideally utterance-sized) chunks and decode each offline — this is how "streaming STT" is realized (partial per endpointed segment). Piper outputs **22050 Hz** and exposes `speaker_id`/`length_scale`/`noise_scale`/`volume` per call.

---

## 5. Transport Layer Detail

### 5.1 REST (FastAPI) — public, OpenAI-compatible
- `POST /v1/audio/transcriptions` — multipart; `stream=true` → **SSE** (`transcript.text.delta` / `.done`).
- `POST /v1/audio/translations` — STT→English.
- `POST /v1/audio/speech` — JSON; streaming → **chunked** audio bytes.
- `GET /v1/audio/capabilities` — extension.
- `GET /healthz`, `/readyz`.
- Mapping detail → [Discussion 005](../discussion/005-openai-compatibility.md).

### 5.2 gRPC — internal, high-performance
- `VoiceService` (see PRD §5.5): unary + server-streaming + client/bidi-streaming.
- Protobuf `.proto` is the typed contract; codegen for Python (and future Rust/Go/TS clients).
- Same Core calls; a gRPC handler is just another adapter.
- Streaming rationale → [Discussion 001](../discussion/001-grpc-vs-rest.md) & [003](../discussion/003-streaming-strategy.md).

---

## 6. Streaming Design (summary; full detail in Discussion 003)

- **Everything is an async generator** internally. Batch = collect the generator to completion.
- **STT streaming:** `AsyncIterator[AudioChunk]` in → `AsyncIterator[TranscriptEvent]` out. Because OmniASR CTC is **offline** with a **≤40 s cap**, streaming = **Silero VAD endpoints utterances → each segment decoded offline → one `TranscriptEvent` per segment** (near-real-time partials at utterance granularity, not word-by-word). REST exposes via SSE; gRPC via native streams. A future online transducer engine could emit true word-level partials behind the same interface.
- **TTS streaming:** synthesize per sentence/segment; yield `AudioChunk`s as ready → low **time-to-first-audio**. REST via chunked transfer; gRPC via server-stream.
- **Backpressure:** gRPC/HTTP2 handle it natively; for SSE/chunked, bound internal queues.

---

## 7. Concurrency Model

- Service is **async** (FastAPI/asyncio). Inference is CPU-bound C++ (sherpa-onnx/Piper via ONNX Runtime).
- **Offload inference off the event loop:** run engine calls in a bounded **thread/process pool** so the GIL/CPU work doesn't block async I/O. ONNX Runtime releases the GIL during native inference → threads give real parallelism for the native portion.
- **Warm engine pool:** pre-loaded ONNX sessions; configure ORT `intra_op`/`inter_op` threads deliberately (over-threading hurts latency under concurrency).
- **Scaling:** stateless replicas behind a load balancer; scale out for throughput.
- **Escape hatch:** if p99 tail latency is glue/GIL-bound (measured, not assumed), extract a heavy engine to an **out-of-process gRPC worker** (Python or Rust) behind `RemoteEngineProxy` — a config swap, not a rewrite.

---

## 8. Latency Budget (CPU / ONNX target — to validate)

```
STT (streaming partial):
  audio decode/resample ──►  ≤10ms
  ONNX inference (chunk)  ──► dominant (model-bound)
  serialize/SSE frame     ──►  <2ms
  ─────────────────────────────────────
  target audio-in → partial-out: ≤300ms

TTS (streaming, first chunk):
  text normalize/phonemize ──► ≤15ms
  Piper ONNX (first segment)──► dominant
  encode (wav/opus) + flush ──► ≤10ms
  ─────────────────────────────────────
  target time-to-first-audio: ≤300ms

Service overhead (non-model): ≤20ms p50 / ≤50ms p99
```
Levers: int8-quantized models, warm sessions, correct ORT threading, streaming/chunking, skip needless transcodes. Language choice is **not** a lever (see Discussion 002).

---

## 9. Proposed Repository Layout

```
voice_service/
├── docs/                      # this documentation set
├── src/voice_service/
│   ├── main.py                # FastAPI app + lifespan (warmup) 
│   ├── config/                # settings (pydantic-settings), engines.yaml loader
│   ├── transports/
│   │   ├── rest/              # FastAPI routers (OpenAI-compatible)
│   │   └── grpc/              # grpc servicer + generated stubs
│   ├── proto/                 # .proto definitions
│   ├── core/
│   │   ├── dto.py             # Pydantic request/response models
│   │   ├── audio.py           # decode/resample(16k)/encode
│   │   ├── registry.py        # engine/voice registry + selection
│   │   ├── streaming.py       # async-generator orchestration
│   │   └── engines/
│   │       ├── base.py        # SttEngine/TtsEngine/CloningCapable
│   │       ├── sherpa_onnx_stt.py
│   │       ├── piper_tts.py
│   │       └── remote_proxy.py# out-of-process (gRPC) engine adapter
│   ├── observability/         # metrics, tracing, logging
│   └── security/              # auth, rate limit, validation
├── tests/
├── models/                    # (gitignored) downloaded ONNX models
├── Dockerfile
├── pyproject.toml
└── .gitlab-ci.yml
```

---

## 10. Deployment & Ops

- **Container:** single image, CPU base; ONNX Runtime CPU EP. Models mounted/volumed (not baked) so they update independently.
- **Startup:** load config → instantiate engines → `warmup()` → mark ready (`/readyz`) only after warm.
- **Scaling:** horizontal, stateless. GPU engines (v2) run as separate pools/workers.
- **CI/CD:** GitLab CI (branch → MR → review → merge), matching the monorepo.
- **Observability:** Langfuse/OTel traces, Prometheus-style metrics (RTF, TTFA, partial latency, QPS, errors), structlog. **Never** log raw audio/transcripts at info level.
- **Security:** API-key auth, request size limits, Pydantic validation, on-prem only.

---

## 11. Key Architectural Decisions (ADRs, summarized)

| ADR | Decision | Rationale | Detail |
|-----|----------|-----------|--------|
| ADR-1 | Python + FastAPI runtime | Model-bound latency; ecosystem & org fit; Rust seam reserved | [Disc 002](../discussion/002-rust-vs-python.md) |
| ADR-2 | REST + gRPC, one core | REST = compat contract; gRPC = streaming/internal | [Disc 001](../discussion/001-grpc-vs-rest.md) |
| ADR-3 | Abstract engine interface + registry | Swap ONNX↔GPU↔cloud; add cloning without API break | §3, [Disc 004](../discussion/004-model-abstraction-voice-cloning.md) |
| ADR-4 | Streaming-first (async generators) | Batch is a degenerate stream; low TTFA/partial latency | [Disc 003](../discussion/003-streaming-strategy.md) |
| ADR-5 | sherpa-onnx (STT) + Piper (TTS) on ONNX/CPU for v1 | Low latency, no GPU, Nepali+English, self-hosted | [Disc 006](../discussion/006-wav2vec2-to-onnx-pivot.md) |
| ADR-6 | Cloning as optional mixin, not base | v1 engines don't fake unsupported features | §3 |
| ADR-7 | In-process engines v1; out-of-process gRPC worker only when measured | Avoid premature process split | §7 |

---

## 12. Risks & Mitigations (technical)

| Risk | Mitigation |
|------|-----------|
| Nepali Piper voice quality/availability | Validate early; option to train/fine-tune a Piper voice; keep TTS engine swappable |
| CPU latency under concurrency | ORT threading tuning, quantization, engine pool, gRPC worker escape hatch |
| Interface churn as GPU/cloning lands | Keep base minimal + capabilities-driven; new features via mixins |
| Streaming complexity (SSE/chunked/backpressure) | Single async-generator core; transports are thin adapters |

*See discussion notes for the reasoning behind each decision.*
