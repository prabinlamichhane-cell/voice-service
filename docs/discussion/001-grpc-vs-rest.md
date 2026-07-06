# Discussion 001 — gRPC vs REST for the Transport Layer

**Status:** Decided — **support both; REST is the contract, gRPC is the fast path**
**Date:** 2026-07-06
**Question raised by:** Anup — *"I would like to explore gRPC over REST."*

---

## Plain-language version (read this first)

You asked "gRPC over REST" — as if we must choose one. **We don't.** Here's the idea in everyday terms:

- **REST and gRPC are just two "doors" into the same building.** REST is the public front door everyone already knows how to use (it's plain HTTP — `curl`, browsers, the OpenAI SDK all speak it). gRPC is a side door for staff — faster, but you need a special key (generated client stubs).
- **The "one core" is the building itself.** All the real work — validating the request, picking the model, decoding audio, running inference — lives in **one place** (the *application core* + *engine layer*). The two doors don't each have their own kitchen; they both lead to the same kitchen.
- **A "thin adapter" means each door does almost nothing.** A door's only job is to translate the outside format into our internal format and hand it to the core, then translate the answer back. It contains **no business logic**. So a bug we fix in the core is fixed for *both* doors at once — we never write the logic twice.

**Why bother with two doors?**
- **REST is mandatory** because our whole selling point is "OpenAI-compatible." OpenAI's audio API *is* REST/HTTP. If we only offered gRPC, no existing OpenAI client could talk to us — we'd break the one promise the project is built on. ("SSE" is just the standard HTTP way to stream results back token-by-token, like ChatGPT typing — we use it for live transcripts.)
- **gRPC is the fast lane** for the cases REST is clumsy at: continuous, two-way audio streaming (live conversation) and internal service-to-service calls. It's binary (smaller/faster than JSON), and it does real-time streaming *natively* instead of faking it.

**So the decision is:** ship REST first (it's required and unlocks all clients), then add gRPC as an *additional* door for streaming/internal callers — both wired to the same core, so it's extra plumbing, not a second product. The rest of this doc is the detailed justification.

---

## TL;DR

Don't pick one. Build the service so the **transport is a thin adapter over a shared core** (the engine interface). Then:

- **REST + SSE** = the *public, OpenAI-compatible* surface. Non-negotiable, because clients (SDKs, browsers, curl, existing tooling) expect `/v1/audio/transcriptions` and `/v1/audio/speech`. This is the compatibility contract the whole project is judged on.
- **gRPC (unary + bidirectional streaming)** = the *internal / high-performance* surface for service-to-service calls, low-latency streaming STT, and future multi-engine worker fan-out.

Both terminate in the **same engine layer**. Adding gRPC is an extra adapter, not a second implementation.

---

## Why REST must exist

The stated goal is **OpenAI request-compatible endpoints**. OpenAI's audio API is HTTP/REST:

- `POST /v1/audio/transcriptions` (multipart file upload) — STT
- `POST /v1/audio/translations` — STT→English
- `POST /v1/audio/speech` (JSON body, streamed audio bytes) — TTS

If we ship gRPC-only, we break every existing OpenAI client and lose the single biggest adoption lever. REST/HTTP is therefore **mandatory** regardless of what else we do. Streaming over REST uses **SSE** (partial transcripts) and **chunked transfer / HTTP streaming** (audio bytes) — exactly what OpenAI does.

---

## Why gRPC is attractive here

Voice is one of the few workloads where gRPC's advantages are *real*, not theoretical:

| Property | Why it matters for voice |
|----------|--------------------------|
| **Bidirectional streaming** | STT wants a continuous audio-in / partial-transcript-out stream. gRPC models this natively; REST fakes it with SSE + chunked upload. |
| **HTTP/2 multiplexing** | Many concurrent streams over one connection — no head-of-line blocking, fewer sockets. |
| **Protobuf binary framing** | Compact, fast to (de)serialize; less overhead than JSON+base64 for audio frames. Base64 in JSON inflates audio ~33%. |
| **Strong typed contract** | `.proto` is the single source of truth; codegen for Python/Rust/Go/TS clients. |
| **Backpressure & flow control** | Built into HTTP/2 — important for real-time audio so a slow consumer doesn't OOM the server. |
| **Lower per-message latency** | No JSON parse, no base64 decode on the hot path. |

For **real-time streaming STT** and **internal service-to-service** calls, gRPC is genuinely the better transport.

---

## Why NOT gRPC-only

| Concern | Detail |
|---------|--------|
| Browser support | Browsers can't speak raw gRPC; needs **gRPC-Web** + a proxy (Envoy). Adds a hop and ops burden. |
| OpenAI compatibility | The compat contract is HTTP/REST. gRPC can't satisfy it. |
| Tooling / debuggability | `curl`, Postman, logs, most API gateways speak HTTP. gRPC needs `grpcurl`, reflection, special tooling. |
| Ecosystem | Auth middleware, rate limiters, WAFs, CDNs are HTTP-first. |
| Client friction | Consumers must generate stubs; higher barrier than "POST a file". |

---

## The architecture that resolves it: transport adapters over one core

```
        ┌────────────── REST / HTTP2 (SSE, chunked) ──────────────┐
Clients │  POST /v1/audio/transcriptions   (OpenAI-compatible)     │
        │  POST /v1/audio/speech                                   │
        └──────────────────────────┬──────────────────────────────┘
                                    │
        ┌──────────── gRPC (unary + bidi streaming) ───────────────┐
Internal│  VoiceService.Transcribe / TranscribeStream              │
        │  VoiceService.Synthesize / SynthesizeStream              │
        └──────────────────────────┬──────────────────────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │   Shared application core      │
                    │   (DTOs, validation, routing)  │
                    └───────────────┬───────────────┘
                                    │
                    ┌───────────────▼───────────────┐
                    │   Engine interface             │
                    │   transcribe() / synthesize()  │
                    │   + streaming variants         │
                    └───────────────┬───────────────┘
              ┌─────────────────────┼─────────────────────┐
        sherpa-onnx STT        Piper TTS            future GPU/cloud
```

**Rule:** transports never contain business logic. They translate wire format ⇄ internal DTO, then call the core. A bug fixed in the core is fixed for both transports.

---

## Streaming: how each transport does it

| Direction | REST | gRPC |
|-----------|------|------|
| **STT input** | multipart upload (batch) or chunked request body (streaming) | client-streaming: audio frames pushed continuously |
| **STT output (partials)** | **SSE** — `data: {partial}` events, matching OpenAI's streaming transcription | server-streaming: partial/final transcript messages |
| **TTS output (audio)** | **chunked HTTP** — audio bytes streamed as generated (matches OpenAI `/v1/audio/speech` streaming) | server-streaming: audio chunk messages |
| **Full duplex** | not native (SSE is one-way) | **bidi streaming** — the natural fit for live conversation |

gRPC's bidirectional streaming is the one capability REST genuinely can't match cleanly. That's the strongest single argument for offering gRPC alongside REST.

---

## Rollout plan

1. **v1:** REST + SSE + chunked audio. OpenAI-compatible. Ships the contract, unblocks all clients.
2. **v1.1:** Add gRPC service (`.proto`) exposing the same operations, sharing the core + engine layer. Start with internal consumers and streaming STT.
3. **v2 (if needed):** gRPC-Web + Envoy for browser streaming; benchmark gRPC vs SSE latency under real load and steer traffic accordingly.

---

## Decision

- **Both transports, one core.** REST is the compatibility contract and default; gRPC is the performance/streaming path.
- Define the engine interface first so neither transport owns logic.
- Defer gRPC-Web/browser until a concrete need + numbers justify the proxy.

> gRPC isn't "better than REST" here — it's better *at streaming and internal calls*, and REST is *mandatory* for compatibility. The modular transport layer lets us have both without duplicating the service.
