# Discussion 003 — Streaming Strategy (STT partials & TTS chunked audio)

**Status:** Decided — **streaming-first core; transports adapt**
**Date:** 2026-07-06

---

## Principle: batch is a degenerate stream

Model both STT and TTS internally as **async generators**. A non-streaming ("batch") call is just *"consume the generator to the end and return the accumulation."* This means **one** code path, not two — the streaming and non-streaming behaviors can never drift apart.

```python
# Core streaming primitives (illustrative)
async def stt_stream(chunks) -> AsyncIterator[TranscriptEvent]: ...
async def stt_batch(audio) -> TranscriptEvent:
    final = None
    async for ev in stt_stream(single(audio)):
        final = ev
    return final  # last (final) event

async def tts_stream(text, ...) -> AsyncIterator[AudioChunk]: ...
async def tts_batch(text, ...) -> bytes:
    return b"".join([c.pcm async for c in tts_stream(text, ...)])
```

---

## STT streaming

**Flow:** `AsyncIterator[AudioChunk]` (16 kHz PCM) → engine → `AsyncIterator[TranscriptEvent]` (`is_final` flag).

- **sherpa-onnx** supports **online/streaming ASR** (e.g. streaming Zipformer transducer) that emits partial hypotheses as audio arrives — ideal for live captions.
- **Endpointing / VAD:** sherpa-onnx bundles **Silero VAD**. Use it to detect utterance boundaries so we can emit a `is_final=true` at end-of-speech (or let the client mark boundaries). Config choice — see PRD open question.
- **Partials vs finals:** emit low-latency partials (`transcript.text.delta`), then a stabilized `final` (`transcript.text.done`). Clients render partials live and replace with final.

**Transport mapping:**
| Transport | Input | Output |
|-----------|-------|--------|
| REST | chunked request body **or** multipart (batch) | **SSE** events: `transcript.text.delta` … `transcript.text.done` |
| gRPC | client-streaming `AudioChunk` | server-streaming `TranscriptEvent` |

OpenAI's streaming transcription uses SSE with `transcript.text.delta`/`transcript.text.done` — we mirror those event names for drop-in compatibility.

---

## TTS streaming

**Flow:** text → segment (sentence/clause) → synth each segment → yield `AudioChunk`s as ready.

- **Goal: minimize time-to-first-audio (TTFA).** Don't wait for the whole paragraph; synthesize and flush the first sentence immediately.
- **Piper** synthesizes per-utterance quickly on CPU; chunking at sentence boundaries gives a natural low-latency stream.
- **Format:** stream raw PCM or a streamable container. `wav` header is tricky mid-stream → prefer **PCM** or **Opus/mp3** frames for streaming; full-WAV for batch.

**Transport mapping:**
| Transport | Output |
|-----------|--------|
| REST | **chunked transfer** of audio bytes as generated (matches OpenAI `/v1/audio/speech` streaming); optionally SSE audio events with `stream_format=sse` |
| gRPC | server-streaming `AudioChunk` messages |

---

## Backpressure & resource safety

- **gRPC/HTTP2:** native flow control — a slow consumer naturally throttles the producer.
- **SSE/chunked (HTTP/1.1 or H2):** bound internal queues; if the client can't keep up, apply backpressure by awaiting the write. Cap max in-flight audio per stream to avoid OOM.
- **Cancellation:** propagate client disconnect → cancel the async generator → free the engine slot promptly (important under load).

---

## Concurrency interplay

- Inference runs in a **bounded pool** off the event loop (ONNX Runtime releases the GIL during native calls) so streaming many clients doesn't starve the loop. See [ARD §7](../ARD/ARD.md).
- Each active stream holds an engine slot for its duration → size the pool for target concurrent streams, not just QPS.

---

## Decision

- **One streaming-first core** (async generators); batch derives from it.
- STT: partial + final events; optional Silero VAD endpointing.
- TTS: sentence-chunked synthesis for low TTFA.
- REST → SSE (STT) / chunked (TTS); gRPC → native streams.
- Bound queues, honor cancellation, size the engine pool for concurrent streams.
