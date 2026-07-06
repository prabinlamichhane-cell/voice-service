# Discussion 004 — Engine Abstraction & the Path to Voice Cloning

**Status:** Decided — **capabilities-driven interface; cloning as an optional mixin**
**Date:** 2026-07-06

---

## The requirement

> *"Voice cloning as a feature... current model may not provide it, so I would like the architecture to be very modular... currently only ONNX runtime, but future may have GPU models like OmniVoice or services."*

So the architecture must: (a) run ONNX engines today, (b) let us drop in GPU/cloud engines later, and (c) **reserve** voice cloning without depending on it existing yet — all without breaking consumers.

---

## The seam: a minimal base + optional capability mixins

**Anti-pattern:** put `synthesize_cloned()` in the base `TtsEngine`. Then Piper (which can't clone) must implement it as a stub that throws — the interface *lies* about what engines can do.

**Chosen pattern:** keep the base interface to what *every* engine supports; express extra powers as **separate capability interfaces** and a runtime **capabilities** descriptor.

```python
class TtsEngine(ABC):
    def capabilities(self) -> EngineCapabilities: ...   # advertises supports_cloning, voices, langs
    async def synthesize(self, text, *, voice, language, speed) -> bytes: ...
    def synthesize_stream(self, ...) -> AsyncIterator[AudioChunk]: ...

class CloningCapable(ABC):                              # OPTIONAL mixin
    async def synthesize_cloned(self, text, *, reference_audio, language) -> bytes: ...
```

- **Piper (v1):** implements `TtsEngine`, `capabilities().supports_cloning = False`. Not a `CloningCapable`.
- **OmniVoice (v2, concrete target):** `k2-fsa/OmniVoice` (Apache-2.0 diffusion-LM, Qwen3-0.6B-based) implements `TtsEngine` **and** `CloningCapable` — it clones a voice from a **~3-second reference clip**. It is **GPU-only in practice** (CPU/GGUF path benchmarked as unusable) and its ONNX audio-codec export is currently incomplete, so it runs as a **native-PyTorch out-of-process GPU worker** behind `RemoteEngineProxy`, not as an in-process ONNX engine. See [Discussion 006](./006-wav2vec2-to-onnx-pivot.md). (XTTS-v2 / F5-TTS / OpenVoice are alternative `CloningCapable` engines if OmniVoice disappoints.)
- **Core behavior:** if a request carries `reference_audio` but the resolved engine isn't `CloningCapable`, return a clean `400 unsupported_feature` — never a stack trace, never a silent ignore.

This way the **public API schema can already accept** cloning fields (forward-compatible clients), while the service honestly reports and enforces what's available via `GET /v1/audio/capabilities`.

---

## Runtime backends are orthogonal to the interface

An engine's *interface* (what it does) is separate from its *backend* (where it runs):

| Backend | Example engine | Integration |
|---------|----------------|-------------|
| **ONNX Runtime (CPU)** — v1 | SherpaOnnxStt, PiperTts | in-process |
| **GPU (CUDA/TensorRT)** — v2 | OmniVoice / larger ASR | in-process on GPU node **or** out-of-process gRPC worker |
| **Remote service/API** — future | hosted TTS/STT | `RemoteEngineProxy` implementing the same interface |

A `RemoteEngineProxy` implements `TtsEngine`/`SttEngine` by forwarding to an **out-of-process gRPC worker** (a GPU box, or a Rust worker — see [Discussion 002](../discussion/002-rust-vs-python.md)). The Core calls it identically to a local engine. **Swapping backends is config, not code.**

```yaml
tts:
  - id: piper           # in-process ONNX (v1)
    impl: PiperTts
  - id: omnivoice-clone # future GPU worker (v2) — voice cloning from ~3s reference
    impl: RemoteEngineProxy
    endpoint: grpc://tts-gpu-worker:50051
    capabilities: {supports_cloning: true, languages: [ne, en]}
```

---

## How voice cloning lands later (no rewrite)

1. Stand up a GPU worker running a cloning-capable model (XTTS-v2 / F5-TTS / OpenVoice / OmniVoice).
2. Register it as a `RemoteEngineProxy` with `supports_cloning: true`.
3. The already-present `reference_audio` request field now routes to `synthesize_cloned()`.
4. `GET /v1/audio/capabilities` flips `supports_cloning` to true for that voice.
5. **Consumers change nothing** — same endpoint, a field that was rejected now works.

---

## Selection logic (registry)

Per request, the registry resolves `(model|voice, language, feature)` → engine:
- unknown model/voice/language → `400`.
- feature (e.g. cloning) unsupported by resolved engine → `400 unsupported_feature`.
- multiple engines for a language → pick by explicit `model` id, else configured default.

---

## Decision

- **Minimal base interface** (`SttEngine`/`TtsEngine`) + **optional mixins** (`CloningCapable`, future `SpeakerDiarization`, etc.).
- **Capabilities descriptor** drives routing, validation, and the public capabilities endpoint.
- **Backend-agnostic:** in-process ONNX now; GPU/remote via `RemoteEngineProxy` over gRPC later.
- **Cloning fields exist in the schema now**, enforced by capability — so the day a cloning engine is registered, it's a config change, not an API change.
