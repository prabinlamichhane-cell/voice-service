# Discussion 002 — Rust vs Python for the Voice Service

**Status:** Decided (with staged escape hatch)
**Date:** 2026-07-06
**Question raised by:** Anup — *"Could Rust be any better for the service?"*

---

## TL;DR

**Use Python (FastAPI) for the service/orchestration layer in v1.** The models already run as **native compiled code** (sherpa-onnx is C++, Piper is C++, both wrapped by ONNX Runtime's C++ core). Python is only the thin glue around them. Rewriting the glue in Rust buys single-digit-millisecond wins that are dwarfed by model inference time, while costing you the entire AI/ML ecosystem and team velocity.

**Keep a Rust escape hatch** at exactly two seams where it *would* pay off later: (1) the audio I/O + streaming hot path, and (2) a standalone gRPC inference worker if/when p99 tail latency under high concurrency becomes the bottleneck. The modular engine boundary (see [ARD](../ARD/ARD.md)) makes this a swap, not a rewrite.

---

## Where the latency actually goes

For a typical short-utterance request, wall-clock time is dominated by:

```
[ network ] + [ audio decode/resample ] + [ MODEL INFERENCE ] + [ audio encode ] + [ serialize ]
   ~1-5ms         ~1-10ms                    ~50-500ms            ~1-15ms          <1ms
```

The **model inference** term dominates by 1–2 orders of magnitude. That term is *identical* whether the host process is Python or Rust — both call into the same ONNX Runtime / sherpa-onnx C++ binaries. Rust cannot make the model faster; it can only shave the glue.

**Implication:** language choice moves the small terms, not the big one. The correct latency levers are: model quantization (int8), warm sessions (no cold-load), correct ONNX Runtime threading, audio-format shortcuts, and streaming/chunking — none of which require Rust.

---

## Honest scorecard

| Dimension | Python (FastAPI) | Rust (Axum/Tonic) | Who wins |
|-----------|------------------|-------------------|----------|
| Model inference speed | Native (C++ under the hood) | Native (same C++) | **Tie** |
| Glue/overhead per request | ~ms, GC-free but GIL-bound | ~µs, no GIL | Rust (marginal) |
| Concurrency under load (CPU-bound audio work) | GIL serializes Python-level work; must offload to threadpool/processes | True parallelism, fearless threading | **Rust** |
| Memory footprint & predictability | Higher, GC/refcount jitter | Low, deterministic | **Rust** |
| Cold start / binary size | Heavy (interpreter + deps) | Tiny static binary | **Rust** |
| ML ecosystem (ONNX, HF, audio libs, RAGAS, langfuse) | First-class | Sparse, immature bindings | **Python** |
| sherpa-onnx / Piper bindings | Official, mature Python API | sherpa-onnx has Rust API but less trodden; Piper via FFI | **Python** |
| Dev velocity / hiring / team fit | Matches existing stack (all services are FastAPI+Celery) | New skill, slower iteration | **Python** |
| OpenAI-compat surface (Pydantic, SSE, multipart) | Batteries included | Hand-rolled | **Python** |
| Streaming audio hot path | Workable via async + threadpool | Excellent (zero-copy, backpressure) | **Rust** |
| Observability (Langfuse, structlog, OTel) | Mature | OTel good, rest thinner | **Python** |
| Team consistency (rest of monorepo) | ✅ all services are Python | ❌ lone outlier | **Python** |

Net: Rust wins the *systems* column, Python wins the *ecosystem + velocity + org-fit* column. For a service whose latency is model-bound and whose team is Python-native, **the ecosystem/velocity column is decisive for v1.**

---

## When Rust *does* become the right call

Revisit Rust if any of these become true — these are the real triggers, not vibes:

1. **p99 tail latency under high concurrency** is dominated by GIL contention / GC pauses in the glue, not by the model. (Measure first — offloading to a process pool usually fixes this without Rust.)
2. **Cost per request** at scale is dominated by Python's memory/CPU overhead (footprint × replica count), and a Rust worker would materially cut the node bill.
3. **Streaming backpressure / zero-copy audio** becomes the hot path (e.g. thousands of concurrent bidirectional streams) where Python's per-frame overhead stacks up.
4. **Edge / embedded** deployment needs a single small static binary with minimal memory.

At that point you don't rewrite the service — you replace **one engine** or the **gRPC worker** behind the stable interface.

---

## Recommended posture: Python service, Rust-ready seams

```
┌──────────────────────────────────────────────────────┐
│  FastAPI service (Python)                              │
│  - OpenAI-compatible REST + gRPC transport            │
│  - auth, routing, validation, batching, observability │
│  - streaming orchestration (SSE / gRPC streams)       │
│                                                        │
│   engine interface  ◄── stable boundary ──►           │
│   ┌──────────────┐  ┌──────────────┐  ┌────────────┐  │
│   │ sherpa-onnx  │  │  Piper TTS   │  │  future:   │  │
│   │ STT (C++)    │  │  (C++)       │  │  Rust/gRPC │  │
│   │ via py bind  │  │  via py bind │  │  worker    │  │
│   └──────────────┘  └──────────────┘  └────────────┘  │
└──────────────────────────────────────────────────────┘
```

The engine interface (`transcribe()`, `synthesize()`, streaming variants) is transport- and language-agnostic. A future Rust engine implements the same contract as a **gRPC out-of-process worker** — the Python service calls it exactly like a local engine. No service rewrite; a config flip.

**Guardrail:** don't split the process boundary prematurely. In-process Python engine first. Only extract a gRPC worker (Python *or* Rust) when profiling justifies it.

---

## Decision

- **v1:** Python + FastAPI. Ship it, measure it.
- **Escape hatch:** engine interface + optional out-of-process gRPC worker, so a Rust engine is a pluggable swap.
- **Re-evaluate** against the four triggers above once real load numbers exist.

> Choosing Rust up front optimizes the 5% of latency you can see while sacrificing the 95% of delivery speed you need. Choosing Python with a clean engine boundary keeps Rust one profiling report away.
