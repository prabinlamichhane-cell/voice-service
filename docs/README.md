# Voice Service — Documentation

Modular, low-latency **TTS + STT microservice** with OpenAI-compatible endpoints, streaming and non-streaming support, a pluggable model-engine abstraction (ONNX today, GPU/cloud tomorrow), and an optional gRPC transport alongside REST.

## Document Index

| Doc | Purpose |
|-----|---------|
| [BRD](./BRD/BRD.md) | **Business Requirements** — why we build this, who it serves, success metrics, cost/ROI, risks |
| [PRD](./PRD/PRD.md) | **Product Requirements** — features, user stories, API surface, functional & non-functional requirements, roadmap |
| [ARD](./ARD/ARD.md) | **Architecture / Reference Design** — component design, engine abstraction, transport layers, deployment, latency budget |
| [Discussion](./discussion/) | **Design deep-dives & trade-off analyses** (see below) |

## Discussion Notes

| # | Topic |
|---|-------|
| [001](./discussion/001-grpc-vs-rest.md) | gRPC vs REST for the transport layer |
| [002](./discussion/002-rust-vs-python.md) | Rust vs Python for the service runtime |
| [003](./discussion/003-streaming-strategy.md) | Streaming architecture (STT partials, TTS chunked audio) |
| [004](./discussion/004-model-abstraction-voice-cloning.md) | Engine abstraction & the path to voice cloning |
| [005](./discussion/005-openai-compatibility.md) | OpenAI API compatibility mapping |
| [006](./discussion/006-wav2vec2-to-onnx-pivot.md) | Chosen local models — OmniASR (sherpa-onnx) + Piper — with benchmark data |
| [007](./discussion/007-custom-voice-training.md) | Custom voice training (future) — bespoke Piper voices & STT fine-tuning |

## Status

- **Phase:** v1 scaffold **implemented & verified** — see [`../src/voice_service/`](../src/voice_service/) and [`../README.md`](../README.md)
- **Owner:** anup.acharya@amniltech.com
- **Models (v1):** OmniASR CTC-300M v2 (sherpa-onnx) for STT, Piper for TTS — English + Nepali, CPU/ONNX Runtime
- **Verified:** 24 tests green (ruff/black/mypy --strict clean); real-engine round-trip confirmed on-device (EN perfect; NE moderate/phonetic, as documented). gRPC transport is the next milestone (v1.1).
