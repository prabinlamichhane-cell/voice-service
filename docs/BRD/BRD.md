# Business Requirements Document (BRD) — Voice Service

**Version:** 0.1 (draft)
**Date:** 2026-07-06
**Owner:** anup.acharya@amniltech.com
**Status:** Draft for review

---

## 1. Executive Summary

Amnil operates a suite of AI-native SDLC microservices (document intelligence, RAG, OCR, LLM routing, conversation analysis). Several of these products — chatbots, conversation analysis (PCA), and customer-facing assistants — need **speech input and output** to serve users who prefer voice, and to support **Nepali** alongside English.

The **Voice Service** is a standalone microservice providing **Speech-to-Text (STT)** and **Text-to-Speech (TTS)** through **OpenAI-compatible APIs**. It runs local, self-hosted **ONNX** models (no per-request cloud cost, no data leaving our infrastructure) with **minimal latency**, and is architected so higher-quality GPU models and **voice cloning** can be added later without rewriting consumers.

---

## 2. Business Context & Problem Statement

| Problem | Impact today |
|---------|--------------|
| No first-party voice capability | Products that need voice must integrate 3rd-party cloud APIs (OpenAI, Google, Azure) |
| Cloud STT/TTS is costly at scale | Per-minute/per-character pricing grows linearly with usage |
| Data residency & privacy | Sending customer audio (calls, conversations) to external clouds raises compliance concerns |
| Weak Nepali support in cloud voice APIs | Nepali TTS/STT quality from major clouds is limited or absent |
| Vendor lock-in | Cloud APIs are hard to swap; no control over latency, models, or roadmap |
| Prior in-house ASR was heavy | Earlier Wav2Vec2/XLS-R PyTorch research (see [Discussion 006](../discussion/006-wav2vec2-to-onnx-pivot.md)) was accurate but too heavy/slow for real-time, low-latency serving |

---

## 3. Business Objectives

| # | Objective | Success Measure |
|---|-----------|-----------------|
| BO-1 | Provide self-hosted STT & TTS for internal products | ≥1 product (chatbot/PCA) integrated in v1 |
| BO-2 | Eliminate per-request cloud voice cost | 100% of covered traffic served on self-hosted models |
| BO-3 | Keep customer audio on-premise | 0 audio bytes sent to external cloud voice APIs |
| BO-4 | First-class **Nepali + English** voice | Both languages supported for STT and TTS at launch |
| BO-5 | Minimal latency for real-time UX | See PRD NFRs (latency budget) |
| BO-6 | Drop-in for existing OpenAI clients | Existing OpenAI SDK code works by changing base URL only |
| BO-7 | Future-proof for GPU models & voice cloning | New engine added without changing the public API |

---

## 4. Stakeholders

| Stakeholder | Interest |
|-------------|----------|
| Chatbot / conversational products | Voice in/out for end users |
| PCA (post-conversation analysis) | Transcribe call/chat audio at scale |
| Platform / infra team | Self-hosted, observable, cost-predictable service |
| Compliance / security | Data residency, no external audio egress |
| End users (Nepali + English speakers) | Natural, low-latency voice interaction |
| Product/Business owners | Cost control, differentiation (Nepali voice) |

---

## 5. Scope

### 5.1 In Scope (v1)
- STT via **sherpa-onnx (OmniASR / ONNX ASR)** — Nepali + English, streaming & batch.
- TTS via **Piper (ONNX)** — Nepali + English, streaming & batch.
- **OpenAI-compatible REST** endpoints (`/v1/audio/transcriptions`, `/v1/audio/speech`) + streaming.
- **gRPC** transport for internal/high-performance/streaming consumers.
- CPU / ONNX Runtime deployment.
- Auth, rate limiting, observability (Langfuse/structlog/metrics).

### 5.2 In Scope (later phases)
- Additional languages (Hindi, Khmer — models already researched).
- GPU-backed higher-quality engines (e.g. OmniVoice / larger ASR).
- **Voice cloning** once a suitable engine is integrated (runtime, zero-shot).
- **Custom voice training** — bespoke, owned voices (esp. a higher-quality Nepali voice) and optional STT fine-tuning; see [Discussion 007](../discussion/007-custom-voice-training.md).
- gRPC-Web for browsers.

### 5.3 Out of Scope
- Telephony/SIP integration (handled by consuming products).
- Full conversational agent logic (that's the chatbot/LLM services).
- Audio storage/retention (consumers own their data lifecycle).
- Wake-word / on-device inference.

---

## 6. Business Value & ROI

- **Cost:** Replaces recurring per-minute/per-character cloud fees with fixed compute cost (CPU nodes). At sustained volume, self-hosting typically pays back the build within months.
- **Compliance:** Eliminates external audio egress → removes a class of data-residency risk.
- **Differentiation:** Strong **Nepali** voice is a market differentiator cloud vendors don't serve well.
- **Strategic control:** Own the latency, models, and roadmap; no vendor lock-in.
- **Reuse:** One service serves all internal products (chatbot, PCA, future) — build once.

---

## 7. Constraints & Assumptions

- **Constraint:** v1 is **CPU / ONNX Runtime** only (no GPU dependency) to keep deployment cheap and portable.
- **Constraint:** Must stay consistent with the monorepo stack (FastAPI, Python, GitLab CI) — see [Discussion 002](../discussion/002-rust-vs-python.md).
- **Assumption:** sherpa-onnx OmniASR and Piper provide acceptable quality for Nepali + English at launch (to be validated with WER/MOS spot-checks).
- **Assumption:** Current chosen models do **not** support voice cloning; architecture must not depend on it existing yet.
- **Assumption:** Consuming products handle audio capture, VAD triggering at the edge, and data retention.

---

## 8. Risks

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Nepali model quality below expectations | Med | High | Validate early with WER/MOS; keep engine swap easy; fine-tune option (prior research) |
| CPU latency insufficient for real-time | Med | Med | Quantized models, warm sessions, streaming; GPU engine escape hatch |
| Voice cloning demanded before an engine exists | Med | Med | Modular engine interface reserves the seam; set expectations in BRD scope |
| Over-engineering (Rust/gRPC too early) | Med | Med | Staged rollout; measure before optimizing (Discussions 001, 002) |
| OpenAI API drift breaks compatibility | Low | Med | Pin to documented contract; version our API |

---

## 9. Success Criteria (v1 "done")

1. A consuming product transcribes Nepali & English audio and synthesizes Nepali & English speech through the service.
2. Existing OpenAI-SDK code works by only changing the base URL.
3. Streaming works for both STT (partials) and TTS (chunked audio).
4. Latency meets the PRD budget on target CPU hardware.
5. Zero customer audio leaves Amnil infrastructure.
6. Adding a new (mock) engine requires no change to the public API — proving modularity.

---

*See [PRD](../PRD/PRD.md) for product/functional detail and [ARD](../ARD/ARD.md) for architecture.*
