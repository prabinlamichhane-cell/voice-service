# Discussion 006 — Pivot: Wav2Vec2/XLS-R (PyTorch) → sherpa-onnx + Piper (ONNX)

**Status:** Decided — **adopt ONNX (sherpa-onnx + Piper) for v1; retain Wav2Vec2 research as fallback/fine-tune path**
**Date:** 2026-07-06

---

## Context: what the prior research established

The earlier in-house research (`../../../tts-stt/`) built a **Wav2Vec 2.0 / XLS-R multilingual ASR** setup on **PyTorch + Hugging Face Transformers**:

| Language | Model | Reported quality |
|----------|-------|------------------|
| Nepali | `gagan3012/wav2vec2-xlsr-nepali` | ~91% accuracy |
| Hindi | `Harveenchadha/vakyansh-wav2vec2-hindi-him-4200` | 12–15% WER (4,200h) |
| Khmer | `gagan3012/wav2vec2-xlsr-khmer` | ~25% WER |
| English | `facebook/mms-1b-all` | ~5–8% error |

- Audio: **16 kHz**, WAV/MP3/FLAC; resampling via `resampy`.
- Stack: `transformers`, `torch`, `librosa`, `jiwer` (WER), Streamlit prototype UI.
- Capabilities: per-language transcription, auto language detection, fine-tuning pipeline.
- **STT only** — no TTS, no streaming, no voice cloning in that research.

This work is valuable: it validated **Nepali ASR is achievable in-house at ~91%** and produced reusable model provenance + a fine-tuning path.

---

## Why pivot to ONNX (sherpa-onnx + Piper) for the service

The prior stack is a great *research/prototype* stack but a poor *low-latency serving* stack:

| Concern | Wav2Vec2 + PyTorch (prior) | sherpa-onnx + Piper (chosen) |
|---------|----------------------------|------------------------------|
| **Latency / real-time** | Batch-oriented; heavy; PyTorch overhead | Purpose-built for **streaming**, low-latency inference |
| **Streaming ASR** | Not built for online/partial decoding | Native **online (streaming) ASR** (e.g. Zipformer transducer) |
| **Runtime footprint** | PyTorch + CUDA stack, large images | **ONNX Runtime**, small CPU-only footprint |
| **TTS** | ❌ none | ✅ **Piper** (fast ONNX TTS) — needed for the T in TTS/STT |
| **Deployment** | GPU-leaning, heavy deps | **CPU-friendly**, portable, cheap to scale |
| **VAD / endpointing** | DIY | Bundled **Silero VAD** |
| **Consistency w/ goals** | — | Matches "minimal latency, ONNX runtime only for now" |

The user's stated direction — *minimal latency, ONNX runtime, both TTS and STT, streaming* — points squarely at sherpa-onnx (STT) + Piper (TTS).

---

## How the prior research is NOT wasted

The modular engine interface ([Discussion 004](./004-model-abstraction-voice-cloning.md)) means the Wav2Vec2 work stays useful:

1. **Quality baseline & benchmark:** Nepali 91% is the bar sherpa-onnx OmniASR must meet. Use the same `jiwer` WER harness to compare.
2. **Fallback engine:** wrap Wav2Vec2 as an `SttEngine` (`Wav2Vec2Stt`, likely a GPU/`RemoteEngineProxy` backend) if ONNX Nepali quality disappoints — a config swap.
3. **More languages:** Hindi & Khmer models are already researched → future engines/languages ([PRD roadmap v1.2](../PRD/PRD.md)).
4. **Fine-tuning path:** the existing pipeline can fine-tune a Nepali model that we then **export to ONNX** for serving, combining prior quality with ONNX latency.

---

## Open validation items

- Benchmark **sherpa-onnx OmniASR Nepali WER** against the Wav2Vec2 91% baseline before committing.
- Confirm **Piper Nepali voice** exists/quality; if not, train/fine-tune a Piper Nepali voice (VITS→ONNX).
- Decide the exact sherpa-onnx model variant (streaming Zipformer vs SenseVoice/Whisper-family) per latency/quality trade-off.

---

## Decision

Adopt **sherpa-onnx (STT) + Piper (TTS)** on **ONNX Runtime / CPU** for v1 — it directly serves the low-latency, streaming, TTS+STT, ONNX-only goal. Keep the **Wav2Vec2/XLS-R research as a benchmark, fallback engine, multi-language source, and fine-tune-then-export path**, all pluggable behind the engine interface with no API impact.
