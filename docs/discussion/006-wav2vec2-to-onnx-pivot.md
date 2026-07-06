# Discussion 006 — Chosen Local Models: OmniASR (sherpa-onnx) + Piper

**Status:** Decided — **v1 = OmniASR CTC-300M v2 (sherpa-onnx) for STT + Piper for TTS**, both already benchmarked on-device. OmniVoice (GPU) reserved as the future voice-cloning engine.
**Date:** 2026-07-06
**Source of truth:** `../../../tts-stt/tts-stt-local-models-report.md` ("TTS/STT Local Model Benchmark Report", Final, 2026-07-02) and the benchmark scripts/outputs in `../../../tts-stt/Experiments/` and `../../../tts-stt/review_pack/`.

> This supersedes the earlier framing of the research dir as "just Wav2Vec2." The repo is a full benchmark suite across ~10 local models + commercial APIs. The two models below were selected because they are the **fastest, most deployable CPU options that actually work for English + Nepali**, and both were run to completion **on-device (Apple Silicon, CPU)**.

---

## STT — OmniASR CTC-300M v2 via sherpa-onnx

| Field | Value |
|-------|-------|
| Model | `csukuangfj2/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-v2-2026-02-05` |
| Lineage | ONNX export of **Meta Omnilingual ASR CTC-300M v2** (Dec-2025 accuracy-improved checkpoint), 1600+ languages |
| Runtime | **sherpa-onnx / ONNX Runtime** — lightweight; does **not** need fairseq2/`omnilingual-asr` |
| License | Apache 2.0 |
| Params / size | ~325M / ~1.3 GiB (FP32) |
| Model files | `model.onnx` + `tokens.txt` (see `Experiments/models/sherpa_onnx_omniasr_ctc_v2/`) |
| Bench script | `Experiments/scripts/sherpa_onnx_omniasr_ctc_v2_benchmark.py` |

**Measured (30 FLEURS clips, M2 8-core CPU, `num_threads=4`):**

| Lang | WER | CER | Mean RTF |
|------|-----|-----|----------|
| English | 34.6% | 12.2% | 0.40 |
| Nepali | 61.7% | 22.0% | 0.29 |
| Khmer | 109.9%\* | 17.7% | 0.38 |

\* Raw Khmer WER is meaningless without word tokenization; segmented WER (khmer-nltk) = 43.7%. Best local Khmer CER in the whole repo.

**Why this one:**
- **~5× faster than the fairseq2 v1** on identical hardware (RTF **0.29–0.40 vs ~2.0**) with a much lighter install — the decisive point for CPU serving.
- Only local STT in the repo that's usable for **Khmer** (everything else — Whisper family, MMS, SeamlessM4T, Granite, Wav2Vec2 — sits at 100%+ Khmer WER), which de-risks the roadmap's extra languages.
- Directly matches the goal: **ONNX Runtime, CPU, minimal latency**.

**Two properties that shape the architecture (important):**
1. **It is an *offline* CTC recognizer** (`sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(model=…, tokens=…, num_threads=4)`), **not** a native online/streaming transducer. → "Streaming STT" is implemented as **VAD-segmented chunking + offline decode per segment**, emitting a transcript per endpointed utterance. See [Discussion 003](./003-streaming-strategy.md) and [ARD §6](../ARD/ARD.md).
2. **Max input length ~40 s per inference** (Omnilingual CTC/LLM constraint). → The audio pipeline **must** segment long audio; never feed >40 s to one call. This is a hard architectural constraint, not a tuning knob.

**Known limitation (set expectations):** CTC with no LM rescoring → transcribes **phonetically** on unfamiliar words; **proper nouns and numerals** are mangled or dropped (e.g. "certainty"→"cirtuinty"; "36 runs" → number dropped). WER is real but errors concentrate on exactly the tokens (names, dates, stats) downstream consumers care about. Mitigation options: optional LM rescoring / larger OmniASR variant on GPU later; post-normalization for numerals.

---

## TTS — Piper (rhasspy/piper-voices)

| Field | Value |
|-------|-------|
| Model | `rhasspy/piper-voices` — VITS per-voice, ONNX (`piper-tts`) |
| Runtime | **ONNX Runtime**, CPU |
| License | MIT runtime; per-voice data licenses vary (not yet audited) |
| Output sample rate | **22050 Hz** (all pulled voices) |
| Bench scripts | `Experiments/scripts/piper_voices_smoke_test.py`, `piper_roundtrip_wer.py` |
| Model files | `Experiments/models/piper_voices/<lang>/…/<voice>.onnx` + `.onnx.json` |

**Voices pulled (medium quality):**

| Voice | Lang | Speakers | Sample rate |
|-------|------|----------|-------------|
| `en_US-amy-medium` | en | 1 | 22050 Hz |
| `ne_NP-chitwan-medium` | ne | 1 | 22050 Hz |
| `ne_NP-google-medium` | ne | **18 (multi-speaker)** | 22050 Hz |

**Measured (CPU):**
- **Speed:** mean RTF **0.06–0.12** — the **fastest local TTS in the repo** (vs 0.20–0.35 OmniVoice-GPU, 0.64–0.85 phoonnx-mms-CPU).
- **Quality (roundtrip WER/CER, scored via OmniASR, two independent scorers agreeing):**

| Voice | rt-WER | rt-CER |
|-------|--------|--------|
| en_US-amy-medium | 9–11% | 3–5% |
| ne_NP-chitwan-medium | 63.1% | 25–26% |
| ne_NP-google-medium | 52.4% | 20.6% |

**Why this one:**
- **English ties the best GPU option (OmniVoice)** at a fraction of the cost, CPU-only.
- Ships a **genuine native Nepali voice** (unlike phoonnx-mms, which only had an Urdu-script proxy at 100% WER). `ne_NP-google-medium` is the stronger Nepali of the two.
- Per-call controls exist for the API: `speaker_id`, `length_scale` (speed), `noise_scale`, `noise_w_scale`, `volume` via `piper.config.SynthesisConfig` → maps cleanly to OpenAI `voice`/`speed` params ([Discussion 005](./005-openai-compatibility.md)).
- Informal on-device listening pass did **not** perceive the robotic quality of phoonnx-mms.

**Honest caveat:** **Nepali TTS quality is moderate** (rt-WER ~52–63%). English is strong; Nepali is "acceptable/preview." If Nepali quality must improve: (a) prefer `ne_NP-google-medium`, (b) fine-tune/train a better Nepali Piper voice, or (c) route Nepali to **OmniVoice on GPU** (better NE intelligibility) once that engine lands.

---

## Reserved future engine — OmniVoice (GPU) = the voice-cloning path

| Field | Value |
|-------|-------|
| Model | `k2-fsa/OmniVoice` — diffusion-LM TTS (~1.2B, Qwen3-0.6B-based), official `omnivoice` package |
| License | Apache 2.0 |
| Capability | **TTS *with voice-cloning mode*** — the exact feature requested for the future |
| Speed | GPU RTF **0.20–0.35** (faster than real-time, at reduced settings); **CPU path confirmed slow/unusable** (GGUF/`omnivoice.cpp`) |
| Quality | EN rt-WER 10.9%, NE 50.0% (best local Nepali), KM weak (n=2 smoke scale) |

**This is the concrete realization of the "future GPU model / voice cloning" seam** from the goal. OmniVoice is **GPU-only in practice** and supports **voice cloning**, so it plugs in later as a `CloningCapable` engine behind a `RemoteEngineProxy` (GPU worker) — **no public-API change** ([Discussion 004](./004-model-abstraction-voice-cloning.md)). It is deliberately **out of v1 scope** because v1 is CPU/ONNX-only.

---

## Models evaluated and NOT chosen (for the record)

| Model | Task | Why not (v1) |
|-------|------|--------------|
| OmniASR **LLM-1B/7B** | STT | Higher quality but GPU-heavy; LLM-1B run crashed. Future GPU option. |
| Whisper-large-v3 / faster-whisper / turbo | STT | Good EN, weak NE (78.6% WER), Khmer fails; heavier. |
| Facebook MMS, SeamlessM4T, Granite, Wav2Vec2 (prior) | STT | 100%+ Khmer WER; Wav2Vec2 = heavy PyTorch, batch-only. |
| phoonnx-mms | TTS | Poor intelligibility (EN 84% rt-WER), **non-commercial license**, no native Nepali. |
| Qwen3-TTS/ASR, VibeVoice | TTS/STT | Fixes applied but unverified; GPU-oriented. |

The prior **Wav2Vec2/XLS-R** work (Nepali ~91% *accuracy* claim) remains a **fine-tune → export-to-ONNX** source and a fallback engine, pluggable behind the STT interface — but is not the serving path.

---

## Decision

- **v1 STT:** OmniASR CTC-300M **v2 (sherpa-onnx / ONNX)** — CPU, RTF ~0.3, offline CTC, **≤40 s chunks**, VAD-segmented for "streaming."
- **v1 TTS:** **Piper** — CPU, RTF ~0.1, 22050 Hz, `en_US-amy` + `ne_NP-google`/`ne_NP-chitwan`.
- **v2 (GPU):** **OmniVoice** as the `CloningCapable` engine for voice cloning + stronger Nepali, via out-of-process GPU worker.
- All three sit behind the same engine interface ([Discussion 004](./004-model-abstraction-voice-cloning.md)); adding OmniVoice is config, not a rewrite.

**Open validations** (carried into [PRD §9](../PRD/PRD.md)): confirm Nepali quality is acceptable for the target use case; decide VAD/endpointing policy for chunked streaming; pick the exact sherpa-onnx language codes for `en`/`ne`; audit the per-voice Piper license before commercial use.
