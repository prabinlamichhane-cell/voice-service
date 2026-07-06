# Discussion 007 — Custom Voice Training (planned, future phase)

**Status:** Planned — **not in v1.** v1 ships the stock OmniASR + Piper voices; custom-trained voices come later.
**Date:** 2026-07-06
**Related:** [Discussion 004](./004-model-abstraction-voice-cloning.md) (engine abstraction & cloning) · [Discussion 006](./006-wav2vec2-to-onnx-pivot.md) (chosen models) · [PRD roadmap](../PRD/PRD.md) · [BRD scope](../BRD/BRD.md)

---

## First: two different features that get confused

| | **Voice cloning** (runtime) | **Custom voice training** (offline) — *this doc* |
|---|---|---|
| What you give it | A **few seconds** of reference audio, at inference time | A **dataset** of recorded + transcribed speech, ahead of time |
| When it happens | Per request (zero-shot) | Once, as a training job; produces a reusable model |
| Output | Synthesized speech in the reference voice | A **new voice model artifact** (`.onnx`) you own |
| Quality | Good, but bounded by the base model | Highest — the model is specialized to that voice/language |
| Cost | GPU at inference | GPU for the training job; then cheap CPU inference |
| Our engine | **OmniVoice** (v2, GPU) — see [Discussion 004](./004-model-abstraction-voice-cloning.md) | **Piper training** (this doc); optional ASR fine-tune |
| Data effort | Minimal | Moderate–high (collect + transcribe audio) |

Both are on the roadmap. This note covers the **training** track: producing our own high-quality voices (especially a better **Nepali** voice) and, optionally, fine-tuning STT. Cloning is covered in Discussion 004.

**Why we want it:** the honest caveat from [Discussion 006](./006-wav2vec2-to-onnx-pivot.md) is that stock **Nepali TTS quality is only moderate** (rt-WER ~52–63%) and STT Nepali is ~62% WER. A custom-trained Nepali Piper voice (and/or a fine-tuned OmniASR checkpoint) is the highest-quality way to close that gap — and it yields an **owned, differentiated** voice, not a stock one.

---

## Track A — Custom TTS voice (Piper / VITS)

Piper voices are per-voice VITS models exported to ONNX. We can **train our own** or (cheaper) **fine-tune an existing checkpoint**.

### Pipeline (rhasspy/piper `piper_train`)
1. **Collect a dataset** — single speaker, clean/consistent recording, one style. Transcribed. LJSpeech layout (`metadata.csv` = `id|text`, `wavs/<id>.wav`).
2. **Preprocess** — `python -m piper_train.preprocess --language ne --sample-rate 22050 …`; phonemization via **espeak-ng** (must support the language — Nepali `ne` is supported).
3. **Train / fine-tune** — `python -m piper_train …`; **fine-tune from a released checkpoint** (`--resume_from_checkpoint`) rather than from scratch — far less data and GPU time.
4. **Export to ONNX** — `python -m piper_train.export_onnx` → `voice.onnx` + write the paired `voice.onnx.json` (sample rate, phoneme map, speaker map).
5. **Deploy** — drop `voice.onnx` + `.onnx.json` into `models/piper/`, register it in `config/engines.yaml`. **No service code or API change** ([ARD §4](../ARD/ARD.md)).

### Rough data / effort guidance
| Goal | Approach | Data | Compute |
|------|----------|------|---------|
| Decent single-speaker voice | Fine-tune existing `ne_NP-*` checkpoint | ~30 min–2 h clean audio | Single GPU, hours |
| High-quality custom voice | Fine-tune / larger train | ~2–10+ h | Single GPU, longer |
| From scratch (new language/quality) | Full train | 10s of hours | Multi-GPU / days |

> Start by **fine-tuning `ne_NP-google-medium`** (18-speaker, the stronger stock Nepali voice) on a curated Nepali dataset — best quality-per-effort for the near term.

---

## Track B — Custom STT (fine-tune → export to ONNX)

Two viable fine-tune sources, both ending in an ONNX artifact served by sherpa-onnx (no serving-path change):

1. **Fine-tune OmniASR CTC** — the upstream `omnilingual-asr` repo ships **data-prep + CTC fine-tuning recipes** (fairseq2). Fine-tune on Nepali data → export to ONNX → swap `model.onnx` in config. Keeps the same low-latency sherpa-onnx runtime.
2. **Fine-tune Wav2Vec2/XLS-R** — the prior in-house research ([Discussion 006](./006-wav2vec2-to-onnx-pivot.md)) already has a Nepali fine-tuning pipeline (`gagan3012/wav2vec2-xlsr-nepali`, ~91% claimed). Fine-tune → **export to ONNX** for serving. Reuses existing work.

Either way the output is a drop-in engine artifact behind the `SttEngine` interface.

---

## How this fits the architecture (why it's "later" and low-risk)

- A trained TTS voice is **just another `.onnx` + `.onnx.json`** in `models/piper/` + one registry entry → the modular engine layer ([Discussion 004](./004-model-abstraction-voice-cloning.md)) absorbs it with **zero API/consumer change**.
- A fine-tuned STT model is a **config swap** of `model.onnx`.
- Training is an **offline, out-of-band job** (its own scripts/pipeline, GPU box or Colab) — it does **not** touch the serving service. So it can land anytime after v1 without destabilizing the running service.
- This is why it's deferred: v1 proves the serving path with stock voices; training improves *quality* on the same rails.

---

## Open questions (to resolve when this phase starts)

1. **Data sourcing & licensing** — where does clean, transcribed **Nepali** speech come from, and are we licensed to train/ship a voice from it? (Consent for the voice talent if it's a real person.)
2. **Which voice(s)** — one neutral Nepali voice first? Multi-speaker? A branded Amnil voice?
3. **Train vs fine-tune** — fine-tune stock checkpoints first (recommended); full training only if quality demands it.
4. **STT fine-tune priority** — is Nepali STT quality (~62% WER) blocking enough to fine-tune, or is stock acceptable for v1 use cases?
5. **Pipeline home** — keep training scripts in the research repo (`tts-stt/`) or a dedicated `voice-training/` repo? (Keep it **out** of the serving service either way.)

---

## Decision

- **v1:** stock OmniASR + Piper voices, as-is.
- **Later (this doc):** stand up a **custom voice-training track** — start by **fine-tuning the Nepali Piper voice**, optionally fine-tune OmniASR/Wav2Vec2 for Nepali STT, export everything to ONNX, and drop the artifacts into the existing engine registry. **No serving-API change** — training improves quality on the same modular rails.
