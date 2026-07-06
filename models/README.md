# Models

Local ONNX model weights for the Voice Service, **copied from** the research repo
`../../tts-stt/Experiments/models/` (originals kept there, benchmarked on-device).

> **Not committed to git.** The `.onnx` weights (~1.4 GB) are gitignored — only this
> README is tracked. Re-obtain them by copying from the research repo or downloading
> from the sources below. See [docs/discussion/006](../docs/discussion/006-wav2vec2-to-onnx-pivot.md)
> for benchmarks and rationale.

## STT — `sherpa-onnx/omniasr-ctc-300m-v2/`

| File | Size | Purpose |
|------|------|---------|
| `model.onnx` | 1.2 GB | OmniASR CTC-300M **v2** (ONNX export of Meta Omnilingual ASR) |
| `tokens.txt` | 89 KB | Token vocabulary |
| `LICENSE` | — | Apache 2.0 |
| `MODEL_CARD.md` | — | Upstream model card |

- **Source:** `csukuangfj2/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-v2-2026-02-05` (HF)
- **Runtime:** `sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(model=…, tokens=…, num_threads=4)`
- **Properties:** offline CTC; **≤40 s audio per inference**; 16 kHz input; CPU RTF ~0.29–0.40.

## TTS — `piper/`

| File | Size | Lang | Speakers | Sample rate |
|------|------|------|----------|-------------|
| `en_US-amy-medium.onnx` (+`.onnx.json`) | 60 MB | en | 1 | 22050 Hz |
| `ne_NP-google-medium.onnx` (+`.onnx.json`) | 73 MB | ne | 18 | 22050 Hz |
| `ne_NP-chitwan-medium.onnx` (+`.onnx.json`) | 60 MB | ne | 1 | 22050 Hz |

- **Source:** `rhasspy/piper-voices` (HF) · runtime `piper-tts` · MIT runtime (per-voice data licenses vary — audit before commercial use).
- Each voice = `.onnx` weights + `.onnx.json` config (must stay paired).

## Not transferred (out of v1 scope)

- **OmniVoice** (`k2-fsa/OmniVoice`) — future GPU voice-cloning engine; GPU-only, ONNX codec export incomplete.
- **Qwen3-ASR ONNX**, and other benchmarked-but-rejected models — see the research repo.
