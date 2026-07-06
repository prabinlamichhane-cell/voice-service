# syntax=docker/dockerfile:1
# CPU image. Models are mounted at runtime (not baked) so they update independently.
FROM python:3.12-slim AS base

# libsndfile for soundfile (WAV/FLAC/OGG decode+encode)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VOICE_SERVICE_MODELS_DIR=/models

WORKDIR /app

# Install deps first (better layer caching)
COPY pyproject.toml README.md ./
COPY src ./src
# Include the real engine runtimes (sherpa-onnx + piper-tts)
RUN pip install --upgrade pip && pip install ".[engines]"

COPY config ./config

# Non-root
RUN useradd -m app && chown -R app /app
USER app

EXPOSE 8000

# Readiness gate: /readyz returns 503 until models are warm
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
    CMD python -c "import httpx,sys; sys.exit(0 if httpx.get('http://localhost:8000/readyz').status_code==200 else 1)"

CMD ["voice-service"]
