# Production Dockerfile for Summeriz (compatible with Hugging Face Spaces, Railway, Render & VPS)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    DEVICE=auto \
    MAX_CACHED_MODELS=3 \
    SERVE_FRONTEND=true

WORKDIR /app

# Create non-root runtime user (uid 1000 required by Hugging Face Spaces Docker SDK)
RUN useradd -m -u 1000 summeriz

# Install lean CPU PyTorch first, then remaining backend dependencies
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r backend/requirements.txt

# Copy application source, static frontend, and tracked configs/tokenizers
COPY --chown=summeriz:summeriz backend ./backend
COPY --chown=summeriz:summeriz frontend ./frontend
COPY --chown=summeriz:summeriz scripts ./scripts
COPY --chown=summeriz:summeriz outputs/configs ./outputs/configs
COPY --chown=summeriz:summeriz outputs/source ./outputs/source
COPY --chown=summeriz:summeriz outputs/tokenizers ./outputs/tokenizers

RUN mkdir -p /app/outputs/models && chown -R summeriz:summeriz /app/outputs

USER summeriz

EXPOSE 7860

# Optional: if MODEL_ARTIFACTS_BASE_URL is set, fetch missing .pt weights before starting Uvicorn
CMD ["sh", "-c", "if [ -n \"$MODEL_ARTIFACTS_BASE_URL\" ]; then python scripts/download_models.py --base-url \"$MODEL_ARTIFACTS_BASE_URL\"; fi && uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
