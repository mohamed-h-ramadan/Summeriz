# Production Dockerfile for Summeriz 2.0 FastAPI Backend
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    MODEL_PATH=/app/artifacts/best_model \
    DEVICE=auto \
    SERVE_FRONTEND=false

WORKDIR /app

# Create non-root user for secure container execution
RUN useradd -m -u 1000 summeriz

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r backend/requirements.txt

COPY --chown=summeriz:summeriz backend ./backend

# Model weights are mounted at runtime via read-only volume (never baked into image)
RUN mkdir -p /app/artifacts && chown -R summeriz:summeriz /app/artifacts

USER summeriz

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)" || exit 1

CMD ["sh", "-c", "uvicorn backend.app.main:app --host ${API_HOST:-0.0.0.0} --port ${API_PORT:-8000}"]
