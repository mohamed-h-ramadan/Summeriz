# Summeriz 2.0 — System Architecture

## High-Level Architecture

```mermaid
flowchart LR
    User["User Browser\n(Desktop / Tablet / Mobile)"] -->|"HTTPS (GitHub Pages)"| FE["React + TypeScript + Vite\nTailwind CSS + Lucide Icons\nLight/Dark Theme"]
    FE -->|"REST JSON over HTTPS\n/health · /api/model-info\n/api/tokenize · /api/summarize"| API["FastAPI Backend (Uvicorn)\nPydantic v2 Validation\nCORS · Non-Root Container"]
    API -->|"Singleton Lifecycle\ntorch.inference_mode()"| ML["Winning Seq2Seq Model\nfacebook/mbart-large-50\nexp2_l4_scaled_22k_lr25e5_d015\n610.9M params"]
    ML -->|"Read-Only Volume\n./artifacts:/app/artifacts:ro"| VOL["Persistent Model Volume\n(Safetensors + SentencePiece)"]
```

## Component Responsibilities

1. **Frontend (`frontend/`)**:
   - React 18 + TypeScript + Vite (`base: '/Summeriz/'` for GitHub Pages) + Tailwind CSS + Lucide Icons.
   - Automatic Light/Dark mode (`prefers-color-scheme` + `localStorage` persistence).
   - Automatic LTR/RTL adaptation (`dir="ltr"` / `dir="rtl"`, `unicode-bidi: plaintext`) for English, MSA Arabic, and Egyptian Arabic.
   - Real-time token counting via `POST /api/tokenize` with strict single-pass `512`-token enforcement (never silently truncates) and opt-in `2,048`-token hierarchical chunking.

2. **Backend (`backend/app/`)**:
   - FastAPI + Uvicorn with Pydantic v2 request/response validation and structured JSON error handling.
   - `ModelManager` loads the winning `facebook/mbart-large-50` checkpoint **once at startup** via FastAPI lifespan, never per request.
   - Separate token limits: `MAX_INPUT_TOKENS=512` (encoder) vs `MAX_SUMMARY_TOKENS=96` (decoder).
   - Conservative Arabic cleaning (Unicode NFC, zero-width/tatweel/diacritics cleanup while preserving hamza, taa marbuta, punctuation, and Egyptian dialect).

3. **Containerization & Deployment (`docker-compose.yml`, `.github/workflows/`)**:
   - `backend/Dockerfile`: Python 3.12-slim, non-root `summeriz` user, health check, read-only model volume `./artifacts:/app/artifacts:ro`.
   - `frontend/Dockerfile`: Multi-stage Node 20 build -> Nginx 1.27 Alpine with `/api/` reverse proxy and SPA routing.
   - `.github/workflows/deploy-pages.yml`: Automated GitHub Actions build & deployment to `https://mohamed-h-ramadan.github.io/Summeriz/`.
   - Recommended separate backend hosting: **Hugging Face Spaces (Docker SDK — 16 GB RAM Free Tier)** or Render/Railway with HTTPS, because `mbart-large-50` (`610.9M` params) requires ~3.5–4.5 GB RAM in FP32 CPU inference (exceeding 512 MB free tiers).
