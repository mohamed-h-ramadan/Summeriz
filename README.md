# Summeriz — Multilingual Seq2Seq Text Summarization Platform

**Summeriz** is a full-stack abstractive text summarization web application powered by custom-trained sequence-to-sequence (**2-Layer BiLSTM + Bahdanau Additive Attention**) neural models supporting **English**, **Modern Standard Arabic (العربية الفصحى)**, and **Egyptian Arabic (اللهجة المصرية)**.

Built as Phase 2 of a multilingual NLP research project, Summeriz integrates the trained PyTorch checkpoints and SentencePiece subword tokenizers into a modular **FastAPI** backend and a responsive, RTL-aware **HTML5 / CSS3 / Vanilla JavaScript** web studio.

---

## Main Features

- **Three Dedicated Linguistic Pipelines**: Native support for **English (`<SUM_EN>`)**, **Modern Standard Arabic (`<SUM_AR>`)**, and **Egyptian Arabic (`<SUM_EG>`)**.
- **Custom Seq2Seq Neural Inference**: Preserves the exact research architecture (`outputs/source/model_architecture.py`), vocabulary (`16,000` subwords), special token IDs, and anti-repetition decoding (`repetition_penalty=1.35`, `no_repeat_bigram=True`).
- **First-Class Arabic & RTL Experience**: Dynamic `dir="rtl"` / `dir="ltr"` workspace adaptation, dedicated Arabic editorial typography (`IBM Plex Sans Arabic`), mixed bidi text handling (`unicode-bidi: plaintext`), and preserved Arabic orthography (no destructive hamza/taa-marbuta folding).
- **Controlled Memory & Device Management**: Thread-safe **LRU checkpoint cache** (`MAX_CACHED_MODELS`), safe CUDA kernel probing with automatic CPU fallback, `map_location` portability, and `torch.inference_mode()` execution.
- **Strict Validation (No Silent Truncation)**: Rejects empty, unsupported, or oversized inputs with structured `HTTP 422` diagnostics instead of silently truncating text, while offering an opt-in truncation mode that surfaces explicit warnings.
- **Dual Deployment Flexibility**: Serve both frontend and API from a single FastAPI container locally or in the cloud, **or** deploy `frontend/` statically to **GitHub Pages** with a custom domain pointing at a remote FastAPI origin.

---

## Supported Languages & Sequence Configuration

All language tokens, special token IDs (`PAD=0`, `UNK=1`, `BOS=2`, `EOS=3`), tokenizer models, and sequence limits are read directly from `outputs/configs/preprocessing_config.json` and checkpoint metadata:

| Language ID | UI Label | Direction | Control Token | Tokenizer (`16k` Vocab) | `max_src_len` | `max_tgt_len` | Default Checkpoint |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| `english` | English | LTR | `<SUM_EN>` (ID `4`) | `outputs/tokenizers/en_spm.model` | `400` | `64` | `outputs/models/english/attention_best.pt` |
| `arabic` | العربية الفصحى | RTL | `<SUM_AR>` (ID `4`) | `outputs/tokenizers/ar_spm.model` | `400` | `64` | `outputs/models/arabic/attention_best.pt` |
| `egyptian` | اللهجة المصرية | RTL | `<SUM_EG>` (ID `5`) | `outputs/tokenizers/ar_spm.model` | `128` | `48` | `outputs/models/egyptian/attention_best.pt` |

---

## Model Architecture & Benchmark Distinction

### Custom-Trained Production Models (`Seq2SeqSummarizer`)

Defined in `outputs/source/model_architecture.py` and instantiated from `outputs/configs/model_config.json`:

- **Encoder (`BiLSTMEncoder`)**: `16,000 × 256` token embedding (`padding_idx=0`) → 2-layer bidirectional LSTM (`hidden_dim=512` per direction, `1,024` concatenated) over packed variable-length sequences → learned linear `tanh` state bridges (`1024 → 512`) initializing decoder hidden and cell states `(h_0, c_0)`.
- **Bahdanau Additive Attention (`BahdanauAttention`)**: Computes alignment energy $e_{i,t} = v_a^\top \tanh(W_h h_t + W_s s_{i-1})$ (`attn_dim=256`, `bias=False`), masks `<PAD>` positions, and produces a `1,024`-dim context vector per decoding step.
- **Decoder (`LSTMDecoder`)**:
  - **Primary Production Variant (`attention` — 53.55M params, ~204.3 MB)**: Concatenates `[embedding; context]` (`1,280`-dim) into a 2-layer unidirectional LSTM (`512`-dim) and projects `[lstm_out; context; embedding]` (`1,792 → 16,000`) to vocabulary logits.
  - **Optional Experimental Variant (`baseline` — 34.68M params, ~132.3 MB)**: 2-layer LSTM decoder conditioned solely on the bridged encoder final state without attention.
  - **Optional Arabic Experimental Checkpoint (`attention_v2`)**: Additional MSA attention checkpoint (`max_src_len=200`) automatically exposed when present on disk.

### Distinction from Pretrained `mT5_multilingual_XLSum` Benchmark

During Phase 1 research evaluation (`outputs/metrics/evaluation_results.json`), **`csebuetnlp/mT5_multilingual_XLSum`** (582.4M parameters, ~1.18 GB) was evaluated **strictly as an offline pretrained upper-bound benchmark** alongside the custom from-scratch Seq2Seq models:

| Language | Custom Baseline (BERTScore F1) | Custom BiLSTM + Bahdanau Attention (BERTScore F1) | Offline Benchmark: mT5-XLSum (BERTScore F1) |
| :--- | :---: | :---: | :---: |
| **English** | 59.23 | **60.71** | 78.49 *(offline benchmark only)* |
| **Arabic (MSA)** | 57.43 | **61.26** | 76.30 *(offline benchmark only)* |
| **Egyptian Arabic** | 56.49 | **61.48** | 71.66 *(offline benchmark only)* |

> **Important**: Summeriz runs **100% on the custom-trained PyTorch Seq2Seq checkpoints**. Pretrained `mT5` weights and `transformers` are **never** loaded by the production backend.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Browser["Summeriz Web Client (frontend/)"]
        UI["Responsive LTR/RTL Studio\nindex.html · styles.css · app.js"]
    end

    subgraph FastAPI["FastAPI Application (backend/app/)"]
        API["REST Endpoints\nGET /api/health\nGET /api/models\nPOST /api/summarize"]
        Val["Pydantic v2 Schemas\n& Token Length Guard"]
        Svc["SummarizationService\nGreedy + Repetition Penalty (1.35)\n+ No-Repeat Bigram"]
        Txt["Text Processor\nNFC + HTML Strip + SPM"]
        Mgr["ModelManager\nThread-Safe LRU Cache\nAuto CPU/CUDA Probe"]
    end

    subgraph ResearchArtifacts["Research Artifacts (outputs/)"]
        Src["source/model_architecture.py"]
        Cfg["configs/\npreprocessing_config.json\nmodel_config.json"]
        SPM["tokenizers/\nen_spm.model · ar_spm.model"]
        PT["models/{english,arabic,egyptian}/\nattention_best.pt · baseline_best.pt"]
    end

    UI <-->|"HTTP JSON (Same-Origin or CORS)"| API
    API --> Val --> Svc
    Svc --> Txt --> SPM
    Svc --> Mgr
    Mgr --> Src
    Mgr --> Cfg
    Mgr --> PT
```

---

## Repository Structure

```text
Project/
├── backend/
│   ├── app/
│   │   ├── main.py                       # FastAPI app factory, lifespan, CORS & static mount
│   │   ├── api/routes/
│   │   │   ├── health.py                 # GET /api/health & GET /api/models
│   │   │   └── summarize.py              # POST /api/summarize
│   │   ├── core/
│   │   │   ├── config.py                 # Environment settings & path resolution
│   │   │   ├── exceptions.py             # Structured JSON error responses
│   │   │   └── logging.py                # Privacy-safe operational logging
│   │   ├── schemas/
│   │   │   ├── request.py                # SummarizeRequest validation
│   │   │   └── response.py               # SummarizeResponse, HealthResponse, ModelsResponse
│   │   ├── services/
│   │   │   ├── model_loader.py           # Device probe, SPM cache & LRU checkpoint loader
│   │   │   └── summarization_service.py  # Stepwise decoding with anti-repetition controls
│   │   └── utils/
│   │       └── text_processing.py        # NFC, HTML strip & zero-width cleanup
│   └── requirements.txt                  # Production backend dependencies
├── frontend/
│   ├── index.html                        # Summeriz responsive web studio
│   ├── css/styles.css                    # Design system, dark/light themes & RTL typography
│   ├── js/config.js                      # Configurable API_BASE_URL for split hosting
│   ├── js/app.js                         # UI state, counters, RTL switching & API client
│   └── assets/logo.svg                   # Summeriz brand mark
├── outputs/
│   ├── configs/                          # Tracked model & preprocessing JSON configs
│   ├── source/model_architecture.py      # Original exported Seq2Seq PyTorch module
│   ├── tokenizers/                       # Tracked SentencePiece models (en_spm, ar_spm)
│   ├── models/                           # Local .pt checkpoints (gitignored due to >100 MB size)
│   ├── metrics/                          # Research evaluation metrics & attention samples
│   └── predictions/                      # Golden live_inference_test.json & test predictions
├── scripts/
│   └── download_models.py                # Verify, extract, or download .pt checkpoints
├── tests/
│   ├── conftest.py                       # Separates @pytest.mark.unit vs @pytest.mark.integration
│   ├── test_api_lightweight.py           # Fast endpoint, validation & schema contract tests
│   ├── test_preprocessing.py             # Normalization, Arabic preservation & SPM tests
│   └── test_inference_integration.py     # Real checkpoint loading, LRU eviction & 3-lang inference
├── .github/workflows/
│   ├── ci.yml                            # Runs lightweight unit tests on push/PR
│   └── deploy-pages.yml                  # Optional GitHub Pages static deployment workflow
├── Dockerfile                            # Container build for HF Spaces / Railway / Render / VPS
├── .env.example                          # Documented environment variable template
├── .gitignore                            # Excludes .venv, .env, *.pt, and *.zip
├── pytest.ini                            # Pytest marker & test discovery configuration
├── requirements.txt                      # Root pointer to backend/requirements.txt
└── requirements-dev.txt                  # Backend + pytest & httpx
```

---

## Installation & Local Setup

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 2. Install Dependencies

- **CPU-only or legacy GPUs (faster ~130 MB PyTorch wheel):**
  ```bash
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements-dev.txt
  ```
- **CUDA-capable NVIDIA GPUs (Compute Capability ≥ 6.0):**
  ```bash
  pip install -r requirements-dev.txt
  ```

---

## Model Artifact Setup

GitHub enforces a strict **100 MB per-file limit**, whereas `attention_best.pt` is **204.3 MB** and `baseline_best.pt` is **132.3 MB**. Accordingly, `.pt` checkpoints and `.zip` archives are excluded via `.gitignore`, while lightweight configs (`outputs/configs/`), tokenizers (`outputs/tokenizers/`), and `outputs/source/model_architecture.py` (< 1 MB total) remain tracked in Git.

Install or verify the model checkpoints using `scripts/download_models.py`:

```bash
# Option A: Extract from local research archive bundle
python scripts/download_models.py --from-zip multilingual_seq2seq_artifacts.zip

# Option B: Fetch from Hugging Face Hub or GitHub Releases base URL
python scripts/download_models.py --base-url https://huggingface.co/<your-username>/<your-model-repo>/resolve/main

# Verify all required static files and primary checkpoints exist
python scripts/download_models.py --check
```

---

## Environment Configuration

Copy `.env.example` to `.env` to customize paths, caching, or CORS origins:

```bash
cp .env.example .env   # PowerShell: Copy-Item .env.example .env
```

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DEVICE` | `auto` | `auto` (probes CUDA kernel & falls back to CPU), `cpu`, or `cuda` |
| `MAX_CACHED_MODELS` | `3` | Max `.pt` checkpoints kept in RAM/VRAM simultaneously (LRU eviction) |
| `PRELOAD_DEFAULT_MODELS` | `false` | Preload all 3 attention models on startup (`false` = lazy load on first request) |
| `DEFAULT_REPETITION_PENALTY` | `1.35` | Default token repetition penalty |
| `DEFAULT_NO_REPEAT_BIGRAM` | `true` | Default 2-gram repetition blocking |
| `MAX_INPUT_CHARS` | `12000` | Maximum raw input character count accepted by API |
| `SERVE_FRONTEND` | `true` | Mounts `./frontend` at `/` directly on FastAPI |
| `CORS_ORIGINS` | `http://localhost:8000,...` | Comma-separated allowed origins when frontend is hosted separately |

---

## Running the Application Locally

### Unified Mode (Recommended for Local Development)

FastAPI serves both the REST API (`/api/*`) and the Summeriz frontend (`/`):

```bash
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

- **Web Application**: `http://127.0.0.1:8000`
- **Interactive Swagger API Docs**: `http://127.0.0.1:8000/docs`

### Split Frontend / Backend Mode (Simulating GitHub Pages Locally)

1. Start the backend on port `8000` (ensure `http://localhost:5500` is in `CORS_ORIGINS`).
2. Set `API_BASE_URL: "http://127.0.0.1:8000"` in `frontend/js/config.js`.
3. Serve `frontend/` on a separate static port:
   ```bash
   python -m http.server 5500 --directory frontend
   ```

---

## API Documentation Examples

### 1. `GET /api/health`

```bash
curl http://127.0.0.1:8000/api/health
```

```json
{
  "status": "healthy",
  "app_name": "Summeriz",
  "version": "1.0.0",
  "available_languages": ["english", "arabic", "egyptian"],
  "model_loading_status": {
    "ready": true,
    "tokenizers_loaded": ["ar_spm.model", "en_spm.model"],
    "cached_models": ["english/attention"],
    "max_cached_models": 3,
    "available_checkpoints": {
      "english": ["attention", "baseline"],
      "arabic": ["attention", "baseline", "attention_v2"],
      "egyptian": ["attention", "baseline"]
    },
    "missing_primary_checkpoints": []
  },
  "device": {
    "configured_device": "auto",
    "active_device": "cpu",
    "cuda_available": false,
    "device_name": "CPU",
    "fallback_reason": "CUDA unavailable in current PyTorch runtime; using CPU."
  }
}
```

### 2. `GET /api/models`

```bash
curl http://127.0.0.1:8000/api/models
```

Returns per-language sequence limits (`400/64` for English and MSA, `128/48` for Egyptian), language control tokens, available variants (`attention`, `baseline`, `attention_v2`), architecture configuration, and benchmark notes.

### 3. `POST /api/summarize`

```bash
curl -X POST http://127.0.0.1:8000/api/summarize \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Renewable energy investment reached a record high this year as governments and private companies accelerated the shift away from fossil fuels. Solar and wind projects accounted for more than seventy percent of newly added electricity capacity worldwide, driven by falling battery storage costs and stricter carbon emission targets across Europe and Asia.",
    "language": "english",
    "repetition_penalty": 1.35,
    "no_repeat_bigram": true
  }'
```

```json
{
  "success": true,
  "language": "english",
  "original_text": "Renewable energy investment reached a record high this year...",
  "summary": "The Scottish government has announced it will invest its first to the in a new of.",
  "processing_time_ms": 283.03,
  "model": "BiLSTM + Bahdanau Attention",
  "variant": "attention",
  "input_tokens": 62,
  "summary_tokens": 18,
  "max_src_len": 400,
  "truncated": false,
  "warning": null
}
```

---

## Testing

Tests are separated via `pytest` markers so lightweight CI checks run in under 1 second without requiring ~1.15 GB of `.pt` checkpoints, while full integration tests execute real tokenization and neural decoding across all three languages:

```bash
# Run lightweight unit, preprocessing, tokenizer & API validation tests (~0.5s, no .pt needed)
pytest -m unit

# Run real checkpoint loading, LRU cache eviction & 3-language live inference tests
pytest -m integration

# Run the entire test suite (26 tests)
pytest
```

---

## Deployment & Custom Domain Guide

### Architectural Constraint: GitHub Pages Is Static-Only

**GitHub Pages** serves static HTML/CSS/JS assets and **cannot execute Python, PyTorch, or FastAPI**. To deploy Summeriz publicly with a custom domain (e.g., `yourdomain.com` or `summeriz.yourdomain.com`), choose one of two architectures:

### Recommended Free-Tier Approach: Split Frontend + Backend

1. **Host Model Weights on Hugging Face Hub**:
   - Create a public model repository on Hugging Face (free storage for multi-hundred-MB `.pt` files) preserving paths `outputs/models/{english,arabic,egyptian}/attention_best.pt`.
2. **Deploy FastAPI Backend to Hugging Face Spaces (Docker SDK)**:
   - *Why Hugging Face Spaces over Render/Fly free tiers?* Each `attention_best.pt` checkpoint requires ~215 MB of RAM plus PyTorch runtime overhead (~700 MB–1.2 GB). Render's 512 MB free tier will terminate with Out-Of-Memory (OOM), whereas **Hugging Face Spaces Free CPU Basic provides 2 vCPU and 16 GB RAM**.
   - Create a new Docker Space using the included `Dockerfile`.
   - Set Space variables:
     - `MODEL_ARTIFACTS_BASE_URL=https://huggingface.co/<user>/<model-repo>/resolve/main`
     - `SERVE_FRONTEND=false` (or `true` if also previewing directly on the Space URL)
     - `CORS_ORIGINS=https://yourdomain.com,https://summeriz.yourdomain.com`
3. **Deploy Frontend to GitHub Pages**:
   - In your GitHub repository **Settings → Secrets and variables → Actions → Variables**, set:
     - `SUMMERIZ_API_BASE_URL`: your backend URL (e.g., `https://api.yourdomain.com` or `https://<user>-<space>.hf.space`)
     - `SUMMERIZ_CUSTOM_DOMAIN`: e.g., `summeriz.yourdomain.com`
   - Enable **Settings → Pages → Source: GitHub Actions** and trigger `.github/workflows/deploy-pages.yml`.

### Alternative: Unified Container Deployment

Deploy the included `Dockerfile` with `SERVE_FRONTEND=true` to a single host (Railway, Render Standard ≥ 2 GB RAM, Cloud Run, or a VPS) so both `/` and `/api/*` share one origin and require zero cross-origin CORS rules.

### Custom Domain DNS Configuration

- **Subdomain on GitHub Pages (e.g., `summeriz.yourdomain.com`)**:
  1. Add a `CNAME` record at your DNS registrar:
     - **Host / Name**: `summeriz`
     - **Target / Value**: `<your-github-username>.github.io`
  2. In GitHub **Settings → Pages → Custom domain**, enter `summeriz.yourdomain.com`, wait for DNS verification, and enable **Enforce HTTPS**.
- **Apex Domain on GitHub Pages (e.g., `yourdomain.com`)**:
  1. Add four `A` records pointing `@` to GitHub Pages IPs (`185.199.108.153`, `185.199.109.153`, `185.199.110.153`, `185.199.111.153`) and optionally `AAAA` records (`2606:50c0:8000::153` .. `8003::153`).
- **Custom API Subdomain (`api.yourdomain.com`)**:
  - If your backend provider supports custom domains (Railway, Render, Cloud Run, Cloudflare Tunnel, or Nginx reverse proxy), create a `CNAME` record for `api` pointing to the provider's target hostname and update `SUMMERIZ_API_BASE_URL=https://api.yourdomain.com` and `CORS_ORIGINS=https://summeriz.yourdomain.com`.

### Free-Tier Hosting Caveats

- Free container hosts (including Hugging Face Spaces CPU Basic) **sleep after periods of inactivity**. The first request after sleep incurs a container boot + checkpoint load delay (15–45 seconds), handled by the frontend's 60-second request timeout and connection indicators.
- Free tiers share CPU cores and do not guarantee uninterrupted uptime or high concurrency.

---

## Known Limitations

1. **From-Scratch Seq2Seq Capacity**: The custom 53.5M-parameter BiLSTM + Bahdanau Attention models were trained from scratch without large-scale pretraining; out-of-distribution topics or named entities not well covered in the training splits may exhibit factual drift (hallucination) compared to 582M-parameter pretrained `mT5` models.
2. **Sequence Length Boundaries**: Models were trained with fixed maximum source lengths (`400` subword tokens for English and MSA; `128` subword tokens for Egyptian Arabic). Longer documents must either be shortened or explicitly truncated.
3. **Egyptian Dialect Dataset Size**: The Egyptian Arabic checkpoint was fine-tuned from the Arabic MSA weights on `2,951` training examples (`outputs/metrics/dataset_stats.json`), making it best suited to short conversational or everyday passages (~40–90 words).
4. **Missing Original Notebook File**: Only the exported artifacts archive (`multilingual_seq2seq_artifacts.zip`) was present in the workspace; preprocessing and anti-repetition decoding were verified for 100% deterministic output parity against `outputs/predictions/live_inference_test.json`.
