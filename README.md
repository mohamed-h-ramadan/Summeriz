# Summeriz 2.0 — Multilingual Abstractive Text Summarization Platform

**Summeriz 2.0** is a full-stack, research-grade multilingual abstractive text summarization software product powered by a fine-tuned **`facebook/mbart-large-50` (`610.9M` parameters)** Encoder–Decoder Sequence-to-Sequence Transformer supporting **English**, **Modern Standard Arabic (MSA)**, and **Egyptian Arabic (Colloquial)**.

- **GitHub Repository:** https://github.com/mohamed-h-ramadan/Summeriz
- **Execution Mode:** Local & Docker Compose (`http://localhost:8080` frontend · `http://localhost:8000` FastAPI API & `/docs`)

---

## 1. Project Overview & Motivation

Modern professionals, students, and researchers consume vast volumes of multilingual documents daily, yet most summarization systems focus exclusively on English or treat all Arabic dialects identically. **Summeriz 2.0** addresses this gap by delivering an end-to-end abstractive summarization system engineered for **quality, factual faithfulness, dialect preservation, zero data leakage, and reproducible deployment**.

## 2. Problem Statement & Objectives

- **Problem:** Long-form documents across English, MSA Arabic, and colloquial Egyptian Arabic are time-consuming to read, and naive multilingual models frequently suffer from dialect confusion (flattening Egyptian Arabic into MSA), silent truncation, repetition loops, and train–test leakage.
- **Objectives:**
  1. Build a leakage-free multilingual corpus covering English, MSA, and Egyptian Arabic.
  2. Fine-tune and compare Encoder–Decoder Seq2Seq Transformer configurations with systematic **overfitting** and **underfitting** monitoring.
  3. Evaluate each language independently on an untouched test set.
  4. Deliver a production-ready FastAPI + React/TypeScript/Tailwind + Docker software product.

---

## 3. Main Features

- **Three Dedicated Linguistic Modes + Auto-Detection:** English (`[EN]`), Modern Standard Arabic (`[MSA]`), and Egyptian Arabic (`[EGY]`) with automatic LTR/RTL UI adaptation.
- **Fine-Tuned `mBART-large-50` Seq2Seq Model:** Winning checkpoint `exp2_l4_scaled_22k_lr25e5_d015` trained on Google Colab NVIDIA L4 GPU (`BF16`).
- **Strict Non-Truncating Token Limits:** Separate, transparent limits (**`512` max input tokens** vs **`96` max summary tokens**), live token counting via `POST /api/tokenize`, and opt-in 2-stage overlapping hierarchical chunking up to **`2,048` tokens**.
- **Modern AI SaaS Interface:** React 18 + TypeScript + Vite + Tailwind CSS + Lucide Icons with persistent Light/Dark mode (`prefers-color-scheme` aware) and full Desktop/Tablet/Mobile responsiveness.
- **Containerized & CI Ready:** Multi-stage Nginx frontend + non-root FastAPI backend with read-only model volume (`./artifacts:/app/artifacts:ro`) and GitHub Actions CI.

---

## 4. System Architecture & Technology Stack

```mermaid
flowchart LR
    Browser["React + TypeScript + Tailwind UI\n(Nginx :8080 / Vite :5173)"] -->|"HTTP JSON\n/health · /api/model-info\n/api/tokenize · /api/summarize"| API["FastAPI + Uvicorn Backend\nPydantic v2 · CORS · Non-Root (:8000)"]
    API -->|"Singleton Lifecycle\ntorch.inference_mode()"| Model["Winning Seq2Seq Checkpoint\nfacebook/mbart-large-50\nexp2_l4_scaled_22k_lr25e5_d015"]
    Model -->|"Read-Only Volume\n./artifacts:/app/artifacts:ro"| Vol["Persistent Model Artifacts"]
```

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 18, TypeScript, Vite 6, Tailwind CSS 3, Lucide Icons, Vitest + React Testing Library |
| **Backend** | Python 3.12, FastAPI, Uvicorn, Pydantic v2, PyTorch, Hugging Face Transformers, SentencePiece |
| **Infrastructure** | Docker, Docker Compose, Nginx 1.27 Alpine, GitHub Actions CI |
| **ML Training** | Google Colab NVIDIA L4 GPU (`22.03 GB VRAM`, native `BF16`), Jupyter (`notebook/notebook.ipynb`) |

See [docs/architecture/SYSTEM_ARCHITECTURE.md](docs/architecture/SYSTEM_ARCHITECTURE.md) for full architectural details.

---

## 5. Datasets, Preprocessing & Zero-Leakage Audit

| Language | Dataset | License | Clean Train | Clean Val | Untouched Test | Splitting Strategy |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **English** | `csebuetnlp/xlsum` (`english`) | `cc-by-nc-sa-4.0` | `306,271` | `11,533` | `11,535` | Official BBC splits + cross-split dedup |
| **MSA Arabic** | `csebuetnlp/xlsum` (`arabic`) | `cc-by-nc-sa-4.0` | `37,228` | `4,678` | `4,689` | Official BBC splits + cross-split dedup |
| **Egyptian Arabic** | `Omar-youssef/Egyptian-text-summarization` | `apache-2.0` | `2,949` | `370` | `370` | **Group-Aware (`GroupShuffleSplit`)** on `738` `source_topics` |

- **Rejected / Excluded Candidates:** `LANS` (not publicly downloadable; requires author email request for 32 GB XML), `MINERVA-TEAM/minerva-ar-en-summarization-v2` (unspecified license, 541 rows of code-switched CS lecture transcripts), `FahdSeddik/AGS-Corpus` (GPT-3.5 Turbo synthetic summaries — excluded from evaluation).
- **Conservative Arabic Preprocessing:** Unicode NFC normalization + removal of zero-width characters, Tatweel (`ـ`), and inconsistent web diacritics while **preserving Hamza (`أ/إ/آ`), Taa Marbuta (`ة`), punctuation, and authentic Egyptian dialect**.
- **Data Leakage Prevention:** Two-stage 5-gram + TF-IDF cosine deduplication removed **360 hidden near-duplicate leaks** (`178` English, `182` MSA) across official XL-Sum splits. Final verification confirmed **`0` hash overlap**, **`0` topic group overlap**, **`0` near-duplicates (`>= 0.85`)**, and **`0` synthetic rows in validation/test**.

![EDA Length Distributions](evaluation/reports/length_distributions.png)

---

## 6. Seq2Seq Architecture, L4 Training & Experiment Comparison

### Model Selection Evidence (`mBART-large-50` vs `mT5`)
On our validation corpus, `facebook/mbart-large-50` achieved **29% better token efficiency on MSA** (`1.71` vs `2.21` tok/word) and **21% better efficiency on Egyptian Arabic** (`1.90` vs `2.29` tok/word) with `0.0% <unk>`, plus Denoising Autoencoder pretraining ideally aligned with abstractive summarization.

### Training Environment
- **Hardware:** Google Colab **NVIDIA L4 GPU (`22.03 GB VRAM`)**, `CUDA 13.0`, `PyTorch 2.14.1+cu130`, `52.96 GB` RAM.
- **Precision & Optimization:** Native **`BF16` (`torch.bfloat16`)**, Gradient Checkpointing, `AdamW` with decoupled weight decay (`bias`/LayerNorm excluded), Linear Warmup (`10%`) + Cosine LR Decay, Label Smoothing (`0.05`), Gradient Clipping (`1.0`), Effective Batch Size = `16` (`batch_size=4 × grad_accum=4`).

### Controlled Experiment Comparison (Validation)

| Experiment | Train Mix | Hyperparameters | Best Epoch | Mean Val Loss | EN RL | MSA RL | EG RL | Mean Val ROUGE-L |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp1_l4_baseline_12k_lr3e5` | `4.5k EN / 4.5k MSA / 2.95k EG` (`11,949`) | `lr=3e-5, d=0.10, wd=0.02, ls=0.05` | `3` | `2.0509` | `23.78` | `23.70` | `37.02` | `28.17` |
| **`exp2_l4_scaled_22k_lr25e5_d015` (Winner)** | `8k EN / 8k MSA / 2.95k×2 EG` (`21,898`) | `lr=2.5e-5, d=0.15, wd=0.03, ls=0.05` | **`3`** | **`1.9915`** | **`25.36`** | **`25.64`** | `34.93` | **`28.64`** |

---

## 7. Independent Unseen Test Set Evaluation Results

Evaluated on **970 strictly unseen test samples** (`exp2_l4_scaled_22k_lr25e5_d015/best_model`, Beam Search `num_beams=4`, `no_repeat_ngram_size=3`, `repetition_penalty=1.15`):

| Language | Test Samples | ROUGE-1 | ROUGE-2 | ROUGE-L | 3-Gram Repetition | Novel Words (Abstractive) | Compression Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **English** | `300` | **`34.02`** | **`12.45`** | **`26.95`** | **`0.0%`** | `16.7%` | `0.059` |
| **MSA Arabic** | `300` | **`27.27`** | **`11.73`** | **`23.54`** | **`0.0%`** | `24.1%` | `0.064` |
| **Egyptian Arabic** | `370` *(full)* | **`35.11`** | **`15.46`** | **`31.28`** | **`0.0%`** | `20.8%` | `0.417` |

*Note: BERTScore was not computed during the L4 notebook run and is therefore not fabricated.*

![Summeriz 2.0 Academic Charts](evaluation/reports/summeriz_2_0_academic_charts.png)

### Sequence Limits & Model Limitations
- **Maximum Single-Pass Input Length:** **`512` tokens** (encoder training & inference limit).
- **Maximum Summary Generation Length:** **`96` tokens** (decoder `max_new_tokens`, distinct from input limit).
- **Long-Text Chunking:** Opt-in 2-stage overlapping hierarchical chunking up to **`2,048` tokens** (never silently truncates).
- **Known Limitations:** Egyptian training passages are shorter (median 47 words) than English/MSA news; occasional minor factual/temporal drift may occur on complex multi-entity documents.

---

## 8. Application Screenshots (Real Captures)

| Desktop Light Mode | Desktop Dark Mode | Mobile (`390×844`) |
| :---: | :---: | :---: |
| ![Desktop Light](docs/screenshots/desktop_1920x1080.png) | ![Desktop Dark](docs/screenshots/desktop_dark_mode.png) | ![Mobile](docs/screenshots/mobile_390x844.png) |

---

## 9. Model Artifact Retrieval, Local Setup & Docker

### 9.1 Retrieve Winning Model Artifacts from Google Drive
1. Download `/content/drive/MyDrive/Summeriz_2_0/experiments/exp2_l4_scaled_22k_lr25e5_d015/best_model` into `artifacts/best_model/`.
2. Confirm the checkpoint directory contains `artifacts/best_model/model.safetensors` (`2.28 GiB`, 516 tensors), `config.json`, `generation_config.json`, `tokenizer.json`, and `tokenizer_config.json`.
3. See [artifacts/README.md](artifacts/README.md) for the exact required file checklist and Docker volume details.

### 9.2 Environment Configuration
```bash
cp .env.example .env
```

### 9.3 Run Locally (Backend + Frontend)
```bash
# Backend (FastAPI on :8000)
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000

# Frontend (React + Vite on :5173)
cd frontend && npm install && npm run dev
```

### 9.4 Docker & Docker Compose
```bash
docker compose up --build     # Build & start frontend (:8080) + backend (:8000)
docker compose up -d          # Run detached
docker compose logs -f        # Inspect logs
docker compose down           # Stop containers (preserves ./artifacts volume)
```

---

## 10. API Documentation

Interactive Swagger UI is available at `/docs` when the backend is running.

- `GET /` — API overview & endpoints.
- `GET /health` & `GET /api/health` — Readiness, model/tokenizer status, device info.
- `GET /api/model-info` — Winning checkpoint metadata, separate `512`/`96` token limits, and verified L4 metrics.
- `POST /api/tokenize` — Exact input token count & auto-detected language.
- `POST /api/summarize` — Abstractive summarization returning `{ success, summary, language, detected_language, input_tokens, summary_tokens, compression_ratio, chunks_used, processing_time_ms, model }`.

---

## 11. Software Testing & Local Verification

- **Backend Tests (`pytest backend/tests/test_summeriz_v2_api.py -v`):** `9/9 passed` (unit, API, CORS, negative, and `model.safetensors` filename regression).
- **Frontend Tests (`cd frontend && npm test`):** `4/4 passed` (Vitest + React Testing Library); `tsc && vite build` passed.
- **Docker Compose End-to-End:** Verified live 3-language inference (English, MSA, Egyptian Arabic) and container restart persistence via `http://localhost:8080`.
- **Full QA Report:** [docs/testing/TEST_REPORT.md](docs/testing/TEST_REPORT.md).

---

## 12. Presentation & Future Improvements

- **Academic Presentation (23 Slides):** [docs/presentation/Summeriz_Project_Presentation.pptx](docs/presentation/Summeriz_Project_Presentation.pptx)
- **Future Improvements:** Scale fine-tuning to the full XL-Sum corpus (`306k EN / 37k MSA`), curate longer human-validated Egyptian Arabic passages (`300+` words), and add NLI-based factual consistency reranking over beam candidates.
