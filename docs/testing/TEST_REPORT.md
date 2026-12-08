# Summeriz 2.0 — Final Software Testing & QA Report

## 1. Master Verification Table (`artifacts/best_model/model.safetensors`)

| Test | Result | Evidence / Notes |
| :--- | :---: | :--- |
| **Checkpoint directory & metadata** | **PASSED** | `artifacts/best_model/model.safetensors` (`2,444,578,688 bytes`, `516` tensors, `format=pt`, `model.shared.weight` present), `config.json`, `generation_config.json`, `tokenizer.json` (`17.1 MB`), `tokenizer_config.json` |
| **Model loading** | **PASSED** | `AutoModelForSeq2SeqLM.from_pretrained(..., local_files_only=True)` + `tie_weights()` loaded `model.safetensors` in `26.59s` (local CPU) and `7s` (Docker CPU) |
| **Tokenizer loading** | **PASSED** | `MBart50Tokenizer` (`vocab=250054`, `en_XX=250004`, `ar_AR=250001`) loaded locally from `artifacts/best_model/tokenizer.json` |
| **English inference** | **PASSED** | Local FastAPI (`4.71s`) & Docker Nginx `:8080` (`19.11s`): coherent abstractive English summary |
| **MSA inference** | **PASSED** | Local FastAPI (`3.77s`) & Docker Nginx `:8080` (`4.88s`): accurate formal Arabic summary |
| **Egyptian Arabic inference** | **PASSED** | Local FastAPI (`4.69s`) & Docker Nginx `:8080` (`4.08s`): authentic Egyptian colloquial summary preserved |
| **Long-input handling** | **PASSED** | `779`-token input rejected with `HTTP 422 INPUT_TOO_LONG` when `use_chunking=False`; succeeded (`HTTP 200`, `2 chunks`, `25.65s`) when `use_chunking=True` |
| **FastAPI endpoints & regression** | **PASSED** | `9/9` pytest unit/API/CORS/negative/filename-regression tests passed (`5.05s`); live `/health`, `/api/model-info`, `/api/tokenize`, `/api/summarize` verified |
| **Frontend unit & build** | **PASSED** | `4/4` Vitest + RTL tests passed; `tsc && vite build` passed (`3.69s`, `57.11 kB` gzip JS) |
| **Docker build & runtime** | **PASSED** | `docker compose up --build -d` rebuilt `summeriz-backend` (`156.65 kB` build context — zero weights copied); both containers `healthy` with `./artifacts:/app/artifacts:ro` |
| **Docker restart regression** | **PASSED** | `docker compose restart` recovered to `healthy` (`model_loaded=True`) in `12s` and served real `HTTP 200` inference |
| **Mobile & responsive testing** | **PASSED** | Headless Chrome captures verified at `390×844`, `768×1024`, `1440×1600`, `1920×1080`, Dark Mode, and live Docker `docker_live_model_ready.png` |
| **Public deployment** | **NOT EXECUTED** | Awaits explicit user approval to commit/push to `origin/main` and deploy backend to Hugging Face Spaces |

---

## 2. Migration & Stabilization Fixes Verified
1. **Standardized checkpoint filename (`model.safetensors`):** Removed legacy `model-001.safetensors` fallback logic from `backend/app/services/model_loader.py`, standardized on `REQUIRED_WEIGHT_FILE = "model.safetensors"` with `local_files_only=True` and explicit `tie_weights()`, and added regression test `test_checkpoint_filename_regression_requires_model_safetensors`.
2. **Docker build context protection:** `.dockerignore` excludes `artifacts/best_model/`, `*.safetensors`, `frontend/node_modules/`, and `frontend/dist/`.
3. **Git safety:** Verified `git ls-files "artifacts/best_model/*" "*.safetensors"` returns `NONE`.
