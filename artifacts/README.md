# Model Artifacts Directory (`artifacts/`)

Large model weight files (~2.44 GB) are **never committed to Git**.

## Winning Checkpoint (Google Colab NVIDIA L4)

- **Experiment ID:** `exp2_l4_scaled_22k_lr25e5_d015`
- **Base Architecture:** `facebook/mbart-large-50` (`610.9M` parameters)
- **Google Drive Source Path:**
  `/content/drive/MyDrive/Summeriz_2_0/experiments/exp2_l4_scaled_22k_lr25e5_d015/best_model`

## Required Files Inside `artifacts/best_model/`

Download the entire `best_model/` folder from Google Drive and place it at `artifacts/best_model/` so it contains:

- `config.json`
- `generation_config.json`
- `model.safetensors` (`2.28 GiB`, 516 tensors)
- `tokenizer.json` (`16.32 MiB`)
- `tokenizer_config.json`

## Docker Volume Mounting

`docker-compose.yml` mounts `./artifacts:/app/artifacts:ro` into the backend container so weights persist across restarts and are never baked into the Docker image.
