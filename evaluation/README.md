# Evaluation Reports (`evaluation/`)

All quantitative metrics, experiment comparisons, and visual charts in `evaluation/reports/` were produced by the actual **Google Colab NVIDIA L4 GPU (`22.03 GB VRAM`, native `BF16`)** training and independent test evaluation runs recorded in [notebook.ipynb](../notebook/notebook.ipynb).

- **Google Drive Archive Source:** `/content/drive/MyDrive/Summeriz_2_0/summeriz_2_0_eval_reports.zip`
- **Winning Experiment:** `exp2_l4_scaled_22k_lr25e5_d015`

## Verified Independent Test Set Results (970 Unseen Samples)

| Language | Test Samples | ROUGE-1 | ROUGE-2 | ROUGE-L | 3-Gram Rep | Novel Words | Compression Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **English** | `300` | `34.02` | `12.45` | **`26.95`** | `0.0%` | `16.7%` | `0.059` |
| **MSA Arabic** | `300` | `27.27` | `11.73` | **`23.54`** | `0.0%` | `24.1%` | `0.064` |
| **Egyptian Arabic** | `370` *(full)* | `35.11` | `15.46` | **`31.28`** | `0.0%` | `20.8%` | `0.417` |

## Extracted Visual Charts

- `evaluation/reports/length_distributions.png` — EDA source & summary word-length distributions across English, MSA, and Egyptian Arabic.
- `evaluation/reports/summeriz_2_0_academic_charts.png` — Winner generalization curve (`Train CE` vs `Mean Val Loss`), `Exp 1` vs `Exp 2` validation comparison, and Final Independent Test ROUGE scores.
