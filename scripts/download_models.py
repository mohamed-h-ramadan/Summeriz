"""Artifact verification and model checkpoint installer for Summeriz.

Usage examples:
  1. Verify installed artifacts locally:
       python scripts/download_models.py --check

  2. Extract from a local `multilingual_seq2seq_artifacts.zip` archive:
       python scripts/download_models.py --from-zip multilingual_seq2seq_artifacts.zip

  3. Download checkpoints from Hugging Face Hub or GitHub Releases base URL:
       python scripts/download_models.py --base-url https://huggingface.co/<user>/<repo>/resolve/main
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_STATIC_ARTIFACTS = [
    "outputs/configs/model_config.json",
    "outputs/configs/preprocessing_config.json",
    "outputs/source/model_architecture.py",
    "outputs/tokenizers/en_spm.model",
    "outputs/tokenizers/ar_spm.model",
]

PRIMARY_CHECKPOINTS = [
    "outputs/models/english/attention_best.pt",
    "outputs/models/arabic/attention_best.pt",
    "outputs/models/egyptian/attention_best.pt",
]

OPTIONAL_CHECKPOINTS = [
    "outputs/models/english/baseline_best.pt",
    "outputs/models/arabic/baseline_best.pt",
    "outputs/models/egyptian/baseline_best.pt",
]


def check_artifacts(include_optional: bool = False) -> tuple[list[str], list[str]]:
    present: list[str] = []
    missing: list[str] = []
    targets = REQUIRED_STATIC_ARTIFACTS + PRIMARY_CHECKPOINTS
    if include_optional:
        targets = targets + OPTIONAL_CHECKPOINTS

    for rel_path in targets:
        full_path = PROJECT_ROOT / rel_path
        if full_path.is_file():
            present.append(rel_path)
        else:
            missing.append(rel_path)
    return present, missing


def extract_from_zip(zip_path: Path) -> None:
    if not zip_path.is_file():
        raise FileNotFoundError(f"Archive not found: {zip_path}")
    print(f"Extracting artifacts from {zip_path} into {PROJECT_ROOT} ...")
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(PROJECT_ROOT)
    print("Extraction complete.")


def download_from_base_url(base_url: str, include_optional: bool = False) -> None:
    clean_base = base_url.rstrip("/")
    targets = PRIMARY_CHECKPOINTS + (OPTIONAL_CHECKPOINTS if include_optional else [])
    for rel_path in targets:
        dest = PROJECT_ROOT / rel_path
        if dest.is_file():
            print(f"[skip] Already exists: {rel_path}")
            continue

        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"{clean_base}/{rel_path}"
        tmp_dest = dest.with_suffix(".pt.part")
        print(f"[download] Fetching {url} -> {rel_path} ...")
        try:
            with urllib.request.urlopen(url, timeout=300) as response, tmp_dest.open("wb") as out_f:
                shutil.copyfileobj(response, out_f)
            tmp_dest.replace(dest)
        except Exception as exc:
            if tmp_dest.exists():
                tmp_dest.unlink()
            raise RuntimeError(f"Failed downloading {url}: {exc}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or install Summeriz model artifacts.")
    parser.add_argument("--check", action="store_true", help="Verify required artifacts and exit.")
    parser.add_argument("--from-zip", type=Path, help="Extract artifacts from local .zip bundle.")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("MODEL_ARTIFACTS_BASE_URL", ""),
        help="Remote base URL hosting `outputs/models/<lang>/<variant>_best.pt`.",
    )
    parser.add_argument(
        "--include-baseline",
        action="store_true",
        help="Also require/download optional baseline_best.pt checkpoints.",
    )
    args = parser.parse_args()

    if args.from_zip:
        extract_from_zip(args.from_zip)
    elif args.base_url:
        download_from_base_url(args.base_url, include_optional=args.include_baseline)

    present, missing = check_artifacts(include_optional=args.include_baseline)
    print(f"\nVerified {len(present)} artifact(s) present.")
    if missing:
        print("Missing required artifact(s):")
        for item in missing:
            print(f"  - {item}")
        return 1

    print("All required Summeriz artifacts are ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
