"""Train custom Multilingual Seq2Seq models (BiLSTM Baseline & BiLSTM + Bahdanau Attention).

Improvements over Phase 1 baseline:
  - CrossEntropyLoss with label_smoothing=0.1
  - 12 epochs for English, Arabic (MSA), and Egyptian Arabic (early_stopping_patience=3)
  - Slower scheduled Teacher Forcing decay (tf_start=0.8 -> tf_end=0.4)
  - Mixed precision (AMP) and optimized DataLoader (num_workers=2, pin_memory=True)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("TQDM_DISABLE", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import (
    DEFAULT_MODEL_CONFIG,
    LANG_TOKENS,
    SEQ_LIMITS,
    SummarizationDataset,
    collate_fn,
    load_all_datasets,
    prepare_tokenizers,
)
from src.model import Seq2SeqSummarizer


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_output_dirs(output_dir: Path) -> None:
    subdirs = [
        "models/english",
        "models/arabic",
        "models/egyptian",
        "tokenizers",
        "checkpoints",
        "configs",
        "metrics",
        "predictions",
        "figures",
        "logs",
        "source",
    ]
    for sub in subdirs:
        (output_dir / sub).mkdir(parents=True, exist_ok=True)


def save_training_curves(training_history: Dict[str, List[dict]], figures_dir: Path) -> None:
    """Save training loss, validation loss, and learning rate curves."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    langs = ["english", "arabic", "egyptian"]
    labels = ["English", "Arabic (MSA)", "Egyptian Arabic"]
    colors = {"baseline": "#4C72B0", "attention": "#DD8452"}

    for metric, fname, title, ylabel in [
        ("train_loss", "fig_05_training_loss.png", "Training Loss Curves", "Cross-Entropy Loss (Label Smoothed)"),
        ("val_loss", "fig_06_validation_loss.png", "Validation Loss Curves", "Validation Loss"),
        ("lr", "fig_07_learning_rate.png", "Learning Rate Schedule", "Learning Rate"),
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=False)
        for ax, lang, label in zip(axes, langs, labels):
            plotted = False
            for exp in ("baseline", "attention"):
                key = f"{lang}_{exp}"
                hist = training_history.get(key)
                if not hist:
                    continue
                epochs = [row["epoch"] for row in hist]
                vals = [row[metric] for row in hist]
                ax.plot(epochs, vals, marker="o", label=exp.capitalize(), color=colors[exp], linewidth=2)
                plotted = True
            ax.set_title(label, fontsize=11, fontweight="bold")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
            if plotted:
                ax.legend()
        fig.suptitle(title, fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(figures_dir / fname, dpi=150, bbox_inches="tight")
        plt.close(fig)


def train_experiment(
    lang: str,
    exp_name: str,
    use_attention: bool,
    clean_data: dict,
    tokenizers: dict,
    train_config: dict,
    model_config: dict,
    output_dir: Path,
    device: torch.device,
    training_history: Dict[str, List[dict]],
    init_ckpt_path: Optional[Path] = None,
    num_workers: int = 2,
) -> Path:
    set_seed(train_config["seed"])
    cfg = train_config[lang]
    epochs = int(cfg["epochs"])
    batch_size = int(cfg["batch_size"])
    lr = float(cfg["lr"])
    use_amp = bool(train_config["mixed_precision"] and device.type == "cuda")

    sp = tokenizers[lang]
    max_src = SEQ_LIMITS[lang]["max_src_len"]
    max_tgt = SEQ_LIMITS[lang]["max_tgt_len"]

    train_ds = SummarizationDataset(clean_data[lang]["train"], sp, lang, max_src, max_tgt)
    val_ds = SummarizationDataset(clean_data[lang]["val"], sp, lang, max_src, max_tgt)

    pin_mem = device.type == "cuda"
    persistent = num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=persistent,
    )

    model = Seq2SeqSummarizer(**model_config, use_attention=use_attention).to(device)
    if init_ckpt_path is not None and init_ckpt_path.is_file():
        ckpt = torch.load(init_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"  [Transfer] Loaded initial weights from {init_ckpt_path}", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=float(train_config["weight_decay"])
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )
    criterion = nn.CrossEntropyLoss(
        ignore_index=int(model_config["pad_id"]),
        label_smoothing=float(train_config["label_smoothing"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    no_improve = 0
    history: List[dict] = []

    best_path = output_dir / "models" / lang / f"{exp_name}_best.pt"
    last_path = output_dir / "checkpoints" / f"{lang}_{exp_name}_last.pt"
    history_path = output_dir / "logs" / "training_history.json"

    print("=" * 90, flush=True)
    print(
        f"TRAINING: {lang.upper()} | {exp_name.upper()} (use_attention={use_attention}) | "
        f"epochs={epochs} | bs={batch_size} | lr={lr} | label_smoothing={train_config['label_smoothing']} | "
        f"tf={train_config['tf_start']}->{train_config['tf_end']}",
        flush=True,
    )
    print("=" * 90, flush=True)

    tf_start = float(train_config["tf_start"])
    tf_end = float(train_config["tf_end"])
    vocab_size = int(model_config["vocab_size"])
    grad_clip = float(train_config["grad_clip"])
    patience = int(train_config["early_stopping_patience"])

    for epoch in range(1, epochs + 1):
        tf_ratio = tf_start - (tf_start - tf_end) * ((epoch - 1) / max(1, epochs - 1))

        # --- Train ---
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        train_loss_sum = 0.0

        for src, src_lens, tgt in train_loader:
            src = src.to(device, non_blocking=pin_mem)
            src_lens = src_lens.to(device, non_blocking=pin_mem)
            tgt = tgt.to(device, non_blocking=pin_mem)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(src, src_lens, tgt, teacher_forcing_ratio=tf_ratio)
                loss = criterion(logits.reshape(-1, vocab_size), tgt[:, 1:].reshape(-1))

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            train_loss_sum += float(loss.item())

        train_time = time.time() - t0
        train_loss = train_loss_sum / max(1, len(train_loader))
        peak_vram_gb = (
            torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
        )

        # --- Validate ---
        model.eval()
        v0 = time.time()
        val_loss_sum = 0.0
        with torch.inference_mode():
            for src, src_lens, tgt in val_loader:
                src = src.to(device, non_blocking=pin_mem)
                src_lens = src_lens.to(device, non_blocking=pin_mem)
                tgt = tgt.to(device, non_blocking=pin_mem)
                with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                    logits = model(src, src_lens, tgt, teacher_forcing_ratio=0.0)
                    loss = criterion(logits.reshape(-1, vocab_size), tgt[:, 1:].reshape(-1))
                val_loss_sum += float(loss.item())

        val_time = time.time() - v0
        val_loss = val_loss_sum / max(1, len(val_loader))
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step(val_loss)

        epoch_log = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "lr": current_lr,
            "tf_ratio": round(tf_ratio, 3),
            "train_time_s": round(train_time, 1),
            "val_time_s": round(val_time, 1),
            "peak_vram_gb": round(peak_vram_gb, 2),
        }
        history.append(epoch_log)

        saved_flag = ""
        ckpt_payload = {
            "lang": lang,
            "exp_name": exp_name,
            "use_attention": use_attention,
            "epoch": epoch,
            "best_val_loss": min(best_val_loss, val_loss),
            "model_config": model_config,
            "seq_limits": SEQ_LIMITS[lang],
            "seed": train_config["seed"],
            "model_state_dict": model.state_dict(),
        }
        torch.save(ckpt_payload, last_path)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve = 0
            torch.save(ckpt_payload, best_path)
            saved_flag = " [BEST SAVED]"
        else:
            no_improve += 1

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"lr={current_lr:.1e} | tf={tf_ratio:.2f} | t_train={train_time:.1f}s | t_val={val_time:.1f}s | "
            f"vram={peak_vram_gb:.2f}GB{saved_flag}",
            flush=True,
        )

        if no_improve >= patience:
            print(f"  [Early Stopping] No improvement for {no_improve} consecutive epochs.", flush=True)
            break

    training_history[f"{lang}_{exp_name}"] = history
    with history_path.open("w", encoding="utf-8") as fh:
        json.dump(training_history, fh, indent=2)

    del model, optimizer, scheduler, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[DONE] Best val_loss for {lang}_{exp_name}: {best_val_loss:.4f} -> {best_path}\n", flush=True)
    return best_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Summeriz custom Seq2Seq models.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Artifacts output directory.")
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["arabic", "egyptian", "english"],
        choices=["english", "arabic", "egyptian"],
        help="Languages to train (arabic runs before egyptian for transfer learning).",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["baseline", "attention"],
        choices=["baseline", "attention"],
        help="Model variants to train.",
    )
    parser.add_argument("--epochs-en", type=int, default=12)
    parser.add_argument("--epochs-ar", type=int, default=12)
    parser.add_argument("--epochs-eg", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--tf-start", type=float, default=0.8)
    parser.add_argument("--tf-end", type=float, default=0.4)
    parser.add_argument("--en-train-cap", type=int, default=40000)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-retrain-spm", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    ensure_output_dirs(output_dir)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ENV] Device: {device} | PyTorch: {torch.__version__} | Output dir: {output_dir}", flush=True)
    if device.type == "cuda":
        print(f"[ENV] GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # Ensure Arabic runs before Egyptian if both are selected
    ordered_langs: List[str] = []
    if "arabic" in args.languages:
        ordered_langs.append("arabic")
    if "egyptian" in args.languages:
        ordered_langs.append("egyptian")
    if "english" in args.languages:
        ordered_langs.append("english")

    print(f"[DATA] Loading & cleaning datasets for: {ordered_langs} ...", flush=True)
    clean_data = load_all_datasets(
        seed=args.seed,
        en_train_cap=args.en_train_cap,
        languages=ordered_langs,
    )
    for lang, splits in clean_data.items():
        print(
            f"  {lang:8s} -> train: {len(splits['train']):,} | "
            f"val: {len(splits['val']):,} | test: {len(splits['test']):,}",
            flush=True,
        )

    tokenizers = prepare_tokenizers(
        clean_data=clean_data,
        output_tokenizers_dir=output_dir / "tokenizers",
        repo_tokenizers_dir=PROJECT_ROOT / "outputs" / "tokenizers",
        vocab_size=int(DEFAULT_MODEL_CONFIG["vocab_size"]),
        force_retrain=args.force_retrain_spm,
    )

    # Copy architecture source & save configs
    arch_src = PROJECT_ROOT / "outputs" / "source" / "model_architecture.py"
    arch_dst = output_dir / "source" / "model_architecture.py"
    if arch_src.is_file() and arch_src.resolve() != arch_dst.resolve():
        shutil.copy2(arch_src, arch_dst)

    model_config = dict(DEFAULT_MODEL_CONFIG)
    with (output_dir / "configs" / "model_config.json").open("w", encoding="utf-8") as fh:
        json.dump(model_config, fh, indent=2)

    preprocessing_config = {
        "seed": args.seed,
        "en_train_cap": args.en_train_cap,
        "vocab_size": model_config["vocab_size"],
        "special_tokens": {"PAD": 0, "UNK": 1, "BOS": 2, "EOS": 3},
        "language_tokens": LANG_TOKENS,
        "normalization": "NFC + HTML unescape/strip + zero-width removal (no aggressive Arabic char folding)",
        "seq_limits": SEQ_LIMITS,
        "tokenizers": {
            "english": "outputs/tokenizers/en_spm.model",
            "arabic": "outputs/tokenizers/ar_spm.model",
            "egyptian": "outputs/tokenizers/ar_spm.model",
        },
    }
    with (output_dir / "configs" / "preprocessing_config.json").open("w", encoding="utf-8") as fh:
        json.dump(preprocessing_config, fh, indent=2, ensure_ascii=False)

    train_config = {
        "seed": args.seed,
        "optimizer": "AdamW",
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "label_smoothing": args.label_smoothing,
        "mixed_precision": True,
        "early_stopping_patience": args.patience,
        "lr_scheduler": "ReduceLROnPlateau(factor=0.5, patience=1)",
        "tf_start": args.tf_start,
        "tf_end": args.tf_end,
        "english": {"epochs": args.epochs_en, "batch_size": 64, "lr": 1e-3},
        "arabic": {"epochs": args.epochs_ar, "batch_size": 64, "lr": 1e-3},
        "egyptian": {"epochs": args.epochs_eg, "batch_size": 32, "lr": 3e-4, "init_from": "arabic"},
    }
    with (output_dir / "configs" / "training_config.json").open("w", encoding="utf-8") as fh:
        json.dump(train_config, fh, indent=2)

    dataset_stats = {}
    for lang, splits in clean_data.items():
        src_word_lens = [len(x[0].split()) for x in splits["train"]]
        tgt_word_lens = [len(x[1].split()) for x in splits["train"]]
        dataset_stats[lang] = {
            "counts": {k: len(v) for k, v in splits.items()},
            "train_src_word_mean": float(np.mean(src_word_lens)),
            "train_src_word_p95": float(np.percentile(src_word_lens, 95)),
            "train_tgt_word_mean": float(np.mean(tgt_word_lens)),
            "train_tgt_word_p95": float(np.percentile(tgt_word_lens, 95)),
        }
    with (output_dir / "metrics" / "dataset_stats.json").open("w", encoding="utf-8") as fh:
        json.dump(dataset_stats, fh, indent=2, ensure_ascii=False)

    training_history: Dict[str, List[dict]] = {}
    saved_ckpts: Dict[tuple[str, str], Path] = {}

    for lang in ordered_langs:
        for exp_name in args.variants:
            use_attention = exp_name == "attention"
            init_ckpt: Optional[Path] = None
            if lang == "egyptian":
                init_ckpt = saved_ckpts.get(("arabic", exp_name))
                if init_ckpt is None:
                    candidate = output_dir / "models" / "arabic" / f"{exp_name}_best.pt"
                    if candidate.is_file():
                        init_ckpt = candidate

            best_ckpt = train_experiment(
                lang=lang,
                exp_name=exp_name,
                use_attention=use_attention,
                clean_data=clean_data,
                tokenizers=tokenizers,
                train_config=train_config,
                model_config=model_config,
                output_dir=output_dir,
                device=device,
                training_history=training_history,
                init_ckpt_path=init_ckpt,
                num_workers=args.num_workers,
            )
            saved_ckpts[(lang, exp_name)] = best_ckpt

    save_training_curves(training_history, output_dir / "figures")
    print("[OK] All training runs and training curve figures completed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
