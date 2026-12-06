"""Evaluate custom Multilingual Seq2Seq models with Beam Search + n-gram blocking + length penalty.

Computes ROUGE-1/2/L, multilingual BERTScore F1, compression ratio, inference latency,
saves attention heatmaps, qualitative predictions, and comparison figures.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("TQDM_DISABLE", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from rouge_score import rouge_scorer

from src.dataset import (
    DEFAULT_MODEL_CONFIG,
    LANG_TOKENS,
    SEQ_LIMITS,
    clean_text,
    load_all_datasets,
    prepare_tokenizers,
)
from src.model import Seq2SeqSummarizer


class UnicodeTokenizer:
    """Unicode-safe tokenizer for ROUGE preserving Arabic & Egyptian letters."""

    def tokenize(self, text: str) -> List[str]:
        return re.findall(r"[\w\u0600-\u06FF]+", text.lower())


def _format_rtl(text: str) -> str:
    """Reshape Arabic text for matplotlib if arabic_reshaper + python-bidi are installed."""
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display

        if re.search(r"[\u0600-\u06FF]", text):
            return get_display(arabic_reshaper.reshape(text))
    except Exception:
        pass
    return text


def save_evaluation_figures(
    eval_results: List[dict],
    attention_samples: Dict[str, dict],
    live_results: Dict[str, dict],
    figures_dir: Path,
) -> None:
    """Generate ROUGE/BERTScore bar charts, Bahdanau attention heatmap, and qualitative summary card."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(eval_results)
    if df.empty:
        return

    lang_order = [l for l in ("english", "arabic", "egyptian") if l in df["language"].unique()]
    exp_order = [e for e in ("baseline", "attention") if e in df["experiment"].unique()]
    colors = {"baseline": "#4C72B0", "attention": "#DD8452"}

    for metric, fname, title, ylabel in [
        ("rouge1", "fig_08_rouge1_comparison.png", "ROUGE-1 F1 Comparison (Beam Search)", "ROUGE-1 (%)"),
        ("rouge2", "fig_09_rouge2_comparison.png", "ROUGE-2 F1 Comparison (Beam Search)", "ROUGE-2 (%)"),
        ("rougeL", "fig_10_rougeL_comparison.png", "ROUGE-L F1 Comparison (Beam Search)", "ROUGE-L (%)"),
        ("bertscore_f1", "fig_11_bertscore_comparison.png", "BERTScore F1 Comparison (Beam Search)", "BERTScore F1 (%)"),
    ]:
        if df[metric].isna().all():
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(lang_order))
        width = 0.35
        for idx, exp in enumerate(exp_order):
            vals = []
            for lang in lang_order:
                sub = df[(df["language"] == lang) & (df["experiment"] == exp)][metric]
                vals.append(float(sub.iloc[0]) if len(sub) > 0 and pd.notna(sub.iloc[0]) else 0.0)
            offset = (idx - (len(exp_order) - 1) / 2.0) * width
            bars = ax.bar(x + offset, vals, width, label=exp.capitalize(), color=colors[exp])
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([l.capitalize() for l in lang_order])
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures_dir / fname, dpi=150, bbox_inches="tight")
        plt.close(fig)

    # Bahdanau Attention Heatmap
    sample_lang = next((l for l in ("egyptian", "arabic", "english") if l in attention_samples), None)
    if sample_lang:
        sample = attention_samples[sample_lang]
        weights = np.array(sample["weights"], dtype=float)
        if weights.size > 0:
            src_labels = [_format_rtl(p.replace("▁", " ").strip()) for p in sample["src_pieces"]]
            gen_labels = [_format_rtl(p.replace("▁", " ").strip()) for p in sample["gen_pieces"]]
            fig, ax = plt.subplots(figsize=(12, 6))
            im = ax.imshow(weights, aspect="auto", cmap="viridis")
            ax.set_xticks(range(len(src_labels)))
            ax.set_xticklabels(src_labels, rotation=60, ha="right", fontsize=8)
            ax.set_yticks(range(len(gen_labels)))
            ax.set_yticklabels(gen_labels, fontsize=9)
            ax.set_title(
                f"Figure 14: Bahdanau Attention Heatmap ({sample_lang.capitalize()}, Beam Search)",
                fontweight="bold",
            )
            ax.set_xlabel("Source Subword Tokens")
            ax.set_ylabel("Generated Subword Tokens")
            fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
            fig.tight_layout()
            fig.savefig(figures_dir / "fig_14_bahdanau_attention_heatmap.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

    # Qualitative Predictions Card
    if live_results:
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.axis("off")
        y = 0.95
        ax.text(
            0.5,
            y,
            "Figure 15: Qualitative Beam Search Summaries (English, Arabic MSA, Egyptian)",
            ha="center",
            va="top",
            fontsize=13,
            fontweight="bold",
        )
        y -= 0.08
        for lang in ("english", "arabic", "egyptian"):
            if lang not in live_results:
                continue
            item = live_results[lang]
            ax.text(0.02, y, f"[{lang.upper()}]", fontsize=11, fontweight="bold", va="top")
            y -= 0.04
            src_disp = _format_rtl(item["input"][:160] + ("..." if len(item["input"]) > 160 else ""))
            sum_disp = _format_rtl(item["beam_summary"])
            ax.text(0.04, y, f"Input: {src_disp}", fontsize=9, va="top", color="#444444")
            y -= 0.06
            ax.text(0.04, y, f"Beam Summary: {sum_disp}", fontsize=10, va="top", color="#1a5276")
            y -= 0.12
        fig.tight_layout()
        fig.savefig(figures_dir / "fig_15_qualitative_predictions.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def run_live_inference_benchmark(
    output_dir: Path,
    tokenizers: dict,
    device: torch.device,
    beam_size: int,
    no_repeat_ngram_size: int,
    length_penalty: float,
) -> Dict[str, dict]:
    """Run Beam Search on the 3 golden prompts from live_inference_test.json for qualitative comparison."""
    golden_path = PROJECT_ROOT / "outputs" / "predictions" / "live_inference_test.json"
    if not golden_path.is_file():
        return {}

    golden_data = json.loads(golden_path.read_text(encoding="utf-8"))
    results: Dict[str, dict] = {}

    for lang in ("english", "arabic", "egyptian"):
        ckpt_path = output_dir / "models" / lang / "attention_best.pt"
        if not ckpt_path.is_file() or lang not in golden_data:
            continue

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = Seq2SeqSummarizer(**ckpt["model_config"], use_attention=True).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        sp = tokenizers[lang]
        lang_tok_id = int(sp.piece_to_id(LANG_TOKENS[lang]))
        max_src = int(ckpt.get("seq_limits", SEQ_LIMITS[lang])["max_src_len"])
        max_tgt = int(ckpt.get("seq_limits", SEQ_LIMITS[lang])["max_tgt_len"])

        raw_input = golden_data[lang]["input"]
        cleaned = clean_text(raw_input)
        src_ids = [lang_tok_id] + sp.encode(cleaned, out_type=int)[: max_src - 2] + [3]
        src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)
        src_lens = torch.tensor([len(src_ids)], dtype=torch.long, device=device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen_ids, _ = model.beam_search_generate(
            src_tensor,
            src_lens,
            max_len=max_tgt,
            beam_size=beam_size,
            no_repeat_ngram_size=no_repeat_ngram_size,
            length_penalty=length_penalty,
            blocked_token_ids=[lang_tok_id],
            return_attention=False,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        beam_summary = sp.decode(gen_ids).strip()
        results[lang] = {
            "checkpoint": str(ckpt_path),
            "input": raw_input,
            "previous_anti_repetition_summary": golden_data[lang].get("anti_repetition_summary", ""),
            "beam_summary": beam_summary,
            "beam_ms": elapsed_ms,
            "beam_config": {
                "beam_size": beam_size,
                "no_repeat_ngram_size": no_repeat_ngram_size,
                "length_penalty": length_penalty,
            },
        }
        print(f"[LIVE | {lang.upper()}] ({elapsed_ms} ms) -> {beam_summary}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_path = output_dir / "predictions" / "live_inference_beam_test.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Summeriz Seq2Seq models with Beam Search.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Artifacts directory.")
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["english", "arabic", "egyptian"],
        choices=["english", "arabic", "egyptian"],
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["baseline", "attention"],
        choices=["baseline", "attention"],
    )
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=3)
    parser.add_argument("--length-penalty", type=float, default=0.8)
    parser.add_argument("--eval-cap-en", type=int, default=300)
    parser.add_argument("--eval-cap-ar", type=int, default=300)
    parser.add_argument("--eval-cap-eg", type=int, default=370)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-bertscore", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    (output_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (output_dir / "predictions").mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[EVAL] Device={device} | beam_size={args.beam_size} | "
        f"no_repeat_ngram={args.no_repeat_ngram_size} | alpha={args.length_penalty}",
        flush=True,
    )

    clean_data = load_all_datasets(seed=args.seed, languages=args.languages)
    tokenizers = prepare_tokenizers(
        clean_data=clean_data,
        output_tokenizers_dir=output_dir / "tokenizers",
        repo_tokenizers_dir=PROJECT_ROOT / "outputs" / "tokenizers",
        vocab_size=int(DEFAULT_MODEL_CONFIG["vocab_size"]),
        force_retrain=False,
    )

    rouge_en = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge_ar = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], tokenizer=UnicodeTokenizer())

    bert_score_fn = None
    if not args.skip_bertscore:
        try:
            from bert_score import score as bert_score_fn
        except ImportError:
            print("[WARN] bert_score not installed; BERTScore will be skipped.", flush=True)

    eval_caps = {
        "english": args.eval_cap_en,
        "arabic": args.eval_cap_ar,
        "egyptian": args.eval_cap_eg,
    }
    eval_results: List[dict] = []
    attention_samples: Dict[str, dict] = {}

    for lang in args.languages:
        sp = tokenizers[lang]
        lang_tok_id = int(sp.piece_to_id(LANG_TOKENS[lang]))
        max_src = SEQ_LIMITS[lang]["max_src_len"]
        max_tgt = SEQ_LIMITS[lang]["max_tgt_len"]
        scorer = rouge_en if lang == "english" else rouge_ar

        test_pairs = clean_data[lang]["test"]
        rng = np.random.RandomState(args.seed)
        if len(test_pairs) > eval_caps[lang]:
            idx = rng.choice(len(test_pairs), size=eval_caps[lang], replace=False)
            eval_pairs = [test_pairs[i] for i in idx]
        else:
            eval_pairs = test_pairs

        lang_preds_store: Dict[str, list] = {
            "sources": [p[0] for p in eval_pairs],
            "references": [p[1] for p in eval_pairs],
            "baseline": [],
            "attention": [],
        }

        for exp_name in args.variants:
            use_attn = exp_name == "attention"
            ckpt_path = output_dir / "models" / lang / f"{exp_name}_best.pt"
            if not ckpt_path.is_file():
                print(f"[SKIP] Missing checkpoint: {ckpt_path}", flush=True)
                continue

            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model = Seq2SeqSummarizer(**ckpt["model_config"], use_attention=use_attn).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()

            model_size_mb = os.path.getsize(ckpt_path) / (1024**2)
            n_params = sum(p.numel() for p in model.parameters())

            preds: List[str] = []
            comp_ratios: List[float] = []
            gen_word_lens: List[int] = []
            latencies_ms: List[float] = []
            r1_list, r2_list, rl_list = [], [], []

            for i, (src_txt, ref_txt) in enumerate(eval_pairs):
                src_ids = [lang_tok_id] + sp.encode(src_txt, out_type=int)[: max_src - 2] + [3]
                src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)
                src_lens = torch.tensor([len(src_ids)], dtype=torch.long, device=device)

                want_attn = use_attn and i == 0
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                gen_ids, attn_w = model.beam_search_generate(
                    src_tensor,
                    src_lens,
                    max_len=max_tgt,
                    beam_size=args.beam_size,
                    no_repeat_ngram_size=args.no_repeat_ngram_size,
                    length_penalty=args.length_penalty,
                    blocked_token_ids=[lang_tok_id],
                    return_attention=want_attn,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                pred_txt = sp.decode(gen_ids).strip()
                preds.append(pred_txt)

                if want_attn and attn_w is not None:
                    src_pieces = [sp.id_to_piece(x) for x in src_ids]
                    gen_pieces = [sp.id_to_piece(x) for x in gen_ids]
                    w_mat = attn_w[: len(gen_pieces), : len(src_pieces)].numpy().tolist()
                    attention_samples[lang] = {
                        "src_pieces": src_pieces[:40],
                        "gen_pieces": gen_pieces[:25],
                        "weights": [row[:40] for row in w_mat[:25]],
                    }

                scores = scorer.score(ref_txt, pred_txt)
                r1_list.append(scores["rouge1"].fmeasure)
                r2_list.append(scores["rouge2"].fmeasure)
                rl_list.append(scores["rougeL"].fmeasure)

                src_w = max(1, len(src_txt.split()))
                gen_w = len(pred_txt.split())
                gen_word_lens.append(gen_w)
                comp_ratios.append(gen_w / src_w)

            lang_preds_store[exp_name] = preds

            bert_f1: Optional[float] = None
            if bert_score_fn is not None:
                try:
                    _, _, f1_tensor = bert_score_fn(
                        preds,
                        lang_preds_store["references"],
                        model_type="bert-base-multilingual-cased",
                        device=str(device),
                        batch_size=32,
                        verbose=False,
                    )
                    bert_f1 = round(float(f1_tensor.mean().item()) * 100, 2)
                except Exception as exc:
                    print(f"  [WARN] BERTScore failed for {lang}_{exp_name}: {exc}", flush=True)

            res = {
                "language": lang,
                "experiment": exp_name,
                "decoding": f"beam(k={args.beam_size},ngram={args.no_repeat_ngram_size},alpha={args.length_penalty})",
                "n_eval": len(eval_pairs),
                "rouge1": round(float(np.mean(r1_list)) * 100, 2),
                "rouge2": round(float(np.mean(r2_list)) * 100, 2),
                "rougeL": round(float(np.mean(rl_list)) * 100, 2),
                "bertscore_f1": bert_f1,
                "compression_ratio": round(float(np.mean(comp_ratios)), 4),
                "avg_gen_words": round(float(np.mean(gen_word_lens)), 2),
                "avg_inference_ms": round(float(np.mean(latencies_ms)), 2),
                "model_size_mb": round(model_size_mb, 2),
                "params": n_params,
            }
            eval_results.append(res)
            print(
                f"[{lang.upper():8s} | {exp_name:9s}] R1={res['rouge1']:5.2f} | R2={res['rouge2']:5.2f} | "
                f"RL={res['rougeL']:5.2f} | BERT-F1={res['bertscore_f1']} | "
                f"Words={res['avg_gen_words']:5.2f} | ms={res['avg_inference_ms']:6.2f}",
                flush=True,
            )

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        pred_file = output_dir / "predictions" / f"{lang}_predictions.json"
        with pred_file.open("w", encoding="utf-8") as fh:
            json.dump(lang_preds_store, fh, indent=2, ensure_ascii=False)

    # Save metrics & attention samples
    with (output_dir / "metrics" / "evaluation_results.json").open("w", encoding="utf-8") as fh:
        json.dump(eval_results, fh, indent=2, ensure_ascii=False)
    pd.DataFrame(eval_results).to_csv(output_dir / "metrics" / "evaluation_results.csv", index=False)

    with (output_dir / "metrics" / "attention_samples.json").open("w", encoding="utf-8") as fh:
        json.dump(attention_samples, fh, indent=2, ensure_ascii=False)

    live_results = run_live_inference_benchmark(
        output_dir=output_dir,
        tokenizers=tokenizers,
        device=device,
        beam_size=args.beam_size,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        length_penalty=args.length_penalty,
    )

    save_evaluation_figures(
        eval_results=eval_results,
        attention_samples=attention_samples,
        live_results=live_results,
        figures_dir=output_dir / "figures",
    )
    print("[OK] Evaluation, live beam benchmark, and figures completed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
