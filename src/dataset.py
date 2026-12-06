"""Dataset loading, conservative multilingual preprocessing, SentencePiece, and PyTorch Dataset."""

from __future__ import annotations

import html
import os
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
from torch.utils.data import Dataset

LANG_TOKENS: Dict[str, str] = {
    "english": "<SUM_EN>",
    "arabic": "<SUM_AR>",
    "egyptian": "<SUM_EG>",
}

SEQ_LIMITS: Dict[str, Dict[str, int]] = {
    "english": {"max_src_len": 400, "max_tgt_len": 64},
    "arabic": {"max_src_len": 400, "max_tgt_len": 64},
    "egyptian": {"max_src_len": 128, "max_tgt_len": 48},
}

DEFAULT_MODEL_CONFIG: Dict[str, int | float] = {
    "vocab_size": 16000,
    "emb_dim": 256,
    "hidden_dim": 512,
    "attn_dim": 256,
    "num_layers": 2,
    "dropout": 0.3,
    "pad_id": 0,
    "bos_id": 2,
    "eos_id": 3,
}

HTML_TAG_RE = re.compile(r"<[^>]+>")
MULTI_SPACE_RE = re.compile(r"\s+")
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u200e\u200f\ufeff\u00ad\u2060]")


def clean_text(text: Optional[str]) -> str:
    """Conservative language-aware normalization preserving Arabic/Egyptian orthography."""
    if text is None:
        return ""
    cleaned = html.unescape(str(text))
    cleaned = HTML_TAG_RE.sub(" ", cleaned)
    cleaned = unicodedata.normalize("NFC", cleaned)
    cleaned = ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def extract_clean_pairs(
    ds_split,
    text_col: str,
    sum_col: str,
    deduplicate: bool = False,
    exclude_texts: Optional[set[str]] = None,
) -> List[Tuple[str, str]]:
    """Extract cleaned (source, summary) pairs with optional deduplication and leakage exclusion."""
    pairs: List[Tuple[str, str]] = []
    seen: set[str] = set()
    excluded = exclude_texts or set()
    for row in ds_split:
        src = clean_text(row[text_col])
        tgt = clean_text(row[sum_col])
        if not src or not tgt:
            continue
        if src in excluded:
            continue
        if deduplicate:
            if src in seen:
                continue
            seen.add(src)
        pairs.append((src, tgt))
    return pairs


def load_xlsum_parquet(lang: str):
    """Load XL-Sum Parquet splits from Hugging Face Hub without deprecated dataset scripts."""
    from datasets import load_dataset
    from datasets.utils.logging import disable_progress_bar

    disable_progress_bar()
    base = f"hf://datasets/csebuetnlp/xlsum@refs/convert/parquet/{lang}"
    data_files = {
        "train": f"{base}/train/*.parquet",
        "validation": f"{base}/validation/*.parquet",
        "test": f"{base}/test/*.parquet",
    }
    return load_dataset("parquet", data_files=data_files)


def load_all_datasets(
    seed: int = 42,
    en_train_cap: int = 40000,
    languages: Sequence[str] = ("english", "arabic", "egyptian"),
) -> Dict[str, Dict[str, List[Tuple[str, str]]]]:
    """Load and clean train/val/test splits with zero train-eval leakage."""
    from datasets import load_dataset
    from datasets.utils.logging import disable_progress_bar

    disable_progress_bar()
    rng = np.random.RandomState(seed)
    clean_data: Dict[str, Dict[str, List[Tuple[str, str]]]] = {}

    if "english" in languages:
        ds_en = load_xlsum_parquet("english")
        en_val = extract_clean_pairs(ds_en["validation"], "text", "summary")
        en_test = extract_clean_pairs(ds_en["test"], "text", "summary")
        en_eval_texts = {x[0] for x in en_val} | {x[0] for x in en_test}
        en_train_all = extract_clean_pairs(
            ds_en["train"], "text", "summary", deduplicate=True, exclude_texts=en_eval_texts
        )
        if en_train_cap and len(en_train_all) > en_train_cap:
            idx = rng.choice(len(en_train_all), size=en_train_cap, replace=False)
            en_train = [en_train_all[i] for i in idx]
        else:
            en_train = en_train_all
        clean_data["english"] = {"train": en_train, "val": en_val, "test": en_test}

    if "arabic" in languages:
        ds_ar = load_xlsum_parquet("arabic")
        ar_val = extract_clean_pairs(ds_ar["validation"], "text", "summary")
        ar_test = extract_clean_pairs(ds_ar["test"], "text", "summary")
        ar_eval_texts = {x[0] for x in ar_val} | {x[0] for x in ar_test}
        ar_train = extract_clean_pairs(
            ds_ar["train"], "text", "summary", deduplicate=True, exclude_texts=ar_eval_texts
        )
        clean_data["arabic"] = {"train": ar_train, "val": ar_val, "test": ar_test}

    if "egyptian" in languages:
        ds_eg = load_dataset(
            "Omar-youssef/Egyptian-text-summarization", verification_mode="no_checks"
        )
        eg_all = extract_clean_pairs(ds_eg["train"], "text", "summarized_text", deduplicate=True)
        eg_idx = rng.permutation(len(eg_all))
        n_eg = len(eg_all)
        n_train_eg = int(0.8 * n_eg)
        n_val_eg = int(0.1 * n_eg)
        clean_data["egyptian"] = {
            "train": [eg_all[i] for i in eg_idx[:n_train_eg]],
            "val": [eg_all[i] for i in eg_idx[n_train_eg : n_train_eg + n_val_eg]],
            "test": [eg_all[i] for i in eg_idx[n_train_eg + n_val_eg :]],
        }

    return clean_data


def train_spm(
    corpus_lines: Sequence[str],
    model_prefix: Path,
    vocab_size: int,
    user_symbols: Sequence[str],
) -> spm.SentencePieceProcessor:
    """Train a SentencePiece BPE tokenizer with identity normalization."""
    model_prefix.parent.mkdir(parents=True, exist_ok=True)
    tmp_txt = Path(f"{model_prefix}_corpus.txt")
    with tmp_txt.open("w", encoding="utf-8") as fh:
        for line in corpus_lines:
            fh.write(line + "\n")

    try:
        spm.SentencePieceTrainer.train(
            input=str(tmp_txt),
            model_prefix=str(model_prefix),
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=0.9995,
            pad_id=0,
            pad_piece="<PAD>",
            unk_id=1,
            unk_piece="<UNK>",
            bos_id=2,
            bos_piece="<BOS>",
            eos_id=3,
            eos_piece="<EOS>",
            user_defined_symbols=",".join(user_symbols),
            normalization_rule_name="identity",
            shuffle_input_sentence=True,
        )
    finally:
        if tmp_txt.exists():
            tmp_txt.unlink()

    sp = spm.SentencePieceProcessor()
    sp.load(f"{model_prefix}.model")
    return sp


def prepare_tokenizers(
    clean_data: Dict[str, Dict[str, List[Tuple[str, str]]]],
    output_tokenizers_dir: Path,
    repo_tokenizers_dir: Optional[Path] = None,
    vocab_size: int = 16000,
    force_retrain: bool = False,
) -> Dict[str, spm.SentencePieceProcessor]:
    """Load existing SentencePiece models (copying from repo if available) or train from scratch."""
    output_tokenizers_dir.mkdir(parents=True, exist_ok=True)

    # Reuse tracked repo tokenizers if present and not forcing retrain
    if not force_retrain and repo_tokenizers_dir is not None and repo_tokenizers_dir.is_dir():
        for fname in ("en_spm.model", "en_spm.vocab", "ar_spm.model", "ar_spm.vocab"):
            src_f = repo_tokenizers_dir / fname
            dst_f = output_tokenizers_dir / fname
            if src_f.is_file() and not dst_f.is_file():
                shutil.copy2(src_f, dst_f)

    tokenizers: Dict[str, spm.SentencePieceProcessor] = {}

    en_model_path = output_tokenizers_dir / "en_spm.model"
    if en_model_path.is_file() and not force_retrain:
        sp_en = spm.SentencePieceProcessor()
        sp_en.load(str(en_model_path))
    else:
        en_corpus = [s for pair in clean_data["english"]["train"] for s in pair]
        sp_en = train_spm(en_corpus, output_tokenizers_dir / "en_spm", vocab_size, ["<SUM_EN>"])
    tokenizers["english"] = sp_en

    ar_model_path = output_tokenizers_dir / "ar_spm.model"
    if ar_model_path.is_file() and not force_retrain:
        sp_ar = spm.SentencePieceProcessor()
        sp_ar.load(str(ar_model_path))
    else:
        ar_pairs = clean_data.get("arabic", {}).get("train", []) + clean_data.get(
            "egyptian", {}
        ).get("train", [])
        ar_corpus = [s for pair in ar_pairs for s in pair]
        sp_ar = train_spm(
            ar_corpus, output_tokenizers_dir / "ar_spm", vocab_size, ["<SUM_AR>", "<SUM_EG>"]
        )
    tokenizers["arabic"] = sp_ar
    tokenizers["egyptian"] = sp_ar
    return tokenizers


class SummarizationDataset(Dataset):
    """PyTorch Dataset encoding source and target sequences with language control tokens."""

    def __init__(
        self,
        pairs: Sequence[Tuple[str, str]],
        sp: spm.SentencePieceProcessor,
        lang: str,
        max_src_len: int,
        max_tgt_len: int,
        bos_id: int = 2,
        eos_id: int = 3,
    ) -> None:
        self.pairs = list(pairs)
        self.sp = sp
        self.lang_tok_id = int(sp.piece_to_id(LANG_TOKENS[lang]))
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        src_txt, tgt_txt = self.pairs[idx]
        src_ids = (
            [self.lang_tok_id]
            + self.sp.encode(src_txt, out_type=int)[: self.max_src_len - 2]
            + [self.eos_id]
        )
        tgt_ids = (
            [self.bos_id]
            + self.sp.encode(tgt_txt, out_type=int)[: self.max_tgt_len - 2]
            + [self.eos_id]
        )
        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(tgt_ids, dtype=torch.long)


def collate_fn(
    batch: Sequence[Tuple[torch.Tensor, torch.Tensor]], pad_id: int = 0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dynamic-padding collate function returning (src_padded, src_lens, tgt_padded)."""
    src_list, tgt_list = zip(*batch)
    src_lens = torch.tensor([len(s) for s in src_list], dtype=torch.long)
    src_padded = nn.utils.rnn.pad_sequence(src_list, batch_first=True, padding_value=pad_id)
    tgt_padded = nn.utils.rnn.pad_sequence(tgt_list, batch_first=True, padding_value=pad_id)
    return src_padded, src_lens, tgt_padded
