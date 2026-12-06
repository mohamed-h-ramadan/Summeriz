"""Custom Multilingual Seq2Seq Summarization Architecture (BiLSTM + Bahdanau Attention).

Preserves exact layer/parameter naming with `outputs/source/model_architecture.py` so
trained checkpoints load directly into the FastAPI backend with `strict=True`, while
adding Beam Search decoding with n-gram blocking and length penalty.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class BiLSTMEncoder(nn.Module):
    """Bidirectional LSTM Encoder with packed sequences and learned state bridge."""

    def __init__(
        self,
        vocab_size: int,
        emb_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            emb_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # Bridge: project concatenated [fwd; bwd] (2*H) -> decoder (H)
        self.bridge_h = nn.Linear(hidden_dim * 2, hidden_dim)
        self.bridge_c = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(
        self, src: torch.Tensor, src_lens: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # src: [B, T_src]
        embedded = self.dropout(self.embedding(src))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, src_lens.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, (h_n, c_n) = self.lstm(packed)
        # enc_outputs: [B, T_src, 2*H]
        enc_outputs, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=src.size(1)
        )

        # Reshape h_n, c_n from [num_layers*2, B, H] -> [num_layers, B, 2*H]
        batch_size = src.size(0)
        h_n = h_n.view(self.num_layers, 2, batch_size, self.hidden_dim)
        c_n = c_n.view(self.num_layers, 2, batch_size, self.hidden_dim)
        h_cat = torch.cat([h_n[:, 0], h_n[:, 1]], dim=-1)  # [L, B, 2*H]
        c_cat = torch.cat([c_n[:, 0], c_n[:, 1]], dim=-1)  # [L, B, 2*H]

        dec_h = torch.tanh(self.bridge_h(h_cat))  # [L, B, H]
        dec_c = torch.tanh(self.bridge_c(c_cat))  # [L, B, H]
        return enc_outputs, (dec_h, dec_c)


class BahdanauAttention(nn.Module):
    """Explicit Bahdanau Additive Attention: e_{i,t} = v^T tanh(W_s s_{i-1} + W_h h_t)."""

    def __init__(self, enc_dim: int, dec_dim: int, attn_dim: int) -> None:
        super().__init__()
        self.W_h = nn.Linear(enc_dim, attn_dim, bias=False)
        self.W_s = nn.Linear(dec_dim, attn_dim, bias=False)
        self.v_a = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self,
        dec_hidden: torch.Tensor,
        enc_outputs: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        proj_h = self.W_h(enc_outputs)              # [B, T_src, A]
        proj_s = self.W_s(dec_hidden).unsqueeze(1)  # [B, 1, A]
        energy = torch.tanh(proj_h + proj_s)        # [B, T_src, A]
        scores = self.v_a(energy).squeeze(-1)       # [B, T_src]

        # Mask PAD positions (fp16-safe value)
        scores = scores.masked_fill(~src_mask, -1e4)
        attn_weights = F.softmax(scores, dim=-1)    # [B, T_src]
        context = torch.bmm(attn_weights.unsqueeze(1), enc_outputs).squeeze(1)  # [B, 2*H]
        return context, attn_weights


class LSTMDecoder(nn.Module):
    """Unidirectional LSTM Decoder supporting Baseline (no attn) and Bahdanau Attention."""

    def __init__(
        self,
        vocab_size: int,
        emb_dim: int,
        hidden_dim: int,
        enc_dim: int,
        attn_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_id: int = 0,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.use_attention = use_attention
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)

        if use_attention:
            self.attention: Optional[BahdanauAttention] = BahdanauAttention(
                enc_dim, hidden_dim, attn_dim
            )
            self.lstm = nn.LSTM(
                emb_dim + enc_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.fc_out = nn.Linear(hidden_dim + enc_dim + emb_dim, vocab_size)
        else:
            self.attention = None
            self.lstm = nn.LSTM(
                emb_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.fc_out = nn.Linear(hidden_dim + emb_dim, vocab_size)

    def forward_step(
        self,
        input_tok: torch.Tensor,
        hidden: Tuple[torch.Tensor, torch.Tensor],
        enc_outputs: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Optional[torch.Tensor]]:
        emb = self.dropout(self.embedding(input_tok))  # [B, E]
        if self.use_attention:
            assert self.attention is not None
            assert enc_outputs is not None and src_mask is not None
            top_h = hidden[0][-1]  # [B, H]
            context, attn_weights = self.attention(top_h, enc_outputs, src_mask)
            lstm_in = torch.cat([emb, context], dim=-1).unsqueeze(1)  # [B, 1, E + 2*H]
            out, hidden = self.lstm(lstm_in, hidden)
            out = out.squeeze(1)  # [B, H]
            logits = self.fc_out(torch.cat([out, context, emb], dim=-1))  # [B, V]
            return logits, hidden, attn_weights

        lstm_in = emb.unsqueeze(1)  # [B, 1, E]
        out, hidden = self.lstm(lstm_in, hidden)
        out = out.squeeze(1)  # [B, H]
        logits = self.fc_out(torch.cat([out, emb], dim=-1))  # [B, V]
        return logits, hidden, None


def _get_banned_ngram_tokens(tokens: List[int], ngram_size: int) -> Set[int]:
    """Return token IDs that would create a repeated n-gram if appended to `tokens`."""
    if ngram_size <= 0 or len(tokens) < ngram_size - 1:
        return set()
    if ngram_size == 1:
        return set(tokens)

    prefix = tuple(tokens[-(ngram_size - 1) :])
    banned: Set[int] = set()
    limit = len(tokens) - ngram_size + 1
    for idx in range(limit):
        if tuple(tokens[idx : idx + ngram_size - 1]) == prefix:
            banned.add(tokens[idx + ngram_size - 1])
    return banned


def _length_normalized_score(log_prob_sum: float, length: int, alpha: float) -> float:
    """Wu et al. (2016) length penalty normalization."""
    if alpha <= 0.0:
        return log_prob_sum
    penalty = ((5.0 + max(1, length)) / 6.0) ** alpha
    return log_prob_sum / penalty


class Seq2SeqSummarizer(nn.Module):
    """Full Seq2Seq model for Abstractive Summarization (Baseline or Bahdanau Attention)."""

    def __init__(
        self,
        vocab_size: int,
        emb_dim: int = 256,
        hidden_dim: int = 512,
        attn_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_id: int = 0,
        bos_id: int = 2,
        eos_id: int = 3,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.use_attention = use_attention

        self.encoder = BiLSTMEncoder(
            vocab_size=vocab_size,
            emb_dim=emb_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_id=pad_id,
        )
        self.decoder = LSTMDecoder(
            vocab_size=vocab_size,
            emb_dim=emb_dim,
            hidden_dim=hidden_dim,
            enc_dim=hidden_dim * 2,
            attn_dim=attn_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_id=pad_id,
            use_attention=use_attention,
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for name, param in self.named_parameters():
            if "weight" in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(
        self,
        src: torch.Tensor,
        src_lens: torch.Tensor,
        tgt: torch.Tensor,
        teacher_forcing_ratio: float = 0.5,
    ) -> torch.Tensor:
        # src: [B, T_src], tgt: [B, T_tgt] (starts with <BOS>, ends with <EOS>)
        _, tgt_len = tgt.shape
        src_mask = src != self.pad_id  # [B, T_src]
        enc_outputs, hidden = self.encoder(src, src_lens)

        logits_list: List[torch.Tensor] = []
        input_tok = tgt[:, 0]  # <BOS>
        for t in range(1, tgt_len):
            logits, hidden, _ = self.decoder.forward_step(
                input_tok, hidden, enc_outputs, src_mask
            )
            logits_list.append(logits.unsqueeze(1))
            use_tf = random.random() < teacher_forcing_ratio
            top1 = logits.argmax(dim=-1)
            input_tok = tgt[:, t] if use_tf else top1

        # Return [B, T_tgt - 1, V] aligned with tgt[:, 1:]
        return torch.cat(logits_list, dim=1)

    @torch.inference_mode()
    def generate(
        self,
        src: torch.Tensor,
        src_lens: torch.Tensor,
        max_len: int = 64,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Standard batched greedy decoding (kept for backward compatibility)."""
        self.eval()
        batch_size = src.size(0)
        device = src.device
        src_mask = src != self.pad_id
        enc_outputs, hidden = self.encoder(src, src_lens)

        input_tok = torch.full((batch_size,), self.bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        generated: List[torch.Tensor] = []
        attn_history: List[torch.Tensor] = []

        for _ in range(max_len):
            logits, hidden, attn_w = self.decoder.forward_step(
                input_tok, hidden, enc_outputs, src_mask
            )
            next_tok = logits.argmax(dim=-1)
            generated.append(next_tok.unsqueeze(1))
            if return_attention and attn_w is not None:
                attn_history.append(attn_w.unsqueeze(1))

            finished |= next_tok == self.eos_id
            if finished.all():
                break
            input_tok = next_tok

        gen_ids = torch.cat(generated, dim=1)  # [B, L_gen]
        if return_attention and attn_history:
            return gen_ids, torch.cat(attn_history, dim=1)
        return gen_ids, None

    @torch.inference_mode()
    def beam_search_generate(
        self,
        src: torch.Tensor,
        src_lens: torch.Tensor,
        max_len: int = 64,
        beam_size: int = 4,
        no_repeat_ngram_size: int = 3,
        length_penalty: float = 0.8,
        min_len: int = 4,
        blocked_token_ids: Optional[List[int]] = None,
        return_attention: bool = False,
    ) -> Tuple[List[int], Optional[torch.Tensor]]:
        """Single-example Beam Search with n-gram blocking and length penalty.

        Args:
            src: Source token tensor of shape [1, T_src].
            src_lens: Source length tensor of shape [1].
            max_len: Maximum number of generated tokens.
            beam_size: Number of active beams (default: 4).
            no_repeat_ngram_size: Block repeating n-grams of this size (default: 3).
            length_penalty: Wu et al. length penalty alpha (default: 0.8).
            min_len: Minimum tokens before allowing <EOS> (default: 4).
            blocked_token_ids: Optional extra token IDs to suppress (e.g. <UNK>, <SUM_LANG>).
            return_attention: Whether to return attention weights [L_gen, T_src] for best beam.

        Returns:
            (best_token_ids, best_attention_weights_or_None)
        """
        if src.size(0) != 1:
            raise ValueError("beam_search_generate expects batch size 1 ([1, T_src]).")

        self.eval()
        device = src.device
        src_mask = src != self.pad_id  # [1, T_src]
        enc_outputs, init_hidden = self.encoder(src, src_lens)  # [1, T_src, 2*H]

        static_blocked: Set[int] = {self.pad_id, self.bos_id, 1}  # PAD, BOS, UNK=1
        if blocked_token_ids:
            static_blocked.update(blocked_token_ids)
        static_blocked.discard(self.eos_id)

        # Each beam entry: (log_prob_sum, token_ids, (h, c), attn_steps)
        active_beams: List[
            Tuple[float, List[int], Tuple[torch.Tensor, torch.Tensor], List[torch.Tensor]]
        ] = [(0.0, [], (init_hidden[0], init_hidden[1]), [])]
        completed: List[Tuple[float, List[int], List[torch.Tensor]]] = []

        for step in range(max_len):
            if not active_beams:
                break

            num_active = len(active_beams)
            input_tok = torch.tensor(
                [b[1][-1] if b[1] else self.bos_id for b in active_beams],
                dtype=torch.long,
                device=device,
            )  # [K]
            h_cat = torch.cat([b[2][0] for b in active_beams], dim=1)  # [L, K, H]
            c_cat = torch.cat([b[2][1] for b in active_beams], dim=1)  # [L, K, H]

            enc_exp = enc_outputs.expand(num_active, -1, -1)  # [K, T_src, 2*H]
            mask_exp = src_mask.expand(num_active, -1)        # [K, T_src]

            logits, (next_h, next_c), attn_w = self.decoder.forward_step(
                input_tok, (h_cat, c_cat), enc_exp, mask_exp
            )
            log_probs = F.log_softmax(logits, dim=-1)  # [K, V]

            # Mask static control tokens across all beams
            for tok_id in static_blocked:
                if 0 <= tok_id < self.vocab_size:
                    log_probs[:, tok_id] = -1e9
            if step < min_len:
                log_probs[:, self.eos_id] = -1e9

            # Collect candidates across all active beams
            candidates: List[
                Tuple[float, float, List[int], Tuple[torch.Tensor, torch.Tensor], List[torch.Tensor]]
            ] = []

            for b_idx, (beam_score, seq, _, attn_hist) in enumerate(active_beams):
                row_lp = log_probs[b_idx]

                # Block repeated n-grams (and immediate token repeats for ngram_size >= 2)
                if no_repeat_ngram_size > 0 and seq:
                    banned = _get_banned_ngram_tokens(seq, no_repeat_ngram_size)
                    # Also prevent immediate 1-token stutter (e.g. "في في")
                    banned.add(seq[-1])
                    if banned:
                        banned_idx = torch.tensor(list(banned), dtype=torch.long, device=device)
                        row_lp = row_lp.clone()
                        row_lp.index_fill_(0, banned_idx, -1e9)

                top_vals, top_ids = torch.topk(row_lp, k=min(beam_size * 2, self.vocab_size))
                b_h = next_h[:, b_idx : b_idx + 1, :].contiguous()
                b_c = next_c[:, b_idx : b_idx + 1, :].contiguous()
                step_attn = attn_w[b_idx].detach().cpu() if (return_attention and attn_w is not None) else None

                for val, tok_t in zip(top_vals.tolist(), top_ids.tolist()):
                    if val <= -1e8:
                        continue
                    new_score = beam_score + val
                    new_attn = attn_hist + ([step_attn] if step_attn is not None else [])
                    if tok_t == self.eos_id:
                        norm_score = _length_normalized_score(new_score, len(seq), length_penalty)
                        completed.append((norm_score, seq, new_attn))
                    else:
                        new_seq = seq + [tok_t]
                        rank_score = _length_normalized_score(new_score, len(new_seq), length_penalty)
                        candidates.append((rank_score, new_score, new_seq, (b_h, b_c), new_attn))

            if not candidates:
                break

            candidates.sort(key=lambda x: x[0], reverse=True)
            active_beams = [
                (raw_score, seq, state, attn_h)
                for _, raw_score, seq, state, attn_h in candidates[:beam_size]
            ]

            if len(completed) >= beam_size:
                best_completed = max(completed, key=lambda x: x[0])[0]
                best_active = _length_normalized_score(
                    active_beams[0][0], len(active_beams[0][1]), length_penalty
                )
                if best_completed >= best_active:
                    break

        if completed:
            _, best_seq, best_attn_list = max(completed, key=lambda x: x[0])
        elif active_beams:
            best_active_beam = max(
                active_beams,
                key=lambda b: _length_normalized_score(b[0], len(b[1]), length_penalty),
            )
            best_seq = best_active_beam[1]
            best_attn_list = best_active_beam[3]
        else:
            best_seq = []
            best_attn_list = []

        if return_attention and best_attn_list:
            return best_seq, torch.stack(best_attn_list, dim=0)  # [L_gen, T_src]
        return best_seq, None
