import random
import torch
import torch.nn as nn
import torch.nn.functional as F


class BiLSTMEncoder(nn.Module):
    """Bidirectional LSTM Encoder with packed sequences and state bridge."""
    def __init__(self, vocab_size, emb_dim, hidden_dim, num_layers=2, dropout=0.3, pad_id=0):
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

    def forward(self, src, src_lens):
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
        B = src.size(0)
        h_n = h_n.view(self.num_layers, 2, B, self.hidden_dim)
        c_n = c_n.view(self.num_layers, 2, B, self.hidden_dim)
        h_cat = torch.cat([h_n[:, 0], h_n[:, 1]], dim=-1)  # [L, B, 2*H]
        c_cat = torch.cat([c_n[:, 0], c_n[:, 1]], dim=-1)  # [L, B, 2*H]

        dec_h = torch.tanh(self.bridge_h(h_cat))  # [L, B, H]
        dec_c = torch.tanh(self.bridge_c(c_cat))  # [L, B, H]
        return enc_outputs, (dec_h, dec_c)


class BahdanauAttention(nn.Module):
    """Explicit Bahdanau Additive Attention: e_{i,t} = v^T tanh(W_s s_{i-1} + W_h h_t)."""
    def __init__(self, enc_dim, dec_dim, attn_dim):
        super().__init__()
        self.W_h = nn.Linear(enc_dim, attn_dim, bias=False)
        self.W_s = nn.Linear(dec_dim, attn_dim, bias=False)
        self.v_a = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, dec_hidden, enc_outputs, src_mask):
        # dec_hidden: [B, H] (top decoder layer)
        # enc_outputs: [B, T_src, 2*H]
        # src_mask: [B, T_src] (True for valid tokens, False for PAD)
        proj_h = self.W_h(enc_outputs)                 # [B, T_src, A]
        proj_s = self.W_s(dec_hidden).unsqueeze(1)     # [B, 1, A]
        energy = torch.tanh(proj_h + proj_s)           # [B, T_src, A]
        scores = self.v_a(energy).squeeze(-1)          # [B, T_src]

        # Mask PAD positions (fp16-safe value)
        scores = scores.masked_fill(~src_mask, -1e4)
        attn_weights = F.softmax(scores, dim=-1)       # [B, T_src]
        context = torch.bmm(attn_weights.unsqueeze(1), enc_outputs).squeeze(1)  # [B, 2*H]
        return context, attn_weights


class LSTMDecoder(nn.Module):
    """Unidirectional LSTM Decoder supporting Baseline (no attn) and Bahdanau Attention."""
    def __init__(
        self,
        vocab_size,
        emb_dim,
        hidden_dim,
        enc_dim,
        attn_dim=256,
        num_layers=2,
        dropout=0.3,
        pad_id=0,
        use_attention=True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.use_attention = use_attention
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)

        if use_attention:
            self.attention = BahdanauAttention(enc_dim, hidden_dim, attn_dim)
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

    def forward_step(self, input_tok, hidden, enc_outputs=None, src_mask=None):
        # input_tok: [B]
        emb = self.dropout(self.embedding(input_tok))  # [B, E]
        if self.use_attention:
            top_h = hidden[0][-1]  # [B, H]
            context, attn_weights = self.attention(top_h, enc_outputs, src_mask)
            lstm_in = torch.cat([emb, context], dim=-1).unsqueeze(1)  # [B, 1, E + 2*H]
            out, hidden = self.lstm(lstm_in, hidden)
            out = out.squeeze(1)  # [B, H]
            logits = self.fc_out(torch.cat([out, context, emb], dim=-1))  # [B, V]
            return logits, hidden, attn_weights
        else:
            lstm_in = emb.unsqueeze(1)  # [B, 1, E]
            out, hidden = self.lstm(lstm_in, hidden)
            out = out.squeeze(1)  # [B, H]
            logits = self.fc_out(torch.cat([out, emb], dim=-1))  # [B, V]
            return logits, hidden, None


class Seq2SeqSummarizer(nn.Module):
    """Full Seq2Seq model for Abstractive Summarization (Baseline or Bahdanau Attention)."""
    def __init__(
        self,
        vocab_size,
        emb_dim=256,
        hidden_dim=512,
        attn_dim=256,
        num_layers=2,
        dropout=0.3,
        pad_id=0,
        bos_id=2,
        eos_id=3,
        use_attention=True,
    ):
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

    def _init_weights(self):
        for name, param in self.named_parameters():
            if "weight" in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(self, src, src_lens, tgt, teacher_forcing_ratio=0.5):
        # src: [B, T_src], tgt: [B, T_tgt] (starts with <BOS>, ends with <EOS>)
        B, T_tgt = tgt.shape
        src_mask = (src != self.pad_id)  # [B, T_src]
        enc_outputs, hidden = self.encoder(src, src_lens)

        logits_list = []
        input_tok = tgt[:, 0]  # <BOS>
        for t in range(1, T_tgt):
            logits, hidden, _ = self.decoder.forward_step(
                input_tok, hidden, enc_outputs, src_mask
            )
            logits_list.append(logits.unsqueeze(1))
            use_tf = random.random() < teacher_forcing_ratio
            top1 = logits.argmax(dim=-1)
            input_tok = tgt[:, t] if use_tf else top1

        # Return [B, T_tgt - 1, V] aligned with tgt[:, 1:]
        return torch.cat(logits_list, dim=1)

    @torch.no_grad()
    def generate(self, src, src_lens, max_len=64, return_attention=False):
        self.eval()
        B = src.size(0)
        device = src.device
        src_mask = (src != self.pad_id)
        enc_outputs, hidden = self.encoder(src, src_lens)

        input_tok = torch.full((B,), self.bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        generated = []
        attn_history = []

        for _ in range(max_len):
            logits, hidden, attn_w = self.decoder.forward_step(
                input_tok, hidden, enc_outputs, src_mask
            )
            # Prevent generating PAD or UNK=1? Keep standard greedy argmax over vocab
            next_tok = logits.argmax(dim=-1)
            generated.append(next_tok.unsqueeze(1))
            if return_attention and attn_w is not None:
                attn_history.append(attn_w.unsqueeze(1))

            finished |= (next_tok == self.eos_id)
            if finished.all():
                break
            input_tok = next_tok

        gen_ids = torch.cat(generated, dim=1)  # [B, L_gen]
        if return_attention and attn_history:
            return gen_ids, torch.cat(attn_history, dim=1)  # [B, L_gen, T_src]
        return gen_ids, None
