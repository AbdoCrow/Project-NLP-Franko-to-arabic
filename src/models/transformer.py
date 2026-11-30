"""Transformer sequence-to-sequence model for Franco-to-Egyptian transliteration.

Standard encoder-decoder with sinusoidal positional encoding, padding masks and a
causal decoder mask. Defaults follow the plan: small (3 layers, d_model 256, 4 heads).
Token ids come from tokenization.Tokenizer (pad=0, unk=1, sos=2, eos=3).
Training convention:  decoder input = <sos> + target,  label = target + <eos>.
"""
import math
import warnings

import torch
import torch.nn as nn

warnings.filterwarnings("ignore", message=".*enable_nested_tensor.*")  # harmless with norm_first=True


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 512):
        super().__init__()
        assert d_model % 2 == 0, "d_model must be even"
        self.dropout = nn.Dropout(dropout)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


class TransformerSeq2Seq(nn.Module):
    def __init__(self, src_vocab: int, tgt_vocab: int, d_model: int = 256, nhead: int = 4,
                 num_encoder_layers: int = 3, num_decoder_layers: int = 3, dim_ff: int = 1024,
                 dropout: float = 0.1, pad_id: int = 0, max_len: int = 512):
        super().__init__()
        self.d_model, self.pad_id, self.max_len = d_model, pad_id, max_len
        self.src_emb = nn.Embedding(src_vocab, d_model, padding_idx=pad_id)
        self.tgt_emb = nn.Embedding(tgt_vocab, d_model, padding_idx=pad_id)
        self.pos = PositionalEncoding(d_model, dropout, max_len)
        self.transformer = nn.Transformer(
            d_model=d_model, nhead=nhead, num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, norm_first=True)
        self.out = nn.Linear(d_model, tgt_vocab)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    # ---- pieces -----------------------------------------------------------
    def encode(self, src):
        """src: (B, S) -> memory (B, S, D), src padding mask (B, S) [True = pad]."""
        src_pad = src == self.pad_id
        x = self.pos(self.src_emb(src) * math.sqrt(self.d_model))
        return self.transformer.encoder(x, src_key_padding_mask=src_pad), src_pad

    def decode(self, tgt_in, memory, src_pad):
        """tgt_in: (B, T) -> logits (B, T, V). Uses causal + padding masks."""
        T = tgt_in.size(1)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tgt_in.device), 1)
        y = self.pos(self.tgt_emb(tgt_in) * math.sqrt(self.d_model))
        h = self.transformer.decoder(
            y, memory, tgt_mask=causal,
            tgt_key_padding_mask=tgt_in == self.pad_id,
            memory_key_padding_mask=src_pad)
        return self.out(h)

    def forward(self, src, tgt_in):
        memory, src_pad = self.encode(src)
        return self.decode(tgt_in, memory, src_pad)

    # ---- inference --------------------------------------------------------
    @torch.no_grad()
    def greedy_decode(self, src, sos_id: int, eos_id: int, max_len: int = 100):
        """Returns (B, <=max_len) token ids (without <sos>); padded with pad_id after <eos>."""
        was_training = self.training
        self.eval()
        max_len = min(max_len, self.max_len - 1)
        memory, src_pad = self.encode(src)
        B = src.size(0)
        ys = torch.full((B, 1), sos_id, dtype=torch.long, device=src.device)
        done = torch.zeros(B, dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            nxt = self.decode(ys, memory, src_pad)[:, -1].argmax(-1)
            nxt = nxt.masked_fill(done, self.pad_id)
            ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
            done |= nxt == eos_id
            if done.all():
                break
        self.train(was_training)
        return ys[:, 1:]