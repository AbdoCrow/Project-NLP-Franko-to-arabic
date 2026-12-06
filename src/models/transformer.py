"""Transformer encoder-decoder with the same interface as src/models/rnn.Seq2Seq.

Drop-in for src/train.py, src/predict.py and evaluate_generation:
    model(source_ids, source_lengths, target_in, source_word_ids=None, teacher_forcing_ratio=1.0) -> logits
    model.generate(source_ids, source_lengths, source_word_ids=None, max_steps=None, beam_size=1,
                   length_penalty=0.8, no_repeat_ngram_size=0) -> (token_ids (B,T), hit_limit (B,) bool)
`model.config` holds only plain constructor kwargs (checkpoints load with weights_only=True).
Token ids follow src/tokenization.py: PAD=0, UNK=1, BOS=2, EOS=3.
"""
import math
import warnings

import torch
import torch.nn as nn

from src.tokenization import BOS_ID, EOS_ID, PAD_ID

warnings.filterwarnings("ignore", message=".*enable_nested_tensor.*")


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=512):
        super().__init__()
        if d_model % 2:
            raise ValueError("hidden_dim (d_model) must be even")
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
    def __init__(self, src_vocab_size, tgt_vocab_size, hidden_dim=256, nhead=4, num_layers=3,
                 dim_ff=1024, dropout=0.1, word_vocab_size=0, max_len=512):
        super().__init__()
        self.config = {
            "model_type": "transformer", "src_vocab_size": src_vocab_size,
            "tgt_vocab_size": tgt_vocab_size, "hidden_dim": hidden_dim, "nhead": nhead,
            "num_layers": num_layers, "dim_ff": dim_ff, "dropout": dropout,
            "word_vocab_size": word_vocab_size, "max_len": max_len,
        }
        self.d_model, self.max_len = hidden_dim, max_len
        self.src_emb = nn.Embedding(src_vocab_size, hidden_dim, padding_idx=PAD_ID)
        self.tgt_emb = nn.Embedding(tgt_vocab_size, hidden_dim, padding_idx=PAD_ID)
        # Optional hybrid input: word-level id aligned to every source character (added to the char embedding).
        self.word_emb = nn.Embedding(word_vocab_size, hidden_dim, padding_idx=PAD_ID) if word_vocab_size else None
        self.pos = PositionalEncoding(hidden_dim, dropout, max_len)
        self.transformer = nn.Transformer(
            d_model=hidden_dim, nhead=nhead, num_encoder_layers=num_layers, num_decoder_layers=num_layers,
            dim_feedforward=dim_ff, dropout=dropout, batch_first=True, norm_first=True)
        self.out = nn.Linear(hidden_dim, tgt_vocab_size)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        with torch.no_grad():
            for emb in (self.src_emb, self.tgt_emb, self.word_emb):
                if emb is not None:
                    emb.weight[PAD_ID].zero_()

    # ---- pieces -------------------------------------------------------------
    def encode(self, source_ids, source_word_ids=None):
        pad = source_ids == PAD_ID
        x = self.src_emb(source_ids)
        if self.word_emb is not None and source_word_ids is not None:
            x = x + self.word_emb(source_word_ids)
        x = self.pos(x * math.sqrt(self.d_model))
        return self.transformer.encoder(x, src_key_padding_mask=pad), pad

    def decode(self, target_in, memory, src_pad):
        T = target_in.size(1)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=target_in.device), 1)
        y = self.pos(self.tgt_emb(target_in) * math.sqrt(self.d_model))
        h = self.transformer.decoder(
            y, memory, tgt_mask=causal, tgt_key_padding_mask=target_in == PAD_ID,
            memory_key_padding_mask=src_pad)
        return self.out(h)

    def forward(self, source_ids, source_lengths, target_in, source_word_ids=None, teacher_forcing_ratio=1.0):
        memory, src_pad = self.encode(source_ids, source_word_ids)
        return self.decode(target_in, memory, src_pad)

    # ---- inference ----------------------------------------------------------
    @torch.no_grad()
    def generate(self, source_ids, source_lengths, source_word_ids=None, max_steps=None,
                 beam_size=1, length_penalty=0.8, no_repeat_ngram_size=0):
        """no_repeat_ngram_size is accepted for interface compatibility and ignored."""
        was_training = self.training
        self.eval()
        if max_steps is None:
            max_steps = int(1.5 * int(source_lengths.max())) + 10
        max_steps = min(max_steps, self.max_len - 1)
        memory, src_pad = self.encode(source_ids, source_word_ids)
        if beam_size <= 1:
            out = self._greedy(memory, src_pad, max_steps)
        else:
            out = self._beam_batch(memory, src_pad, max_steps, beam_size, length_penalty)
        self.train(was_training)
        return out

    def _greedy(self, memory, src_pad, max_steps):
        B, dev = memory.size(0), memory.device
        ys = torch.full((B, 1), BOS_ID, dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        for _ in range(max_steps):
            nxt = self.decode(ys, memory, src_pad)[:, -1].argmax(-1).masked_fill(done, PAD_ID)
            ys = torch.cat([ys, nxt.unsqueeze(1)], 1)
            done |= nxt == EOS_ID
            if done.all():
                break
        return ys[:, 1:], ~done

    def _beam_batch(self, memory, src_pad, max_steps, beam, lp):
        seqs, hits = [], []
        for i in range(memory.size(0)):
            seq, hit = self._beam_one(memory[i:i + 1], src_pad[i:i + 1], max_steps, beam, lp)
            seqs.append(seq)
            hits.append(hit)
        width = max(len(s) for s in seqs)
        out = torch.full((len(seqs), width), PAD_ID, dtype=torch.long, device=memory.device)
        for i, s in enumerate(seqs):
            out[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=memory.device)
        return out, torch.tensor(hits, dtype=torch.bool, device=memory.device)

    def _beam_one(self, memory, src_pad, max_steps, beam, lp):
        dev = memory.device
        alive = torch.full((1, 1), BOS_ID, dtype=torch.long, device=dev)
        scores = torch.zeros(1, device=dev)
        finished = []                                   # (normalised score, token list incl. EOS)
        for step in range(1, max_steps + 1):
            k = alive.size(0)
            logp = self.decode(alive, memory.expand(k, -1, -1), src_pad.expand(k, -1))[:, -1].log_softmax(-1)
            top_s, top_i = (scores.unsqueeze(1) + logp).flatten().topk(min(2 * beam, logp.numel()))
            keep_seq, keep_s = [], []
            for s, idx in zip(top_s.tolist(), top_i.tolist()):
                b, tok = divmod(idx, logp.size(1))
                if tok == EOS_ID:
                    finished.append((s / (step ** lp), alive[b, 1:].tolist() + [EOS_ID]))
                elif len(keep_seq) < beam:
                    keep_seq.append(torch.cat([alive[b], torch.tensor([tok], device=dev)]))
                    keep_s.append(s)
            if len(finished) >= beam or not keep_seq:
                break
            alive, scores = torch.stack(keep_seq), torch.tensor(keep_s, device=dev)
        if finished:
            return max(finished, key=lambda x: x[0])[1], False
        return alive[int(scores.argmax()), 1:].tolist(), True