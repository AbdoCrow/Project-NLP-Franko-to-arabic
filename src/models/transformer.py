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

from src.tokenization import BOS_ID, EOS_ID, PAD_ID, UNK_ID

warnings.filterwarnings("ignore", message=".*enable_nested_tensor.*")

# Tokens the decoder must never emit.
_BLOCKED_IDS = [PAD_ID, BOS_ID, UNK_ID]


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
                 dim_ff=1024, dropout=0.1, word_vocab_size=0, max_len=512,
                 num_decoder_layers=None, word_embedding_dim=None):
        super().__init__()
        # Both default to the values older checkpoints were built with.
        num_decoder_layers = num_layers if num_decoder_layers is None else num_decoder_layers
        word_embedding_dim = hidden_dim if word_embedding_dim is None else word_embedding_dim
        self.config = {
            "model_type": "transformer", "src_vocab_size": src_vocab_size,
            "tgt_vocab_size": tgt_vocab_size, "hidden_dim": hidden_dim, "nhead": nhead,
            "num_layers": num_layers, "dim_ff": dim_ff, "dropout": dropout,
            "word_vocab_size": word_vocab_size, "max_len": max_len,
            "num_decoder_layers": num_decoder_layers, "word_embedding_dim": word_embedding_dim,
        }
        self.d_model, self.max_len = hidden_dim, max_len
        self.src_emb = nn.Embedding(src_vocab_size, hidden_dim, padding_idx=PAD_ID)
        self.tgt_emb = nn.Embedding(tgt_vocab_size, hidden_dim, padding_idx=PAD_ID)
        # Optional hybrid input: word-level id aligned to every source character (added to the char embedding).
        self.word_emb = (
            nn.Embedding(word_vocab_size, word_embedding_dim, padding_idx=PAD_ID) if word_vocab_size else None
        )
        # A narrower word table is projected up to d_model; no bias, so a PAD word still adds nothing.
        self.word_proj = (
            nn.Linear(word_embedding_dim, hidden_dim, bias=False)
            if word_vocab_size and word_embedding_dim != hidden_dim else None
        )
        self.pos = PositionalEncoding(hidden_dim, dropout, max_len)
        self.transformer = nn.Transformer(
            d_model=hidden_dim, nhead=nhead, num_encoder_layers=num_layers,
            num_decoder_layers=num_decoder_layers,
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
        if source_ids.size(1) > self.max_len:
            raise ValueError(
                f"Source has {source_ids.size(1)} tokens but this model supports at most {self.max_len}; "
                "split the input into shorter chunks"
            )
        pad = source_ids == PAD_ID
        x = self.src_emb(source_ids)
        if self.word_emb is not None and source_word_ids is not None:
            w = self.word_emb(source_word_ids)
            x = x + (self.word_proj(w) if self.word_proj is not None else w)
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
        """Greedy or beam-search decoding from <bos>; return predicted IDs and decode-limit flags."""
        if beam_size < 1:
            raise ValueError("beam_size must be at least 1")
        if length_penalty < 0:
            raise ValueError("length_penalty must be non-negative")
        was_training = self.training
        self.eval()
        if max_steps is None:
            max_steps = int(1.5 * int(source_lengths.max())) + 10
        max_steps = min(max_steps, self.max_len - 1)
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        memory, src_pad = self.encode(source_ids, source_word_ids)
        if beam_size <= 1:
            out = self._greedy(memory, src_pad, max_steps, no_repeat_ngram_size)
        else:
            out = self._beam(memory, src_pad, max_steps, beam_size, length_penalty, no_repeat_ngram_size)
        self.train(was_training)
        return out

    def _decode_step(self, tokens, position, memory, src_pad, cache):
        """Decode one new target position using cached self-attention inputs.

        tokens: (R,) ids at `position`. cache: one entry per decoder layer, None at position 0, else the
        (R, position, D) pre-normed self-attention inputs of all earlier positions. Returns the logits for
        the next token and the extended cache. Matches `decode()` in eval mode (dropout is skipped), but
        costs one position per step instead of the whole prefix.
        """
        x = self.tgt_emb(tokens).unsqueeze(1) * math.sqrt(self.d_model) + self.pos.pe[:, position:position + 1]
        new_cache = []
        for layer, past in zip(self.transformer.decoder.layers, cache):
            query = layer.norm1(x)
            keys = query if past is None else torch.cat([past, query], dim=1)
            new_cache.append(keys)
            x = x + layer.self_attn(query, keys, keys, need_weights=False)[0]
            x = x + layer.multihead_attn(
                layer.norm2(x), memory, memory, key_padding_mask=src_pad, need_weights=False)[0]
            x = x + layer.linear2(layer.activation(layer.linear1(layer.norm3(x))))
        x = self.transformer.decoder.norm(x)
        return self.out(x[:, 0]), new_cache

    @staticmethod
    def _length_norm(score, length, length_penalty):
        return score / (((5.0 + length) / 6.0) ** length_penalty)

    @staticmethod
    def _ban_repeated_ngrams(scores, history, ngram_size):
        """Set to -inf every token that would repeat an n-gram already in `history` (R, t), no <bos>."""
        prefix_len = ngram_size - 1
        if ngram_size <= 1 or history.size(1) <= prefix_len:
            return
        windows = history.unfold(1, prefix_len, 1)                    # (R, t - prefix_len + 1, prefix_len)
        match = (windows[:, :-1] == history[:, -prefix_len:].unsqueeze(1)).all(-1)
        rows, starts = match.nonzero(as_tuple=True)
        if rows.numel():
            banned = history[rows, starts + prefix_len]
            keep = banned != EOS_ID
            scores[rows[keep], banned[keep]] = float("-inf")

    def _greedy(self, memory, src_pad, max_steps, no_repeat_ngram_size=0):
        B, dev = memory.size(0), memory.device
        token = torch.full((B,), BOS_ID, dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        cache = [None] * len(self.transformer.decoder.layers)
        generated = []
        for position in range(max_steps):
            logits, cache = self._decode_step(token, position, memory, src_pad, cache)
            logits[:, _BLOCKED_IDS] = float("-inf")
            if no_repeat_ngram_size > 1 and generated:
                self._ban_repeated_ngrams(logits, torch.stack(generated, dim=1), no_repeat_ngram_size)
            token = logits.argmax(-1).masked_fill(done, PAD_ID)
            generated.append(token)
            done |= token == EOS_ID
            if done.all():
                break
        return torch.stack(generated, dim=1), ~done

    def _beam(self, memory, src_pad, max_steps, beam, length_penalty, no_repeat_ngram_size=0):
        """Batched beam search.

        An item stops only once it has `beam` finished hypotheses and the best of them scores at least as
        well as the best live hypothesis could at the maximum length, so a full-length hypothesis is never
        cut off by shorter ones that happened to end first.
        """
        B, dev = memory.size(0), memory.device
        vocab = self.out.out_features
        neg_inf = float("-inf")

        memory = memory.repeat_interleave(beam, dim=0)
        src_pad = src_pad.repeat_interleave(beam, dim=0)
        seqs = torch.full((B * beam, 1), BOS_ID, dtype=torch.long, device=dev)
        scores = torch.full((B, beam), neg_inf, device=dev)
        scores[:, 0] = 0.0                                             # every item starts from one live beam
        row_base = (torch.arange(B, device=dev) * beam).unsqueeze(1)

        best_score = torch.full((B,), neg_inf, device=dev)             # best finished, length-normalised
        best_seq = [None] * B
        finished_count = torch.zeros(B, dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        cache = [None] * len(self.transformer.decoder.layers)
        top_k = min(2 * beam, beam * vocab)

        for step in range(1, max_steps + 1):
            logits, cache = self._decode_step(seqs[:, -1], step - 1, memory, src_pad, cache)
            logp = logits.float().log_softmax(-1)
            logp[:, _BLOCKED_IDS] = neg_inf
            if no_repeat_ngram_size > 1:
                self._ban_repeated_ngrams(logp, seqs[:, 1:], no_repeat_ngram_size)

            cand = (scores.unsqueeze(-1) + logp.view(B, beam, vocab)).view(B, beam * vocab)
            top_scores, top_flat = cand.topk(top_k, dim=-1)
            top_beam = top_flat // vocab
            top_token = top_flat % vocab
            valid = (top_scores > neg_inf) & ~done.unsqueeze(1)
            ended = valid & (top_token == EOS_ID)
            live = valid & (top_token != EOS_ID)

            # Record hypotheses that ended this step; keep only each item's best one.
            ended_norm = self._length_norm(top_scores, step, length_penalty).masked_fill(~ended, neg_inf)
            step_best, step_arg = ended_norm.max(dim=-1)
            finished_count += ended.sum(dim=-1)
            for b in (step_best > best_score).nonzero().flatten().tolist():
                best_score[b] = step_best[b]
                parent = b * beam + int(top_beam[b, step_arg[b]])
                best_seq[b] = seqs[parent, 1:].tolist() + [EOS_ID]

            # Carry forward the best `beam` hypotheses that have not ended.
            scores, pick = top_scores.masked_fill(~live, neg_inf).topk(beam, dim=-1)
            parents = top_beam.gather(1, pick)
            tokens = top_token.gather(1, pick)
            flat = (row_base + parents).view(-1)
            seqs = torch.cat([seqs[flat], tokens.view(-1, 1)], dim=1)
            cache = [layer_cache[flat] for layer_cache in cache]

            has_live = scores[:, 0] > neg_inf
            best_possible = self._length_norm(scores[:, 0], max_steps, length_penalty)
            done |= ~has_live | ((finished_count >= beam) & (best_score >= best_possible))
            scores = scores.masked_fill(done.unsqueeze(1), neg_inf)
            if done.all():
                break

        results, hit_limit = [], []
        for b in range(B):
            if best_seq[b] is not None:
                results.append(best_seq[b])
                hit_limit.append(False)
            else:                                                      # nothing ended within max_steps
                results.append(seqs[b * beam, 1:].tolist())
                hit_limit.append(True)
        width = max(len(seq) for seq in results)
        out = torch.full((B, width), PAD_ID, dtype=torch.long, device=dev)
        for b, seq in enumerate(results):
            out[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
        return out, torch.tensor(hit_limit, dtype=torch.bool, device=dev)
