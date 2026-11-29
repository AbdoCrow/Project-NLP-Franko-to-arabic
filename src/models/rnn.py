"""Encoder-decoder recurrent models (RNN, LSTM, GRU) with Luong input-feeding attention."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.tokenization import BOS_ID, EOS_ID, PAD_ID, UNK_ID

ENCODER_RNNS = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}
DECODER_CELLS = {"rnn": nn.RNNCell, "lstm": nn.LSTMCell, "gru": nn.GRUCell}


class Encoder(nn.Module):
    """Recurrent encoder supporting embeddings, one-hot inputs, and optional word features."""

    def __init__(self, vocab_size, embedding_dim, hidden_dim, cell_type="gru",
                 num_layers=1, bidirectional=True, dropout=0.1, use_one_hot=False,
                 word_vocab_size=None, word_embedding_dim=64):
        super().__init__()
        if cell_type not in ENCODER_RNNS:
            raise ValueError("cell_type must be 'rnn', 'lstm', or 'gru'")

        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.cell_type = cell_type
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.use_one_hot = use_one_hot
        self.output_dim = hidden_dim * (2 if bidirectional else 1)

        input_dim = vocab_size if use_one_hot else embedding_dim
        self.embedding = None if use_one_hot else nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.word_embedding = (
            nn.Embedding(word_vocab_size, word_embedding_dim, padding_idx=PAD_ID)
            if word_vocab_size is not None else None
        )
        if self.word_embedding is not None:
            input_dim += word_embedding_dim
        self.dropout = nn.Dropout(dropout)

        # Avoid cuDNN multi-layer RNN internal dropout (triggers 0xC0000409 on PyTorch 2.11+cu128/Windows);
        # dropout is still applied to encoder char/word embeddings and all decoder layers/outputs.
        rnn_dropout = 0.0
        self.rnn = ENCODER_RNNS[cell_type](
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=rnn_dropout,
        )

        if bidirectional:
            self.bridge_h = nn.Linear(2 * hidden_dim, hidden_dim)
            self.bridge_c = nn.Linear(2 * hidden_dim, hidden_dim) if cell_type == "lstm" else None
        else:
            self.bridge_h = None
            self.bridge_c = None

    def _embed(self, source_ids, source_word_ids=None):
        if self.use_one_hot:
            vectors = F.one_hot(source_ids, num_classes=self.vocab_size).float()
            char_repr = vectors * source_ids.ne(PAD_ID).unsqueeze(-1).float()
        else:
            char_repr = self.dropout(self.embedding(source_ids))

        if self.word_embedding is not None:
            if source_word_ids is None:
                raise ValueError("source_word_ids must be provided when word_vocab_size is set")
            word_repr = self.dropout(self.word_embedding(source_word_ids))
            return torch.cat([char_repr, word_repr], dim=-1)
        return char_repr

    def _merge_directions(self, state_tensor, bridge):
        # Combine forward and backward final states per layer: [2L, B, H] -> [L, B, H].
        batch_size = state_tensor.size(1)
        paired = state_tensor.view(self.num_layers, 2, batch_size, self.hidden_dim)
        merged = torch.cat([paired[:, 0], paired[:, 1]], dim=-1)
        return torch.tanh(bridge(merged))

    def forward(self, source_ids, source_lengths, source_word_ids=None):
        embedded = self._embed(source_ids, source_word_ids)
        packed = pack_padded_sequence(
            embedded, source_lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_outputs, state = self.rnn(packed)
        outputs, _ = pad_packed_sequence(
            packed_outputs, batch_first=True, total_length=source_ids.size(1)
        )

        if self.bidirectional:
            if self.cell_type == "lstm":
                hidden, cell = state
                state = (
                    self._merge_directions(hidden, self.bridge_h),
                    self._merge_directions(cell, self.bridge_c),
                )
            else:
                state = self._merge_directions(state, self.bridge_h)

        return outputs, state


class LuongAttention(nn.Module):
    """Scaled general/multiplicative attention using precomputed 2D encoder keys."""

    def __init__(self, enc_dim, dec_dim):
        super().__init__()
        self.W_enc = nn.Linear(enc_dim, dec_dim, bias=False)
        self.scale = dec_dim ** -0.5

    def project_encoder(self, encoder_outputs):
        """Project encoder states once per batch and transpose to [B, dec_dim, S]."""
        return self.W_enc(encoder_outputs).transpose(1, 2).contiguous()

    def forward(self, dec_hidden, encoder_outputs, enc_keys_T, src_pad_mask):
        scores = torch.bmm(dec_hidden.unsqueeze(1), enc_keys_T).squeeze(1) * self.scale
        scores = scores.masked_fill(src_pad_mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights


class Decoder(nn.Module):
    """Input-feeding recurrent cell decoder with Luong attention."""

    def __init__(self, vocab_size, embedding_dim, hidden_dim, enc_dim,
                 cell_type="gru", num_layers=1, dropout=0.1, use_one_hot=False):
        super().__init__()
        if cell_type not in DECODER_CELLS:
            raise ValueError("cell_type must be 'rnn', 'lstm', or 'gru'")

        self.vocab_size = vocab_size
        self.cell_type = cell_type
        self.num_layers = num_layers
        self.use_one_hot = use_one_hot

        token_dim = vocab_size if use_one_hot else embedding_dim
        self.embedding = None if use_one_hot else nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.dropout = nn.Dropout(dropout)
        self.attention = LuongAttention(enc_dim, hidden_dim)

        cell_cls = DECODER_CELLS[cell_type]
        self.cells = nn.ModuleList([
            cell_cls(token_dim + enc_dim if layer == 0 else hidden_dim, hidden_dim)
            for layer in range(num_layers)
        ])
        self.output_proj = nn.Linear(hidden_dim + enc_dim, vocab_size)

    def init_state(self, encoder_state):
        """Convert 3D encoder state [L, B, H] into per-layer cell states."""
        if self.cell_type == "lstm":
            hidden, cell = encoder_state
            return [(hidden[layer], cell[layer]) for layer in range(self.num_layers)]
        return [encoder_state[layer] for layer in range(self.num_layers)]

    def _embed_seq(self, token_ids):
        if self.use_one_hot:
            vectors = F.one_hot(token_ids, num_classes=self.vocab_size).float()
            return vectors * token_ids.ne(PAD_ID).unsqueeze(-1).float()
        return self.dropout(self.embedding(token_ids))

    def _embed_step(self, token_ids):
        if self.use_one_hot:
            vectors = F.one_hot(token_ids, num_classes=self.vocab_size).float()
            return vectors * token_ids.ne(PAD_ID).unsqueeze(-1).float()
        return self.dropout(self.embedding(token_ids))

    def step_with_repr(self, token_repr, state, encoder_outputs, enc_keys_T, src_pad_mask):
        top_hidden = state[-1][0] if self.cell_type == "lstm" else state[-1]
        context, attn_weights = self.attention(top_hidden, encoder_outputs, enc_keys_T, src_pad_mask)

        # Feed attention context into the bottom recurrent cell so decoding stays source-conditioned.
        x = torch.cat([token_repr, context], dim=-1)
        next_state = []
        for layer, cell in enumerate(self.cells):
            layer_state = cell(x, state[layer])
            next_state.append(layer_state)
            h_out = layer_state[0] if self.cell_type == "lstm" else layer_state
            x = self.dropout(h_out) if layer < self.num_layers - 1 else h_out

        step_features = torch.cat([self.dropout(h_out), context], dim=-1)
        return step_features, next_state, attn_weights


class Seq2Seq(nn.Module):
    """Sequence-to-sequence Franco-to-Arabic transliterator."""

    def __init__(self, src_vocab_size, tgt_vocab_size, cell_type="gru",
                 embedding_dim=128, hidden_dim=256, num_layers=1,
                 bidirectional=True, dropout=0.1, use_one_hot=False,
                 word_vocab_size=None, word_embedding_dim=64):
        super().__init__()
        if cell_type not in ENCODER_RNNS:
            raise ValueError("cell_type must be 'rnn', 'lstm', or 'gru'")

        self.config = {
            "src_vocab_size": src_vocab_size,
            "tgt_vocab_size": tgt_vocab_size,
            "cell_type": cell_type,
            "embedding_dim": embedding_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "bidirectional": bidirectional,
            "dropout": dropout,
            "use_one_hot": use_one_hot,
            "word_vocab_size": word_vocab_size,
            "word_embedding_dim": word_embedding_dim,
        }
        self.encoder = Encoder(
            src_vocab_size, embedding_dim, hidden_dim,
            cell_type=cell_type, num_layers=num_layers,
            bidirectional=bidirectional, dropout=dropout, use_one_hot=use_one_hot,
            word_vocab_size=word_vocab_size, word_embedding_dim=word_embedding_dim,
        )
        self.decoder = Decoder(
            tgt_vocab_size, embedding_dim, hidden_dim, self.encoder.output_dim,
            cell_type=cell_type, num_layers=num_layers,
            dropout=dropout, use_one_hot=use_one_hot,
        )

    def forward(self, source_ids, source_lengths, target_input_ids,
                source_word_ids=None, teacher_forcing_ratio=1.0):
        encoder_outputs, enc_state = self.encoder(source_ids, source_lengths, source_word_ids)
        enc_keys_T = self.decoder.attention.project_encoder(encoder_outputs)
        src_pad_mask = source_ids.eq(PAD_ID)
        state = self.decoder.init_state(enc_state)

        batch_size, target_steps = target_input_ids.shape
        if teacher_forcing_ratio >= 1.0:
            target_reprs = self.decoder._embed_seq(target_input_ids)
            step_features = []
            for step in range(target_steps):
                feat, state, _ = self.decoder.step_with_repr(
                    target_reprs[:, step], state, encoder_outputs, enc_keys_T, src_pad_mask
                )
                step_features.append(feat)
            return self.decoder.output_proj(torch.stack(step_features, dim=1))

        outputs = []
        current_token = target_input_ids[:, 0]
        for step in range(target_steps):
            if step > 0:
                if teacher_forcing_ratio <= 0.0:
                    current_token = logits.argmax(dim=-1)
                else:
                    use_gold = torch.rand(batch_size, device=source_ids.device) < teacher_forcing_ratio
                    current_token = torch.where(use_gold, target_input_ids[:, step], logits.argmax(dim=-1))

            token_repr = self.decoder._embed_step(current_token)
            feat, state, _ = self.decoder.step_with_repr(
                token_repr, state, encoder_outputs, enc_keys_T, src_pad_mask
            )
            logits = self.decoder.output_proj(feat)
            outputs.append(logits)

        return torch.stack(outputs, dim=1)

    def _banned_next_tokens(self, seq, no_repeat_ngram_size):
        if no_repeat_ngram_size <= 1 or len(seq) < no_repeat_ngram_size - 1:
            return ()
        prefix_len = no_repeat_ngram_size - 1
        prefix = tuple(seq[-prefix_len:])
        banned = []
        for idx in range(len(seq) - prefix_len):
            if tuple(seq[idx:idx + prefix_len]) == prefix:
                tok = seq[idx + prefix_len]
                if tok != EOS_ID:
                    banned.append(tok)
        return banned

    def _gather_state(self, state, parent_indices):
        if self.decoder.cell_type == "lstm":
            return [
                (h.index_select(0, parent_indices), c.index_select(0, parent_indices))
                for h, c in state
            ]
        return [s.index_select(0, parent_indices) for s in state]

    @staticmethod
    def _length_norm(score, length, length_penalty):
        return score / (((5.0 + length) / 6.0) ** length_penalty)

    def _generate_beam(self, encoder_outputs, enc_keys_T, src_pad_mask, batch_state,
                       max_steps, beam_size, length_penalty, no_repeat_ngram_size):
        batch_size = encoder_outputs.size(0)
        device = encoder_outputs.device
        vocab_size = self.decoder.vocab_size
        neg_inf = float("-inf")

        # Step 0 batched over [B] so each item's initial top-K beams start from distinct tokens.
        tok0 = torch.full((batch_size,), BOS_ID, dtype=torch.long, device=device)
        feat0, state0, _ = self.decoder.step_with_repr(
            self.decoder._embed_step(tok0), batch_state, encoder_outputs, enc_keys_T, src_pad_mask
        )
        log_probs0 = F.log_softmax(self.decoder.output_proj(feat0), dim=-1)
        log_probs0[:, [PAD_ID, BOS_ID, UNK_ID]] = neg_inf
        top_scores0, top_ids0 = torch.topk(log_probs0, beam_size, dim=-1)

        completed = [[] for _ in range(batch_size)]
        fallback_best = [None] * batch_size
        live_indices = []
        active_seqs = []
        live_scores = []

        for b, (scores_row, ids_row) in enumerate(zip(top_scores0.tolist(), top_ids0.tolist())):
            seqs_b, scores_b = [], []
            for score_val, tok_val in zip(scores_row, ids_row):
                if tok_val == EOS_ID:
                    completed[b].append((self._length_norm(score_val, 1, length_penalty), [EOS_ID]))
                else:
                    seqs_b.append([tok_val])
                    scores_b.append(score_val)
            if not seqs_b or max_steps == 1:
                if not completed[b]:
                    fallback_best[b] = seqs_b[0]
                continue
            live_indices.append(b)
            pad_slots = beam_size - len(seqs_b)
            active_seqs.append(seqs_b + [None] * pad_slots)
            live_scores.append(scores_b + [neg_inf] * pad_slots)

        if live_indices:
            live_t = torch.tensor(live_indices, dtype=torch.long, device=device)
            repeat_idx = live_t.repeat_interleave(beam_size)
            state = self._gather_state(state0, repeat_idx)
            enc_out = encoder_outputs.index_select(0, repeat_idx)
            keys = enc_keys_T.index_select(0, repeat_idx)
            pad_mask = src_pad_mask.index_select(0, repeat_idx)
            beam_scores = torch.tensor(live_scores, dtype=log_probs0.dtype, device=device)
            top_k = min(beam_size * 2, beam_size * vocab_size)

            for step in range(1, max_steps):
                num_live = len(live_indices)
                current = torch.tensor(
                    [seq[-1] if seq is not None else PAD_ID for seqs_b in active_seqs for seq in seqs_b],
                    dtype=torch.long,
                    device=device,
                )
                feat, state, _ = self.decoder.step_with_repr(
                    self.decoder._embed_step(current), state, enc_out, keys, pad_mask
                )
                step_log_probs = F.log_softmax(self.decoder.output_proj(feat), dim=-1)
                step_log_probs[:, [PAD_ID, BOS_ID, UNK_ID]] = neg_inf

                if no_repeat_ngram_size > 1 and step >= no_repeat_ngram_size - 1:
                    ban_rows, ban_toks = [], []
                    for i, seqs_b in enumerate(active_seqs):
                        for k_idx, seq in enumerate(seqs_b):
                            if seq is None:
                                continue
                            banned = self._banned_next_tokens(seq, no_repeat_ngram_size)
                            if banned:
                                row_id = i * beam_size + k_idx
                                ban_rows.extend([row_id] * len(banned))
                                ban_toks.extend(banned)
                    if ban_rows:
                        step_log_probs[ban_rows, ban_toks] = neg_inf

                cand_scores = (
                    beam_scores.unsqueeze(-1) + step_log_probs.view(num_live, beam_size, vocab_size)
                ).view(num_live, beam_size * vocab_size)
                top_vals, top_flat = torch.topk(cand_scores, top_k, dim=-1)

                new_live_indices = []
                new_active_seqs = []
                new_beam_scores = []
                gather_parents = []

                for i, (orig_b, vals_row, flats_row) in enumerate(
                    zip(live_indices, top_vals.tolist(), top_flat.tolist())
                ):
                    next_seqs_b, next_scores_b, next_parents_b = [], [], []
                    for score_val, flat_idx in zip(vals_row, flats_row):
                        if score_val == neg_inf:
                            break
                        beam_idx = flat_idx // vocab_size
                        tok_id = flat_idx % vocab_size
                        new_seq = [*active_seqs[i][beam_idx], tok_id]
                        if tok_id == EOS_ID:
                            norm = self._length_norm(score_val, len(new_seq), length_penalty)
                            completed[orig_b].append((norm, new_seq))
                        elif len(next_seqs_b) < beam_size:
                            next_seqs_b.append(new_seq)
                            next_scores_b.append(score_val)
                            next_parents_b.append(i * beam_size + beam_idx)

                    if not next_seqs_b:
                        if not completed[orig_b]:
                            fallback_best[orig_b] = active_seqs[i][0]
                        continue

                    done = step == max_steps - 1
                    if not done and len(completed[orig_b]) >= beam_size:
                        best_done = max(item[0] for item in completed[orig_b])
                        max_possible = self._length_norm(next_scores_b[0], max_steps, length_penalty)
                        if best_done >= max_possible:
                            done = True

                    if done:
                        fallback_best[orig_b] = next_seqs_b[0]
                        continue

                    pad_slots = beam_size - len(next_seqs_b)
                    new_live_indices.append(orig_b)
                    new_active_seqs.append(next_seqs_b + [None] * pad_slots)
                    new_beam_scores.append(next_scores_b + [neg_inf] * pad_slots)
                    gather_parents.extend(next_parents_b + [next_parents_b[0]] * pad_slots)

                if not new_live_indices:
                    break

                gather_t = torch.tensor(gather_parents, dtype=torch.long, device=device)
                state = self._gather_state(state, gather_t)
                if len(new_live_indices) != num_live:
                    new_live_t = torch.tensor(new_live_indices, dtype=torch.long, device=device)
                    new_repeat = new_live_t.repeat_interleave(beam_size)
                    enc_out = encoder_outputs.index_select(0, new_repeat)
                    keys = enc_keys_T.index_select(0, new_repeat)
                    pad_mask = src_pad_mask.index_select(0, new_repeat)
                beam_scores = torch.tensor(new_beam_scores, dtype=step_log_probs.dtype, device=device)
                live_indices = new_live_indices
                active_seqs = new_active_seqs

        best_sequences = []
        hit_limits = []
        for b in range(batch_size):
            if completed[b]:
                completed[b].sort(key=lambda item: item[0], reverse=True)
                best_sequences.append(completed[b][0][1])
                hit_limits.append(False)
            else:
                best_sequences.append(fallback_best[b])
                hit_limits.append(True)

        max_len = max(len(seq) for seq in best_sequences)
        out_tensor = torch.full((batch_size, max_len), PAD_ID, dtype=torch.long, device=device)
        for idx, seq in enumerate(best_sequences):
            out_tensor[idx, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        return out_tensor, torch.tensor(hit_limits, dtype=torch.bool, device=device)

    @torch.inference_mode()
    def generate(self, source_ids, source_lengths, source_word_ids=None, max_steps=None,
                 beam_size=1, length_penalty=0.8, no_repeat_ngram_size=0):
        """Greedy or beam-search decoding from <bos>; return predicted IDs and decode-limit flags."""
        if max_steps is None:
            max_steps = int(source_ids.size(1) * 2.0) + 20
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        if beam_size < 1:
            raise ValueError("beam_size must be at least 1")
        if length_penalty < 0:
            raise ValueError("length_penalty must be non-negative")

        self.eval()
        encoder_outputs, enc_state = self.encoder(source_ids, source_lengths, source_word_ids)
        enc_keys_T = self.decoder.attention.project_encoder(encoder_outputs)
        src_pad_mask = source_ids.eq(PAD_ID)
        state = self.decoder.init_state(enc_state)

        if beam_size > 1:
            return self._generate_beam(
                encoder_outputs, enc_keys_T, src_pad_mask, state,
                max_steps, beam_size, length_penalty, no_repeat_ngram_size,
            )

        batch_size = source_ids.size(0)
        current_token = source_ids.new_full((batch_size,), BOS_ID)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=source_ids.device)
        generated = []
        histories = [[] for _ in range(batch_size)] if no_repeat_ngram_size > 1 else None

        for _ in range(max_steps):
            token_repr = self.decoder._embed_step(current_token)
            feat, state, _ = self.decoder.step_with_repr(
                token_repr, state, encoder_outputs, enc_keys_T, src_pad_mask
            )
            logits = self.decoder.output_proj(feat)
            logits[:, [PAD_ID, BOS_ID, UNK_ID]] = float("-inf")
            if histories is not None:
                for b in range(batch_size):
                    if not finished[b]:
                        banned = self._banned_next_tokens(histories[b], no_repeat_ngram_size)
                        if banned:
                            logits[b, banned] = float("-inf")
            next_token = logits.argmax(dim=-1)
            next_token = torch.where(finished, PAD_ID, next_token)
            generated.append(next_token)
            if histories is not None:
                for b, tid in enumerate(next_token.tolist()):
                    if not finished[b]:
                        histories[b].append(tid)
            finished = finished | next_token.eq(EOS_ID)
            current_token = next_token
            if finished.all():
                break

        return torch.stack(generated, dim=1), ~finished
