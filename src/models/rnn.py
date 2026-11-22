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

        rnn_dropout = dropout if num_layers > 1 else 0.0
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

    @torch.inference_mode()
    def generate(self, source_ids, source_lengths, source_word_ids=None, max_steps=None):
        """Greedy decoding from <bos>; return predicted IDs and decode-limit flags."""
        if max_steps is None:
            max_steps = int(source_ids.size(1) * 2.0) + 20
        if max_steps < 1:
            raise ValueError("max_steps must be positive")

        self.eval()
        encoder_outputs, enc_state = self.encoder(source_ids, source_lengths, source_word_ids)
        enc_keys_T = self.decoder.attention.project_encoder(encoder_outputs)
        src_pad_mask = source_ids.eq(PAD_ID)
        state = self.decoder.init_state(enc_state)

        batch_size = source_ids.size(0)
        current_token = source_ids.new_full((batch_size,), BOS_ID)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=source_ids.device)
        generated = []

        for _ in range(max_steps):
            token_repr = self.decoder._embed_step(current_token)
            feat, state, _ = self.decoder.step_with_repr(
                token_repr, state, encoder_outputs, enc_keys_T, src_pad_mask
            )
            logits = self.decoder.output_proj(feat)
            logits[:, [PAD_ID, BOS_ID, UNK_ID]] = float("-inf")
            next_token = logits.argmax(dim=-1)
            next_token = torch.where(finished, PAD_ID, next_token)
            generated.append(next_token)
            finished = finished | next_token.eq(EOS_ID)
            current_token = next_token
            if finished.all():
                break

        return torch.stack(generated, dim=1), ~finished
