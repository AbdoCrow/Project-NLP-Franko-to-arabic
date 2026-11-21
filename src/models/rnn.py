"""A small encoder-decoder; choose a vanilla RNN, LSTM, or GRU for both sides."""

import math

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.tokenization import BOS, EOS, PAD, UNK


class Seq2Seq(nn.Module):
    def __init__(self, vocab_size, cell_type="rnn", embedding_dim=64, hidden_dim=128):
        super().__init__()
        cells = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}
        if cell_type not in cells:
            raise ValueError("cell_type must be 'rnn', 'lstm', or 'gru'")
        self.config = dict(vocab_size=vocab_size, cell_type=cell_type,
                           embedding_dim=embedding_dim, hidden_dim=hidden_dim)
        self.source_embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD)
        self.target_embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD)
        recurrent = cells[cell_type]
        self.encoder = recurrent(embedding_dim, hidden_dim, batch_first=True)
        self.decoder = recurrent(embedding_dim, hidden_dim, batch_first=True)
        self.output = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.Tanh(),
                                    nn.Linear(hidden_dim, vocab_size))

    def encode(self, source_ids, source_lengths):
        embedded = self.source_embedding(source_ids)
        packed = pack_padded_sequence(embedded, source_lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        packed_outputs, state = self.encoder(packed)
        outputs, _ = pad_packed_sequence(packed_outputs, batch_first=True,
                                         total_length=source_ids.size(1))
        return outputs, state

    def attend(self, decoder_outputs, encoder_outputs, source_padding):
        # Each output step can look back at every non-padding source position.
        scores = torch.bmm(decoder_outputs, encoder_outputs.transpose(1, 2))
        scores = scores / math.sqrt(encoder_outputs.size(-1))
        scores = scores.masked_fill(source_padding[:, None, :], float("-inf"))
        context = torch.bmm(scores.softmax(dim=-1), encoder_outputs)
        return self.output(torch.cat([decoder_outputs, context], dim=-1))

    def forward(self, source_ids, source_lengths, target_input_ids):
        encoder_outputs, state = self.encode(source_ids, source_lengths)
        decoder_outputs, _ = self.decoder(self.target_embedding(target_input_ids), state)
        return self.attend(decoder_outputs, encoder_outputs, source_ids.eq(PAD))

    @torch.inference_mode()
    def generate(self, source_ids, source_lengths, max_steps=4096):
        """Greedy decoding; return token IDs and flags for outputs without EOS."""
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.eval()
        encoder_outputs, state = self.encode(source_ids, source_lengths)
        padding = source_ids.eq(PAD)
        current = source_ids.new_full((source_ids.size(0), 1), BOS)
        finished = torch.zeros(source_ids.size(0), dtype=torch.bool, device=source_ids.device)
        generated = []
        for _ in range(max_steps):
            output, state = self.decoder(self.target_embedding(current), state)
            scores = self.attend(output, encoder_outputs, padding)[:, 0, :]
            scores[:, [PAD, BOS, UNK]] = float("-inf")
            next_ids = scores.argmax(dim=-1)
            next_ids = torch.where(finished, PAD, next_ids)
            generated.append(next_ids)
            finished = finished | next_ids.eq(EOS)
            current = next_ids[:, None]
            if finished.all():
                break
        return torch.stack(generated, dim=1), ~finished
