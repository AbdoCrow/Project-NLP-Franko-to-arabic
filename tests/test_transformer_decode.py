"""Decoding tests for src/models/transformer.TransformerSeq2Seq (cached steps, greedy, beam search)."""
import itertools
import unittest

import torch

from src.models import model_from_config
from src.models.transformer import TransformerSeq2Seq
from src.tokenization import BOS_ID, EOS_ID, PAD_ID, UNK_ID


def _tiny_model(seed=0, tgt_vocab=12, **kwargs):
    torch.manual_seed(seed)
    model = TransformerSeq2Seq(
        src_vocab_size=20, tgt_vocab_size=tgt_vocab, hidden_dim=16, nhead=2, num_layers=2,
        dim_ff=32, dropout=0.0, max_len=64, **kwargs)
    model.eval()
    return model


def _sources():
    src = torch.tensor(
        [
            [4, 5, 6, EOS_ID, PAD_ID, PAD_ID, PAD_ID],
            [7, 8, 9, 10, 11, 12, EOS_ID],
            [13, 14, 15, 16, EOS_ID, PAD_ID, PAD_ID],
            [17, 18, EOS_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID],
        ],
        dtype=torch.long,
    )
    return src, torch.tensor([4, 7, 5, 3], dtype=torch.long)


def _strip(row):
    return [tok for tok in row if tok != PAD_ID]


class TransformerDecodeTests(unittest.TestCase):
    def test_cached_step_matches_full_decode(self):
        model = _tiny_model()
        src, _ = _sources()
        target = torch.tensor(
            [[BOS_ID, 4, 5, 6, 7, 8], [BOS_ID, 9, 10, 11, 4, 5], [BOS_ID, 6, 6, 7, 8, 9], [BOS_ID, 5, 4, 5, 4, 5]],
            dtype=torch.long,
        )
        with torch.no_grad():
            memory, src_pad = model.encode(src)
            full = model.decode(target, memory, src_pad)
            cache = [None] * len(model.transformer.decoder.layers)
            for position in range(target.size(1)):
                step_logits, cache = model._decode_step(target[:, position], position, memory, src_pad, cache)
                self.assertTrue(torch.allclose(step_logits, full[:, position], atol=1e-5))

    def test_greedy_matches_uncached_argmax(self):
        model = _tiny_model(seed=3)
        src, lengths = _sources()
        blocked = [PAD_ID, BOS_ID, UNK_ID]
        with torch.no_grad():
            out, hit = model.generate(src, lengths, max_steps=12)
            memory, src_pad = model.encode(src)
            for b in range(src.size(0)):
                ys = torch.tensor([[BOS_ID]], dtype=torch.long)
                expected = []
                for _ in range(12):
                    logits = model.decode(ys, memory[b:b + 1], src_pad[b:b + 1])[0, -1]
                    logits[blocked] = float("-inf")
                    tok = int(logits.argmax())
                    expected.append(tok)
                    if tok == EOS_ID:
                        break
                    ys = torch.cat([ys, torch.tensor([[tok]])], dim=1)
                self.assertEqual(_strip(out[b].tolist()), expected)
                self.assertEqual(bool(hit[b]), expected[-1] != EOS_ID)

    def test_special_tokens_are_never_emitted(self):
        model = _tiny_model(seed=5)
        with torch.no_grad():
            model.out.bias[[PAD_ID, BOS_ID, UNK_ID]] = 50.0   # the raw model now prefers the blocked tokens
        src, lengths = _sources()
        for beam_size in (1, 3):
            out, _ = model.generate(src, lengths, max_steps=10, beam_size=beam_size)
            for row in out.tolist():
                body = row[: row.index(EOS_ID)] if EOS_ID in row else _strip(row)
                self.assertFalse({PAD_ID, BOS_ID, UNK_ID} & set(body))

    def test_batched_beam_matches_single_item_beam(self):
        model = _tiny_model(seed=7)
        src, lengths = _sources()
        batch_out, batch_hit = model.generate(
            src, lengths, max_steps=15, beam_size=4, length_penalty=0.8, no_repeat_ngram_size=3)
        for idx in range(src.size(0)):
            n = int(lengths[idx])
            single_out, single_hit = model.generate(
                src[idx:idx + 1, :n], lengths[idx:idx + 1], max_steps=15, beam_size=4,
                length_penalty=0.8, no_repeat_ngram_size=3)
            self.assertEqual(_strip(batch_out[idx].tolist()), _strip(single_out[0].tolist()))
            self.assertEqual(bool(batch_hit[idx]), bool(single_hit[0]))

    def test_wide_beam_finds_the_best_hypothesis(self):
        """With a beam wider than the search space, beam search must return the true optimum.

        Guards against stopping as soon as `beam` hypotheses have ended while a better one is still live.
        """
        tokens = [4, 5, 6]
        max_steps = 5
        blocked = [PAD_ID, BOS_ID, UNK_ID]
        src, lengths = _sources()
        for seed in range(4):
            model = _tiny_model(seed=seed, tgt_vocab=7)
            with torch.no_grad():
                model.out.bias[EOS_ID] = 1.5                   # make early endings attractive
                memory, src_pad = model.encode(src)
            for length_penalty in (0.0, 0.8):
                out, hit = model.generate(
                    src, lengths, max_steps=max_steps, beam_size=100, length_penalty=length_penalty)
                for b in range(src.size(0)):
                    best_score, best_seq = float("-inf"), None
                    for n in range(max_steps):
                        for body in itertools.product(tokens, repeat=n):
                            seq = list(body) + [EOS_ID]
                            target = torch.tensor([[BOS_ID, *body]], dtype=torch.long)
                            with torch.no_grad():
                                logp = model.decode(target, memory[b:b + 1], src_pad[b:b + 1])[0].log_softmax(-1)
                            logp[:, blocked] = float("-inf")
                            raw = sum(float(logp[i, tok]) for i, tok in enumerate(seq))
                            score = float(TransformerSeq2Seq._length_norm(raw, len(seq), length_penalty))
                            if score > best_score:
                                best_score, best_seq = score, seq
                    self.assertFalse(bool(hit[b]))
                    self.assertEqual(_strip(out[b].tolist()), best_seq)

    def test_no_repeat_ngram_is_applied(self):
        model = _tiny_model(seed=11)
        src, lengths = _sources()
        for beam_size in (1, 4):
            out, _ = model.generate(src, lengths, max_steps=30, beam_size=beam_size, no_repeat_ngram_size=2)
            for row in out.tolist():
                body = row[: row.index(EOS_ID)] if EOS_ID in row else _strip(row)
                bigrams = list(zip(body, body[1:]))
                self.assertEqual(len(bigrams), len(set(bigrams)))

    def test_generate_validates_arguments_and_source_length(self):
        model = _tiny_model()
        src, lengths = _sources()
        with self.assertRaises(ValueError):
            model.generate(src, lengths, beam_size=0)
        with self.assertRaises(ValueError):
            model.generate(src, lengths, beam_size=2, length_penalty=-0.1)
        too_long = torch.full((1, model.max_len + 1), 4, dtype=torch.long)
        with self.assertRaises(ValueError):
            model.generate(too_long, torch.tensor([model.max_len + 1]))

    def test_old_config_without_new_keys_builds_the_same_layout(self):
        old_config = {
            "model_type": "transformer", "src_vocab_size": 20, "tgt_vocab_size": 12, "hidden_dim": 16,
            "nhead": 2, "num_layers": 2, "dim_ff": 32, "dropout": 0.0, "word_vocab_size": 30, "max_len": 64,
        }
        model = model_from_config(old_config)
        self.assertEqual(len(model.transformer.decoder.layers), 2)
        self.assertEqual(model.word_emb.embedding_dim, 16)
        self.assertIsNone(model.word_proj)
        self.assertFalse(any(key.startswith("word_proj") for key in model.state_dict()))

    def test_decoder_depth_and_factorized_word_embedding(self):
        model = _tiny_model(word_vocab_size=30, num_decoder_layers=1, word_embedding_dim=8)
        self.assertEqual(len(model.transformer.encoder.layers), 2)
        self.assertEqual(len(model.transformer.decoder.layers), 1)
        self.assertEqual(model.word_emb.embedding_dim, 8)
        rebuilt = model_from_config(model.config)
        rebuilt.load_state_dict(model.state_dict())
        src, lengths = _sources()
        word_ids = torch.where(src == PAD_ID, torch.zeros_like(src), src + 1)
        out, _ = model.generate(src, lengths, source_word_ids=word_ids, max_steps=8)
        again, _ = rebuilt.eval().generate(src, lengths, source_word_ids=word_ids, max_steps=8)
        self.assertEqual(out.tolist(), again.tolist())


if __name__ == "__main__":
    unittest.main()
