"""Verification tests for beam length penalty, early-EOS detection, and span restoration."""

import csv
import inspect
import unittest
from pathlib import Path

import torch
from torch import nn

from src.models.rnn import Seq2Seq
from src.predict import _is_early_eos, load_model, predict_batch, predict_text
from src.spans import SPAN_CHAR
from src.tokenization import BOS_ID, EOS_ID, PAD_ID, UNK_ID

CHECKPOINT_PATH = Path("saved_models/gru_v2_hybrid_384.pt")
EXTRA_TEST_V2_PATH = Path("extra_test_v2.csv")


class _StubSeq2Seq(nn.Module):
    """Minimal deterministic decoder stub to test greedy fallback on beam failures."""

    def __init__(self, beam_tokens, greedy_tokens):
        super().__init__()
        self._dummy = nn.Parameter(torch.zeros(1))
        self.beam_tokens = beam_tokens
        self.greedy_tokens = greedy_tokens
        self.calls = []

    def generate(self, source_ids, source_lengths, source_word_ids=None, max_steps=None,
                 beam_size=1, length_penalty=0.8, no_repeat_ngram_size=0):
        self.calls.append((beam_size, length_penalty, source_ids.size(0)))
        seqs = self.greedy_tokens if beam_size == 1 else self.beam_tokens
        max_len = max(len(s) for s in seqs)
        out = torch.full((len(seqs), max_len), PAD_ID, dtype=torch.long)
        for idx, seq in enumerate(seqs):
            out[idx, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        return out, torch.zeros(len(seqs), dtype=torch.bool)


class DecodingUnitTests(unittest.TestCase):
    def test_generate_default_length_penalty_and_validation(self):
        sig = inspect.signature(Seq2Seq.generate)
        self.assertAlmostEqual(sig.parameters["length_penalty"].default, 0.8)

        model = Seq2Seq(src_vocab_size=16, tgt_vocab_size=16, embedding_dim=8, hidden_dim=8)
        src = torch.tensor([[4, 5, EOS_ID]], dtype=torch.long)
        lengths = torch.tensor([3], dtype=torch.long)
        with self.assertRaises(ValueError):
            model.generate(src, lengths, beam_size=2, length_penalty=-0.1)

    def test_length_norm_penalizes_short_beams_when_positive(self):
        short_norm = Seq2Seq._length_norm(-8.65, 16, 0.8)
        long_norm = Seq2Seq._length_norm(-10.92, 97, 0.8)
        self.assertGreater(long_norm, short_norm)

        short_raw = Seq2Seq._length_norm(-8.65, 16, 0.0)
        long_raw = Seq2Seq._length_norm(-10.92, 97, 0.0)
        self.assertGreater(short_raw, long_raw)

    def test_early_eos_heuristic(self):
        long_src = "fa 2olt le Ahmed enna lazem ne2aren el predictions bel references"
        self.assertTrue(_is_early_eos(long_src, "فقلت لأحمد إننا", hit_cap=False))
        self.assertFalse(_is_early_eos(long_src, "فقلت لأحمد إننا", hit_cap=True))
        self.assertFalse(_is_early_eos(SPAN_CHAR, SPAN_CHAR, hit_cap=False))
        self.assertFalse(_is_early_eos("msh", "مش", hit_cap=False))
        self.assertTrue(_is_early_eos("salam", "", hit_cap=False))

    def test_greedy_fallback_rescues_truncated_and_span_dropped_chunk(self):
        src_vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID, "<bos>": BOS_ID, "<eos>": EOS_ID, SPAN_CHAR: 4}
        tgt_vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID, "<bos>": BOS_ID, "<eos>": EOS_ID, "أ": 4, " ": 5, SPAN_CHAR: 6}

        # Beam emits a short stub missing SPAN_CHAR; greedy emits full length + SPAN_CHAR.
        beam_stub = [4, 4, 4, EOS_ID]
        greedy_full = [4] * 30 + [5, 6, EOS_ID]
        model = _StubSeq2Seq([beam_stub], [greedy_full])

        text = "fa 2olt le Ahmed enna lazem ne7seb CER fel a5er 3ashan ne3raf"
        result = predict_text(
            text, model, src_vocab, tgt_vocab,
            use_spans=True, preserve_english=True, beam_size=4, length_penalty=0.0,
        )
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(model.calls[0][0], 4)
        self.assertEqual(model.calls[1][0], 1)
        self.assertFalse(result["early_eos_detected"])
        self.assertFalse(result["span_mismatch"])
        self.assertIn("CER", result["text"])

    def test_batched_beam_matches_single_item_beam_for_gru_and_lstm(self):
        for cell_type in ("gru", "lstm"):
            with self.subTest(cell_type=cell_type):
                torch.manual_seed(7)
                model = Seq2Seq(
                    src_vocab_size=24,
                    tgt_vocab_size=24,
                    cell_type=cell_type,
                    embedding_dim=12,
                    hidden_dim=16,
                    num_layers=2,
                    dropout=0.0,
                )
                model.eval()
                src = torch.tensor(
                    [
                        [4, 5, 6, EOS_ID, PAD_ID, PAD_ID, PAD_ID],
                        [7, 8, 9, 10, 11, 12, EOS_ID],
                        [13, 14, 15, 16, EOS_ID, PAD_ID, PAD_ID],
                        [17, 18, EOS_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID],
                    ],
                    dtype=torch.long,
                )
                lengths = torch.tensor([4, 7, 5, 3], dtype=torch.long)

                batch_out, batch_caps = model.generate(
                    src, lengths, max_steps=15, beam_size=4, length_penalty=0.8, no_repeat_ngram_size=3
                )
                for idx in range(src.size(0)):
                    item_len = lengths[idx:idx + 1]
                    single_out, single_cap = model.generate(
                        src[idx:idx + 1, :int(item_len.item())],
                        item_len,
                        max_steps=15,
                        beam_size=4,
                        length_penalty=0.8,
                        no_repeat_ngram_size=3,
                    )
                    b_seq = [t for t in batch_out[idx].tolist() if t != PAD_ID]
                    s_seq = [t for t in single_out[0].tolist() if t != PAD_ID]
                    self.assertEqual(b_seq, s_seq)
                    self.assertEqual(bool(batch_caps[idx]), bool(single_cap[0]))


@unittest.skipUnless(
    CHECKPOINT_PATH.exists() and EXTRA_TEST_V2_PATH.exists(),
    "Requires trained GRU v2 checkpoint and extra_test_v2.csv",
)
class CheckpointInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = "cuda" if torch.cuda.is_available() else "cpu"
        cls.model, cls.src_vocab, cls.tgt_vocab, cls.tok_name, cls.saved = load_model(
            CHECKPOINT_PATH, cls.device
        )
        cls.src_word_vocab = cls.saved.get("src_word_vocab")
        cls.use_spans = cls.saved.get("use_spans", False)
        with EXTRA_TEST_V2_PATH.open("r", encoding="utf-8-sig", newline="") as stream:
            cls.rows = list(csv.DictReader(stream))
        cls.long_failing_text = cls.rows[14]["Franco"]

    def _predict(self, text, **kwargs):
        return predict_text(
            text,
            self.model,
            self.src_vocab,
            self.tgt_vocab,
            self.tok_name,
            src_word_vocab=self.src_word_vocab,
            use_spans=self.use_spans,
            preserve_english=True,
            **kwargs,
        )

    def test_reproduced_800_char_input_across_decode_settings(self):
        configs = [
            ("default_beam4_lp08", dict(chunk_chars=180, beam_size=4, length_penalty=0.8)),
            ("greedy_beam1", dict(chunk_chars=180, beam_size=1)),
            ("small_chunk_beam4_lp08", dict(chunk_chars=100, beam_size=4, length_penalty=0.8)),
            ("adversarial_lp0_fallback", dict(chunk_chars=180, beam_size=4, length_penalty=0.0)),
        ]
        for label, kwargs in configs:
            with self.subTest(config=label):
                result = self._predict(self.long_failing_text, **kwargs)
                self.assertFalse(result["hit_decode_limit"])
                self.assertFalse(result["early_eos_detected"])
                self.assertFalse(result["span_mismatch"])
                for expected_span in ("CUDA", "RuntimeError", "GRU", "CER", "WER"):
                    self.assertIn(expected_span, result["text"])

    def test_extra_test_v2_zero_truncations_and_full_span_restoration(self):
        preds = predict_batch(
            [row["Franco"] for row in self.rows],
            self.model,
            self.src_vocab,
            self.tgt_vocab,
            self.tok_name,
            src_word_vocab=self.src_word_vocab,
            chunk_chars=180,
            use_spans=self.use_spans,
            preserve_english=True,
            beam_size=4,
            length_penalty=0.8,
        )
        self.assertEqual(len(preds), len(self.rows))
        for idx, pred in enumerate(preds):
            with self.subTest(row=idx + 1):
                self.assertFalse(pred["hit_decode_limit"])
                self.assertFalse(pred["early_eos_detected"])
                self.assertFalse(pred["span_mismatch"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
