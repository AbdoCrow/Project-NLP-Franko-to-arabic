"""Verification tests for beam length penalty, early-EOS detection, and span restoration."""

import csv
import inspect
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from src.models.rnn import Seq2Seq
from src.predict import (
    _is_early_eos,
    load_model,
    postprocess_arabic_prediction,
    predict_batch,
    predict_text,
)
from src.spans import SPAN_CHAR
from src.tokenization import BOS_ID, EOS_ID, PAD_ID, UNK_ID
from src.train import NUM_WORD_TOKEN, fit_streaming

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

    def test_predict_text_and_batch_respect_normalize_franco_flag(self):
        chars = "abcdefghijklmnopqrstuvwxyzSDTZH0123456789 ',?."
        src_vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID, "<bos>": BOS_ID, "<eos>": EOS_ID}
        for ch in chars:
            src_vocab[ch] = len(src_vocab)
        src_itos = {idx: ch for ch, idx in src_vocab.items()}
        tgt_vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID, "<bos>": BOS_ID, "<eos>": EOS_ID, "أ": 4}

        class _RecordingStub(nn.Module):
            def __init__(self):
                super().__init__()
                self._dummy = nn.Parameter(torch.zeros(1))
                self.seen_inputs = []

            def generate(self, source_ids, source_lengths, source_word_ids=None, **kwargs):
                for seq, length in zip(source_ids.tolist(), source_lengths.tolist()):
                    decoded = "".join(src_itos.get(tok, "?") for tok in seq[: length - 1])
                    self.seen_inputs.append(decoded)
                out = torch.tensor([[4, EOS_ID]] * source_ids.size(0), dtype=torch.long)
                return out, torch.zeros(source_ids.size(0), dtype=torch.bool)

        stub = _RecordingStub()
        raw = "Ana wnqS ١٠ Febrayer، 3\u2019er 😊؟"
        predict_text(raw, stub, src_vocab, tgt_vocab, normalize_franco=True)
        self.assertEqual(stub.seen_inputs[-1], "ana wnqS 10 febrayer, 3'er ?")

        predict_text("3amel😂eh؟", stub, src_vocab, tgt_vocab, normalize_franco=True)
        self.assertEqual(stub.seen_inputs[-1], "3amel eh?")

        # Emoji-only input with normalize_franco=True returns empty string cleanly without crashing.
        empty_res = predict_text("😂😂", stub, src_vocab, tgt_vocab, normalize_franco=True)
        self.assertEqual(empty_res["text"], "")

        # Batch inference with normalize_franco=True normalizes every item and handles emoji-only rows.
        batch_res = predict_batch(["Ana 3ayez 😊", "😂😂"], stub, src_vocab, tgt_vocab, normalize_franco=True)
        self.assertEqual(len(batch_res), 2)
        self.assertEqual(stub.seen_inputs[-1], "ana 3ayez")
        self.assertEqual(batch_res[1]["text"], "")

        # Legacy mode (normalize_franco=False) leaves uppercase untouched.
        predict_text("SDTZH", stub, src_vocab, tgt_vocab, normalize_franco=False)
        self.assertEqual(stub.seen_inputs[-1], "SDTZH")

    def test_postprocess_q5_q6_double_spaces_and_newline_preservation(self):
        # Q5/Q6 post-processing: Arabic-Indic digits, comma-numbers -> ،, decimal dot kept, %->٪, ?->؟, ;->؛, quotes/tashkeel/tatweel kept.
        raw_out = '  السعر  1,250,000  (50%)?  \n\n  3.75  "مُحَمَّد"  \'مـــرحبا\';  تمام,  '
        self.assertEqual(
            postprocess_arabic_prediction(raw_out),
            'السعر ١،٢٥٠،٠٠٠ (٥٠٪)؟\n\n٣.٧٥ "مُحَمَّد" \'مـــرحبا\'؛ تمام،',
        )

        # predict_text preserves exact \n and empty lines (Q4/Q9/Q12) and fixes double spaces across chunks.
        src_vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID, "<bos>": BOS_ID, "<eos>": EOS_ID, SPAN_CHAR: 4}
        for ch in "abcdefghijklmnopqrstuvwxyz0123456789 .,:?%":
            src_vocab[ch] = len(src_vocab)
        tgt_vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID, "<bos>": BOS_ID, "<eos>": EOS_ID, SPAN_CHAR: 4}
        for ch in "سلام50%  ,?123.4":
            if ch not in tgt_vocab:
                tgt_vocab[ch] = len(tgt_vocab)

        seq_line1 = [tgt_vocab[c] for c in "سلام  50%?"] + [EOS_ID]
        seq_line3 = [tgt_vocab[c] for c in "1,234.5"] + [EOS_ID]
        stub = _StubSeq2Seq([seq_line1, seq_line3], [seq_line1, seq_line3])
        res = predict_text("salam 50%?\n\n1,234.5", stub, src_vocab, tgt_vocab, beam_size=1)
        self.assertEqual(res["text"], "سلام ٥٠٪؟\n\n١،٢٣٤.٥")

        # Protected spans (interactive demo mode) stay untouched by Q5/Q6 while Arabic text is post-processed.
        span_seq = [tgt_vocab[c] for c in "سلام  "] + [SPAN_CHAR_ID := tgt_vocab[SPAN_CHAR]] + [tgt_vocab[c] for c in " 50%?"] + [EOS_ID]
        span_stub = _StubSeq2Seq([span_seq], [span_seq])
        span_res = predict_text(
            "salam localhost:5173 50%?",
            span_stub,
            src_vocab,
            tgt_vocab,
            use_spans=True,
            preserve_english=True,
            beam_size=1,
        )
        self.assertEqual(span_res["text"], "سلام localhost:5173 ٥٠٪؟")

    def test_fit_streaming_option_c_smoke_saves_num_token_and_normalize_franco(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_path = root / "train.jsonl"
            val_path = root / "val.jsonl"
            best_ckpt = root / "best.pt"
            latest_ckpt = root / "latest.pt"

            rows = [
                {"ID": str(i), "part": 1, "Franco": f"ana 3andy {2000 + i} w 7km bokra", "Egyptian": f"أنا عندي {2000 + i} وحكم بكرة"}
                for i in range(24)
            ]
            for path in (train_path, val_path):
                with path.open("w", encoding="utf-8") as stream:
                    for row in rows:
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")

            fit_streaming(
                train_path=train_path,
                val_path=val_path,
                test_path=None,
                shared_test_path=None,
                checkpoint_path=best_ckpt,
                latest_path=latest_ckpt,
                epochs=1,
                chunk_size=24,
                eval_every_chunks=1,
                val_monitor_size=8,
                batch_size=8,
                hidden_dim=16,
                num_layers=1,
                embedding_dim=8,
                word_embedding_dim=8,
                char_min_freq=1,
                word_min_freq=1,
                word_max_size=64,
                use_spans=False,
                augment_arabizi=True,
                aug_prob=0.5,
                max_chunks=1,
                skip_test_eval=True,
            )

            for ckpt_path in (best_ckpt, latest_ckpt):
                model, src_v, tgt_v, tok_name, saved = load_model(ckpt_path, "cpu")
                self.assertFalse(saved["use_spans"])
                self.assertTrue(saved["normalize_franco"])
                self.assertIn(NUM_WORD_TOKEN, saved["src_word_vocab"])
                pred = predict_text(
                    "Ana 3andy 99999 bokraaaa 😊",
                    model, src_v, tgt_v, tok_name,
                    src_word_vocab=saved["src_word_vocab"],
                    use_spans=saved["use_spans"],
                    normalize_franco=saved["normalize_franco"],
                    beam_size=1,
                )
                self.assertIn("text", pred)

    def test_v5_residual_conv_multihead_bigru_with_ngrams_meta_and_ema_smoke(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_path = root / "train.jsonl"
            val_path = root / "val.jsonl"
            best_ckpt = root / "v5_best.pt"
            latest_ckpt = root / "v5_latest.pt"

            rows = [
                {
                    "ID": str(i),
                    "part": 1,
                    "Franco": f"- Portsaid w bel-markez {2000 + i} daw' 3'er 50%!",
                    "Egyptian": f"- بورسعيد وبالمركز {2000 + i} ضوء غير ٥٠٪!",
                }
                for i in range(24)
            ]
            for path in (train_path, val_path):
                with path.open("w", encoding="utf-8") as stream:
                    for row in rows:
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")

            fit_streaming(
                train_path=train_path,
                val_path=val_path,
                test_path=None,
                shared_test_path=None,
                checkpoint_path=best_ckpt,
                latest_path=latest_ckpt,
                epochs=1,
                chunk_size=24,
                eval_every_chunks=1,
                val_monitor_size=8,
                batch_size=8,
                hidden_dim=16,
                num_layers=2,
                embedding_dim=8,
                word_embedding_dim=8,
                char_min_freq=1,
                word_min_freq=1,
                word_max_size=64,
                use_spans=False,
                use_char_ngrams=True,
                ngram_min_freq=1,
                ngram_max_size=128,
                ngram_embedding_dim=8,
                use_char_meta=True,
                char_meta_dim=8,
                conv_frontend=True,
                residual_layers=True,
                num_attn_heads=4,
                ema_decay=0.99,
                max_tokens_per_batch=1024,
                max_chunks=1,
                skip_test_eval=True,
            )

            model, src_v, tgt_v, tok_name, saved = load_model(best_ckpt, "cpu")
            self.assertIn("src_ngram_vocab", saved)
            self.assertTrue(saved.get("use_char_meta"))
            self.assertTrue(saved["config"].get("conv_frontend"))
            self.assertTrue(saved["config"].get("residual_layers"))
            self.assertEqual(saved["config"].get("num_attn_heads"), 4)
            pred = predict_text(
                "- Portsaid bel-markez 2026!\n\n- Ahlan 50%?",
                model, src_v, tgt_v, tok_name,
                src_word_vocab=saved["src_word_vocab"],
                src_ngram_vocab=saved["src_ngram_vocab"],
                use_char_meta=saved["use_char_meta"],
                normalize_franco=saved["normalize_franco"],
                apply_smart_lowercase=saved.get("apply_smart_lowercase", saved["normalize_franco"]),
                beam_size=2,
            )
            self.assertIn("\n\n", pred["text"])

            # Non-skip evaluation path must also work cleanly with v5 ngram + char-meta features!
            test_path = root / "dev_segments.jsonl"
            shared_path = root / "shared_test.jsonl"
            for path in (test_path, shared_path):
                with path.open("w", encoding="utf-8") as stream:
                    for row in rows[:6]:
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            report = fit_streaming(
                train_path=train_path,
                val_path=val_path,
                test_path=test_path,
                shared_test_path=shared_path,
                checkpoint_path=best_ckpt,
                latest_path=latest_ckpt,
                epochs=1,
                chunk_size=24,
                eval_every_chunks=1,
                val_monitor_size=8,
                batch_size=8,
                hidden_dim=16,
                num_layers=2,
                embedding_dim=8,
                word_embedding_dim=8,
                char_min_freq=1,
                word_min_freq=1,
                word_max_size=64,
                use_spans=False,
                use_char_ngrams=True,
                ngram_min_freq=1,
                ngram_max_size=128,
                ngram_embedding_dim=8,
                use_char_meta=True,
                char_meta_dim=8,
                conv_frontend=True,
                residual_layers=True,
                num_attn_heads=4,
                ema_decay=0.999,
                max_chunks=None,
                skip_test_eval=False,
            )
            self.assertIn("shared_2k_test", report)
            self.assertIn("full_test", report)

    def test_ema_warmup_and_predict_dash_chunking_parity(self):
        from src.predict import split_into_chunks
        from src.train import ModelEMA

        # EMA warmup ramps smoothly from 2/11 toward target decay and persists num_updates.
        m = nn.Linear(4, 2, bias=False)
        with torch.no_grad():
            m.weight.zero_()
        ema = ModelEMA(m, decay=0.999)
        with torch.no_grad():
            m.weight.fill_(1.0)
        ema.update(m)
        self.assertEqual(ema.num_updates, 1)
        self.assertAlmostEqual(ema.effective_decay(), 2.0 / 11.0, places=6)
        # First update moves ~81.8% toward trained weights instead of 0.1%!
        self.assertAlmostEqual(float(ema.shadow["weight"].mean().item()), 9.0 / 11.0, places=5)
        state = ema.state_dict()
        ema2 = ModelEMA(m, decay=0.5)
        ema2.load_state_dict(state)
        self.assertEqual(ema2.num_updates, 1)
        self.assertAlmostEqual(ema2.decay, 0.999)

        # split_into_chunks splits at inline " - " dialogue boundaries without breaking hyphenated words.
        dialogue = "- Ana raye7 bel-markez delwa2ty - W ana kaman gay ma3ak bokra - Tamam yalla beena"
        chunks = split_into_chunks(dialogue, max_chars=40)
        self.assertEqual(
            chunks,
            [
                "- Ana raye7 bel-markez delwa2ty",
                "- W ana kaman gay ma3ak bokra",
                "- Tamam yalla beena",
            ],
        )
        self.assertEqual(" ".join(chunks), dialogue)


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
