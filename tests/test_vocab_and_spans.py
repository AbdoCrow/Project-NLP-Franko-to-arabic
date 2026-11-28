"""Unit tests for Phase 3 vocabulary seeding, char-word alignment, and span lexicons."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.spans import (
    SPAN_CHAR,
    load_keep_terms,
    mask_paired_spans,
    mask_source_spans,
    mine_passthrough_lexicon,
    restore_spans,
)
from src.tokenization import BOS_ID, CORE_CHAR_SEEDS, EOS_ID, PAD_ID, UNK_ID, is_valid_vocab_char
from src.train import align_char_word_ids, build_streaming_vocabs


class VocabAndAlignmentTests(unittest.TestCase):
    def test_streaming_vocabs_seed_core_alphabets_and_reject_controls(self):
        with TemporaryDirectory() as tmp:
            train_path = Path(tmp) / "train.jsonl"
            rows = [
                {"ID": str(i), "part": 1, "Franco": "ana \u202B3ayez\u202C HTTP", "Egyptian": "أنا عايز HTTP"}
                for i in range(40)
            ]
            with train_path.open("w", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")

            src_v, tgt_v, word_v = build_streaming_vocabs(
                train_path, char_min_freq=25, word_min_freq=5, use_spans=True
            )
            # Core seeds (including rare braces and all Arabic letters) are always present.
            for ch in ("{", "}", "ؤ", "ظ", "ذ", "گ", "ڤ", "،", "؟", "٠", "ً"):
                self.assertIn(ch, src_v)
                self.assertIn(ch, tgt_v)
            self.assertIn(SPAN_CHAR, src_v)
            self.assertIn(SPAN_CHAR, tgt_v)
            self.assertIn(SPAN_CHAR, word_v)
            # Control / bidi characters are strictly excluded.
            self.assertNotIn("\u202B", src_v)
            self.assertNotIn("\u202C", src_v)
            self.assertTrue(all(is_valid_vocab_char(c) for c in CORE_CHAR_SEEDS))

    def test_align_char_word_ids_handles_punctuated_words_and_spans(self):
        word_vocab = {
            "<pad>": PAD_ID,
            "<unk>": UNK_ID,
            "<bos>": BOS_ID,
            "<eos>": EOS_ID,
            "el-gam3a": 4,
            "ana": 5,
            SPAN_CHAR: 6,
        }
        text = f'"Ana" el-gam3a, {SPAN_CHAR}:'
        ids = align_char_word_ids(text, word_vocab, add_eos=True)
        self.assertEqual(len(ids), len(text) + 1)
        # "Ana" -> word_vocab["ana"] == 5
        self.assertEqual(ids[:5], [5, 5, 5, 5, 5])
        # space -> PAD_ID
        self.assertEqual(ids[5], PAD_ID)
        # el-gam3a, -> word_vocab["el-gam3a"] == 4
        self.assertEqual(ids[6:15], [4] * 9)
        # SPAN_CHAR adjacent to ':' still maps directly to word_vocab[SPAN_CHAR] == 6
        span_pos = text.index(SPAN_CHAR)
        self.assertEqual(ids[span_pos], 6)
        self.assertEqual(ids[-1], PAD_ID)


class SpanAndLexiconTests(unittest.TestCase):
    def test_tier1_and_tier2_protect_paths_localhost_flags_and_snake_case(self):
        line = (
            "efta7 localhost:5173 w check saved_models/gru_v2_hybrid_384.pt "
            "b --preserve-english w user_id = 1234567"
        )
        # Competition default (Tier 1 only): protects localhost:5173, relative path, and number.
        masked_t1, spans_t1 = mask_source_spans(line, preserve_english=False)
        self.assertEqual(spans_t1, ["localhost:5173", "saved_models/gru_v2_hybrid_384.pt", "1234567"])
        restored_t1, ok_t1 = restore_spans(masked_t1, spans_t1)
        self.assertTrue(ok_t1)
        self.assertEqual(restored_t1, line)

        # Interactive demo mode (Tier 2): also protects CLI flags and snake_case identifiers.
        masked_t2, spans_t2 = mask_source_spans(line, preserve_english=True)
        self.assertEqual(
            spans_t2,
            ["localhost:5173", "saved_models/gru_v2_hybrid_384.pt", "--preserve-english", "user_id", "1234567"],
        )
        restored_t2, ok_t2 = restore_spans(masked_t2, spans_t2)
        self.assertTrue(ok_t2)
        self.assertEqual(restored_t2, line)

    def test_load_keep_terms_filters_franco_collisions_from_file_and_keeps_cli_overrides(self):
        with TemporaryDirectory() as tmp:
            terms_file = Path(tmp) / "terms.txt"
            terms_file.write_text(
                "# Demo English terms\nDocker\nel\nana\nbas\nRAM\nGraduation Project\n",
                encoding="utf-8",
            )
            terms = load_keep_terms(
                keep_terms="Python,bas",
                keep_terms_file=terms_file,
                base_terms=["HTTP"],
            )
            self.assertIn("HTTP", terms)
            self.assertIn("Docker", terms)
            self.assertIn("RAM", terms)
            self.assertIn("Graduation Project", terms)
            self.assertIn("Python", terms)
            # File-sourced Franco collisions blocked, explicit CLI override allowed.
            self.assertNotIn("el", terms)
            self.assertNotIn("ana", terms)
            self.assertIn("bas", terms)

    def test_mine_passthrough_lexicon_and_paired_masking(self):
        with TemporaryDirectory() as tmp:
            train_path = Path(tmp) / "train.jsonl"
            with train_path.open("w", encoding="utf-8") as stream:
                for i in range(60):
                    # Docker passes through 100%, laptop is transliterated 100%, el is a Franco word.
                    row = {
                        "ID": str(i),
                        "part": 1,
                        "Franco": f"el Docker 3ala el laptop ra2am {i}",
                        "Egyptian": f"الـ Docker على اللابتوب رقم {i}",
                    }
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")

            lexicon = mine_passthrough_lexicon(train_path, min_freq=50, min_rate=0.85)
            self.assertEqual(lexicon, ["Docker"])

            fr_m, eg_m, matched = mask_paired_spans(
                "el Docker sha3'al 3ala el laptop",
                "الـ Docker شغال على اللابتوب",
                extra_terms=lexicon,
            )
            self.assertEqual(matched, ["Docker"])
            self.assertEqual(fr_m, f"el {SPAN_CHAR} sha3'al 3ala el laptop")
            self.assertEqual(eg_m, f"الـ {SPAN_CHAR} شغال على اللابتوب")

    def test_kebab_case_packages_protected_while_franco_hyphen_prefixes_excluded(self):
        from src.lexicons import FRANCO_COLLISION_BLOCKLIST, FRANCO_HYPHEN_PREFIXES, is_english_word

        self.assertIn("el", FRANCO_HYPHEN_PREFIXES)
        self.assertIn("elly", FRANCO_COLLISION_BLOCKLIST)
        self.assertIn("gay", FRANCO_COLLISION_BLOCKLIST)
        self.assertFalse(is_english_word("elly"))
        self.assertFalse(is_english_word("gay"))
        self.assertFalse(is_english_word("lama"))
        self.assertTrue(is_english_word("charger"))
        self.assertTrue(is_english_word("receptionist"))
        self.assertTrue(is_english_word("rollback"))
        self.assertTrue(is_english_word("java"))

        text = (
            "ben langchain-openai w scikit-learn bas el-gam3a wel-beit bel-lel "
            "fel-lab lel-model be-shakl El-Tejareb w ba3d-keda w Re-ID"
        )
        _, spans = mask_source_spans(text, preserve_english=True)
        self.assertEqual(spans, ["langchain-openai", "scikit-learn", "Re-ID"])

    def test_preserve_english_words_merges_phrases_without_touching_franco(self):
        sentence_1 = (
            "Embare7 kont ba7awel a5alles el integration beta3et el LangGraph agent ma3 Hashem's retriever, "
            "bas kol ma a3mel test lel RAG pipeline a2abel edge case gedida, fa kont lazm a3mel debugging lel "
            "query rewriting w ashof leh the retrieval results mesh matching the conversation context, w fe nafs "
            "el wa2t Khaled kan byghayar fel memory interface, fa el state kan byeboz menna, w lama 3amalna merge "
            "lel branches la2ena en fe dependency conflicts ben langchain-openai w ba2y el packages, fa 2arrarna "
            "ne3mel a5er validation 3ala the entire pipeline before submitting anything."
        )
        _, spans_1 = mask_source_spans(sentence_1, preserve_english_words=True)
        self.assertEqual(
            spans_1,
            [
                "integration",
                "LangGraph agent",
                "retriever",
                "test",
                "RAG pipeline",
                "edge case",
                "debugging",
                "query rewriting",
                "the retrieval results",
                "matching the conversation context",
                "memory interface",
                "state",
                "merge",
                "branches",
                "dependency conflicts",
                "langchain-openai",
                "packages",
                "validation",
                "the entire pipeline before submitting anything",
            ],
        )

        # Regression test: charger/reception/rollback/credentials/chatbot/stale/incident stress sentence.
        sentence_2 = (
            "Kont nazl ageeb charger men el reception, fa la2et el security byes2alni leh ana wa2ef "
            "ganb el elevator mn se3et el sob7, oltelo ana aslan kont gay a3mel deployment lel production "
            "bas el CI pipeline 3amal rollback 3ashan wa7ed 3amel commit lel config file w neseel yeshil "
            "hardcoded credentials, el aghrab en lama fata7na el logs la2ena en el chatbot kan بيرد "
            "3ala questions men version adema lel rulebook, fa etla3 en the retriever cache kan stale "
            "w el query rewriting kan by7awel that rule le query ghalat 5ales, w fe nos el investigation "
            "el receptionist dakhala 2aletlna en el charger elly benedawar 3aleh kan ma3ana men el awel "
            "bas e7na 3amleen incident report 3aleh."
        )
        _, spans_2 = mask_source_spans(sentence_2, preserve_english_words=True)
        self.assertEqual(
            spans_2,
            [
                "charger",
                "reception",
                "security",
                "elevator",
                "deployment",
                "production",
                "CI pipeline",
                "rollback",
                "commit",
                "config file",
                "hardcoded credentials",
                "logs",
                "chatbot",
                "questions",
                "version",
                "rulebook",
                "the retriever cache",
                "stale",
                "query rewriting",
                "that rule",
                "query",
                "investigation",
                "receptionist",
                "charger",
                "incident report",
            ],
        )

        # Pure Franco sentences produce zero English-word spans.
        for franco_only in (
            "ana 3ayza aroo7 el gam3a",
            "enta 3amel eh?",
            "ana mesh fahma el mawdoo3",
            "momken tes3edny?",
            "kont gay men el bait lama shoft ahmed",
        ):
            _, empty_spans = mask_source_spans(franco_only, preserve_english_words=True)
            self.assertEqual(empty_spans, [])

    def test_augment_franco_covers_initial_2_drop_qaf_khaa_and_vowel_drop(self):
        import random
        from src.spans import augment_franco_for_training

        seen_variants = set()
        for seed in range(200):
            rng = random.Random(seed)
            out = augment_franco_for_training(
                f"2adema w nazel w 5alas {SPAN_CHAR}",
                f"قديمة ونازل وخلاص {SPAN_CHAR}",
                rng,
                prob=1.0,
            )
            self.assertIn(SPAN_CHAR, out)
            seen_variants.update(out.split())
        self.assertIn("adema", seen_variants)
        self.assertIn("qadema", seen_variants)
        self.assertIn("nazl", seen_variants)
        self.assertIn("khalas", seen_variants)


if __name__ == "__main__":
    unittest.main(verbosity=2)
