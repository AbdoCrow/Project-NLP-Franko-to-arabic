"""Unit tests for Phase 2 normalization, multi-line alignment, deduplication, and slice evaluation."""

import csv
import gzip
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data import LEGACY_NORMALIZATION, load_split, prepare_data
from src.evaluate import evaluate_predictions, evaluate_slices
from src.examples import aligned_pairs, example_writer, iter_examples, write_record_examples
from src.preprocessing import (
    clean_dataset_pair,
    is_valid_length_ratio,
    normalize_arabic_orthography,
    normalize_franco_source,
    normalize_text,
    smart_lowercase_franco,
)
from src.spans import SPAN_CHAR
from src.train import prepare_full_splits, prepare_splits, verify_splits_disjoint


class NormalizationTests(unittest.TestCase):
    def test_clean_dataset_pair_preserves_text_punctuation_and_franco_digits(self):
        source, target, cases, rejection = clean_dataset_pair(
            "3amel😂eh 2026 #1 ©‼ ⁉️", "عامل إيه 2026 #1 ©‼ ⁉️",
        )
        self.assertEqual(source, "3amel eh 2026 #1 ©‼")
        self.assertEqual(target, "عامل إيه ٢٠٢٦ #١ ©‼")
        self.assertIn("emoji_in_franco", cases)
        self.assertFalse(rejection)

    def test_clean_dataset_pair_apostrophe_arabizi_and_persian_digits(self):
        source, target, cases, rejection = clean_dataset_pair(
            "3'er el-7'ara w 2'aseer w 3nd 3ml 7km el72", "غير الحرارة وقصير وعند عمل حكم الحق",
        )
        self.assertNotIn("source_number_without_target_digits", cases)
        self.assertFalse(rejection)

        _, target_num, cases_num, rej_num = clean_dataset_pair("ba3d 5 sneen", "بعد خمس سنين")
        self.assertIn("source_number_without_target_digits", cases_num)
        self.assertIn("number_mismatch", rej_num)
        self.assertEqual(target_num, "بعد خمس سنين")

        _, target_persian, _, rej_persian = clean_dataset_pair("ra2am 123", "رقم ۱۲۳")
        self.assertEqual(target_persian, "رقم ١٢٣")
        self.assertFalse(rej_persian)

    def test_clean_dataset_pair_number_consistency_and_noise_filters(self):
        # Valid numeric edge cases stay accepted.
        valid_pairs = [
            ("1/4/2017 w 1,000 w +200", "٠١/٠٤/٢٠١٧ و١٠٠٠ و+٢٠٠"),
            ("w 60 kaman w w40 w s1. leeh?", "و٦٠ كمان و٤٠ وس١. ليه؟"),
            ("|Kairnz, Ostralya| :) الـ".replace(" الـ", ""), "|كيرنز، أستراليا| :)"),
            ("3ala el-tari2", "على الـطريق"),
        ]
        for fr, eg in valid_pairs:
            _, _, _, rej = clean_dataset_pair(fr, eg)
            self.assertFalse(rej, f"Unexpectedly rejected valid pair: {fr!r} -> {eg!r} ({rej})")

        # Number mismatches (partial and reverse word-to-digit) are rejected.
        _, _, _, rej_partial = clean_dataset_pair(
            "towloh 3 kilo w feeh 4 7arat", "طوله ٣ كيلو وفيه أربع حارات",
        )
        self.assertIn("number_mismatch", rej_partial)

        _, _, _, rej_reverse = clean_dataset_pair(
            "hatklf l7ad meya mlyar", "حاتكلف لحد 100 مليار",
        )
        self.assertIn("number_mismatch", rej_reverse)
        self.assertIn("target_digits_without_source_number", rej_reverse)

        # Foreign scripts, dangling Franco URLs, HTML markup, international phones, and U+FFFD are rejected.
        for fr, eg, expected_reason in [
            ("elesm elyonany: Λαγωός", "الاسم اليوناني: Λαγωός", "foreign_script_letters"),
            ("el seeneyya: 生肖", "الصينية: 生肖", "foreign_script_letters"),
            ("el-taw3eya b-sרטן", "التوعية بسرطان", "foreign_script_letters"),
            ("Zwr 3la https://www.griefspeaks.org/ lma t7b", "زور عشان تتصل بناس", "url_or_email"),
            ("el-temthal <hona>.", "التمثال <هنا>.", "html_markup"),
            ("a &amp; b", "أ &amp; ب", "html_markup"),
            ("Telefon: +45 26293104", "تليفون: +45 26293104", "phone_number"),
            ("+201000000000 ksb n2a6", "كسب نقاط", "phone_number"),
            ("17 yanayer 2022", "١٧ يناير ٢٠\uFFFD22", "replacement_char_corrupted"),
        ]:
            _, _, _, rej = clean_dataset_pair(fr, eg)
            self.assertIn(expected_reason, rej, f"Expected {expected_reason} for {fr!r} -> {eg!r}, got {rej}")

    def test_smart_lowercase_and_franco_normalization(self):
        self.assertEqual(
            smart_lowercase_franco("Ana MSH 2ADER 'Salam El-Sisi elQahira El-asnAn"),
            "ana msh 2ader 'salam el-sisi elqahira el-asnan",
        )
        # Mid-word emphatic S/D/T/Z/H are preserved while non-emphatic mid-word capitals are lowercased.
        self.assertEqual(
            smart_lowercase_franco("wnqS wal'iDtraab ytTwr nZamk waltwHd 2rD wAyman"),
            "wnqS wal'iDtraab ytTwr nZamk waltwHd 2rD wayman",
        )
        # Arabic digits, punctuation, curly apostrophe/prime, and stray tashkeel/tatweel in Franco are normalized.
        self.assertEqual(
            normalize_franco_source("١٠ Febrayer ٢٠١٥، Ezayak؟ lـ 564 marar\u064Ba el3\u2019dam 7\u2032dret؛"),
            "10 febrayer 2015, ezayak? l 564 marara el3'dam 7'dret;",
        )

    def test_standalone_arabizi_digits_whitelisted_and_wiki_edit_stripped(self):
        # Standalone pure-digit Arabizi words pass ONLY when matching Arabic appears in target.
        for fr, eg in [
            ("3 el-ard w 3 tool", "ع الأرض وع طول"),
            ("el'ab3ad: 3: 12, 3: 5", "الأبعاد: ع: ١٢، ع: ٥"),
            ("film skoot 7 nswr", "فيلم سكوت ح نصور"),
            ("wygeboo 72 el-nas", "ويجيبوا حق الناس"),
            ("3andy 5 zay Saad", "وعندي أخ زي سعد"),
            ("76 el-ketab hena", "حط الكتاب هنا"),
            ("da 56 tawil", "ده خط طويل"),
            ("7\u2032dret el derasat", "أظهرت الدراسات"),
        ]:
            _, _, _, rej = clean_dataset_pair(fr, eg)
            self.assertFalse(rej, f"Should keep pure-digit Arabizi pair: {fr!r} -> {eg!r} ({rej})")

        # Same digits used as spelled-out numbers are still rejected.
        for fr, eg in [
            ("fe 3 tare2", "فيه تلات طرق"),
            ("ba3d 7 snyn", "بعد سبع سنين"),
            ("ba3d 5 sneen", "بعد خمس سنين"),
        ]:
            _, _, _, rej = clean_dataset_pair(fr, eg)
            self.assertIn("number_mismatch", rej)

        # Wikipedia [تعديل | تعديل المصدر] artifacts are stripped without dropping the pair.
        src, tgt, cases, rej = clean_dataset_pair(
            "El-maraje3[t3dyl | t3dyl almasdr]:",
            "المراجع[تعديل | تعديل المصدر]:",
        )
        self.assertFalse(rej)
        self.assertEqual(src, "el-maraje3:")
        self.assertEqual(tgt, "المراجع:")
        self.assertIn("wiki_edit_artifact_stripped", cases)

    def test_length_aware_ratio_preserves_short_phrases_and_drops_truncations(self):
        # Short Egyptian phrases stay valid even outside [0.55, 1.30].
        for fr, eg in [
            ("ok", "ماشي"),
            ("ty", "شكراً"),
            ("b2s6r", "باختصار"),
            ("Da amn?", "هل هذا آمن؟"),
            ("mol5asez", "ملخص"),
        ]:
            self.assertTrue(is_valid_length_ratio(fr, eg), f"Expected valid short pair: {fr!r} -> {eg!r}")

        # Severe truncations and misalignments are still rejected.
        for fr, eg in [
            ("FDA", "إدارة الأغذية والعقاقير"),
            ("Ana sha", "أنا شايف إن التعاون بين مصر والبنك الإسلامي للتنمية مهم جداً"),
            ("this source sentence is very long indeed", "قصير"),
        ]:
            self.assertFalse(is_valid_length_ratio(fr, eg), f"Expected invalid ratio: {fr!r} -> {eg!r}")

    def test_normalize_text_strips_invisibles_and_normalizes_compat_forms(self):
        raw = f"\u202B\uFEFFﬁle \uFEFB \u06CC\u06A9\u06C1 \u0671 جد\u064Bا m² {SPAN_CHAR}\u200F\\n  El-3alam  "
        cleaned = normalize_text(raw)
        self.assertEqual(cleaned, f"file لا يكه ا جداً m² {SPAN_CHAR} El-3alam")
        # Idempotent
        self.assertEqual(normalize_text(cleaned), cleaned)

    def test_normalize_text_preserves_arabic_orthography_tashkeel_and_tatweel(self):
        raw = "أحمد وإبراهيم وآدم على الـ GPU دائماً وكتابةً"
        self.assertEqual(normalize_text(raw), raw)

    def test_normalize_arabic_orthography_diagnostic_helper(self):
        raw = "أحمد وإبراهيم وآدم على الـ مدرسةٍ دائماً"
        self.assertEqual(
            normalize_arabic_orthography(raw, normalize_teh_marbuta=False),
            "احمد وابراهيم وادم علي ال مدرسة دائما",
        )
        self.assertEqual(
            normalize_arabic_orthography(raw, normalize_teh_marbuta=True),
            "احمد وابراهيم وادم علي ال مدرسه دائما",
        )


class AlignmentAndDedupTests(unittest.TestCase):
    def test_aligned_pairs_recovers_extra_blank_lines(self):
        franco = "Line one\n\nLine two\n\n\nLine three\n"
        egyptian = "السطر الأول\nالسطر الثاني\nالسطر الثالث"
        pairs = list(aligned_pairs(franco, egyptian, unit="line"))
        self.assertEqual(
            pairs,
            [
                ("Line one", "السطر الأول"),
                ("Line two", "السطر الثاني"),
                ("Line three", "السطر الثالث"),
            ],
        )

    def test_write_record_examples_marks_fallback_and_deduplicates_case_insensitively(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "examples.jsonl.gz"
            dev_sources = set()
            with example_writer(path) as stream:
                w_dev, s_dev = write_record_examples(
                    stream,
                    {"ID": "1", "Franco": "Ana 3ayez arou7\n\nEl gam3a", "Egyptian": "أنا عايز أروح\nالجامعة"},
                    unit="line",
                    dev_sources=dev_sources,
                    fold="dev",
                )
                w_tr1, s_tr1 = write_record_examples(
                    stream,
                    {"ID": "2", "Franco": "ana 3ayez arou7\nEl beit", "Egyptian": "أنا عايز أروح\nالبيت"},
                    unit="line",
                    dev_sources=dev_sources,
                    fold="train",
                )
                w_tr2, s_tr2 = write_record_examples(
                    stream,
                    {"ID": "3", "Franco": "l1\nl2\nl3", "Egyptian": "أ1\nأ2"},
                    unit="line",
                    dev_sources=dev_sources,
                    fold="train",
                )

            self.assertEqual((w_dev, s_dev), (2, 0))
            self.assertEqual((w_tr1, s_tr1), (1, 1))
            self.assertEqual((w_tr2, s_tr2), (1, 0))
            rows = list(iter_examples(path))
            self.assertEqual(len(rows), 4)
            self.assertFalse(rows[0].get("fallback", False))
            self.assertTrue(rows[-1].get("fallback", False))


class DataAndSplitPipelineTests(unittest.TestCase):
    def _write_csv(self, path, rows):
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["ID", "Franco", "Egyptian"])
            writer.writerows(rows)

    def test_prepare_data_groups_case_variants_and_supports_legacy_split(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "mini.csv"
            rows = [
                (str(i), f"Sentence number {i}\n\nSecond line {i}", f"جملة رقم {i}\nسطر تاني {i}")
                for i in range(1, 25)
            ]
            # Add case-variant duplicate of ID 1 + invisible/presentation form row.
            rows.append(("25", "sentence number 1\n\nsecond line 1", "جملة رقم 1\nسطر تاني 1"))
            rows.append(("26", "\u202B\uFEFB el salam 3aleikom", "لا السلام عليكم"))
            self._write_csv(csv_path, rows)

            # 1. Fresh split assigns case variants to the same fold.
            out_new = root / "out_new"
            report = prepare_data(csv_path, out_new, example_unit="line")
            saved_split = load_split(csv_path, out_new / "split.json")
            self.assertEqual(saved_split["assignments"]["1"], saved_split["assignments"]["25"])
            self.assertGreater(report["example_counts"]["train"], 0)
            self.assertGreater(report["example_counts"]["dev"], 0)

            # 2. Legacy split.json remains loadable even when upgraded normalize_text cleans row 26.
            out_legacy = root / "out_legacy"
            out_legacy.mkdir()
            legacy_split = dict(saved_split)
            legacy_split["normalization"] = LEGACY_NORMALIZATION
            (out_legacy / "split.json").write_text(json.dumps(legacy_split), encoding="utf-8")
            legacy_report = prepare_data(csv_path, out_legacy, example_unit="line")
            self.assertEqual(legacy_report["normalization"], LEGACY_NORMALIZATION)

    def test_course_noise_rules_apply_to_csv_and_token_exports(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "pairs.csv"
            first_pair = ("ana 3ayez 12/5/2026 👩‍👩‍👦?", "أنا عايز 12/5/2026 🇪🇬؟")
            rows = [
                (
                    "1",
                    "\n".join([first_pair[0], "felدرس", "el link", "5️⃣", "3ashan 7aga"]),
                    "\n".join([first_pair[1], "في الدرس", "افتح URL", "٥", "عشان حاجة"]),
                ),
                ("2", "ana 3ayez 12/5/2026?", "أنا عايز 12/5/2026؟"),
                ("3", "3awz\nكلمة", "عايز كلمة"),
                ("4", "2asdak 7aga", "قصدك حاجة"),
            ]
            rows += [(str(i), f"ra2am {i}", f"رقم {i}") for i in range(5, 60)]
            self._write_csv(csv_path, rows)
            output_dir = root / "prepared"
            report = prepare_data(csv_path, output_dir)

            records = []
            csv_rows = {}
            fold_sources = []
            for fold in ("train", "dev"):
                fold_records = list(iter_examples(output_dir / f"{fold}.examples.jsonl.gz"))
                records.extend(fold_records)
                fold_sources.append({tuple(token.lower() for token in row["source"]) for row in fold_records})
                with (output_dir / f"{fold}.csv").open(encoding="utf-8", newline="") as stream:
                    csv_rows.update({row["ID"]: row for row in csv.DictReader(stream)})

            self.assertFalse(fold_sources[0] & fold_sources[1])
            self.assertNotIn("3", csv_rows)
            self.assertEqual(csv_rows["4"]["Franco"], "2asdak 7aga")
            self.assertTrue(any("١٢/٥/٢٠٢٦؟" in row["target"] for row in records))
            self.assertTrue(any("12/5/2026?" in row["source"] for row in records))
            self.assertIn("3ashan 7aga", csv_rows["1"]["Franco"])
            self.assertNotIn("درس", csv_rows["1"]["Franco"])
            self.assertNotIn("URL", csv_rows["1"]["Egyptian"])
            self.assertNotIn("👩", csv_rows["1"]["Franco"])
            self.assertNotIn("🇪🇬", csv_rows["1"]["Egyptian"])
            audit = report["example_audit"]
            self.assertEqual(audit["rejected_examples"], 4)
            self.assertEqual(audit["rejection_reasons"]["arabic_letters_in_franco"]["examples"], 2)
            self.assertEqual(audit["rejection_reasons"]["latin_letters_in_egyptian"]["examples"], 1)
            self.assertEqual(audit["rejection_reasons"]["blank_after_cleaning"]["examples"], 1)

    def test_prepare_full_splits_filters_fallbacks_and_case_overlap(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_gz = root / "train.examples.jsonl.gz"
            dev_gz = root / "dev.examples.jsonl.gz"

            dev_records = [
                {"ID": "900", "part": 1, "source": ["Sabah", "el", "kheir", "<eos>"], "target": ["<bos>", "صباح", "الخير", "<eos>"]},
                {"ID": "901", "part": 1, "source": ["Ezayak", "ya", "sa7by", "<eos>"], "target": ["<bos>", "إزيك", "يا", "صاحبي", "<eos>"]},
            ]
            train_records = [
                # Case-variant duplicate of dev ID 900 -> must be excluded from train/val.
                {"ID": "10", "part": 1, "source": ["sabah", "el", "kheir", "<eos>"], "target": ["<bos>", "صباح", "الخير", "<eos>"]},
                # Fallback row -> skipped in train.
                {"ID": "11", "part": 1, "source": ["Fallback", "multi", "line", "row", "<eos>"], "target": ["<bos>", "سطر", "متعدد", "غير", "متطابق", "<eos>"], "fallback": True},
                # Bad ratio outlier (too short target) -> skipped in train.
                {"ID": "12", "part": 1, "source": ["this", "source", "sentence", "is", "very", "long", "indeed", "<eos>"], "target": ["<bos>", "قصير", "<eos>"]},
            ]
            # Add enough clean parent IDs so both val and train get populated.
            for idx in range(20, 80):
                train_records.append({
                    "ID": str(idx),
                    "part": 1,
                    "source": ["Ana", f"ra2am{idx}", "fel", "gam3a", "<eos>"],
                    "target": ["<bos>", "أنا", f"رقم{idx}", "في", "الجامعة", "<eos>"],
                })

            for path, recs in ((dev_gz, dev_records), (train_gz, train_records)):
                with gzip.open(path, "wt", encoding="utf-8") as stream:
                    for rec in recs:
                        stream.write(json.dumps(rec, ensure_ascii=False) + "\n")

            out_dir = root / "splits"
            report = prepare_full_splits(
                train_source=train_gz,
                dev_source=dev_gz,
                output_dir=out_dir,
                val_parent_ratio=0.25,
                num_shuffle_buckets=4,
            )
            self.assertEqual(report["stats"]["skipped_test_overlap"], 1)
            self.assertGreaterEqual(report["stats"]["train_skipped_ratio"], 1)
            self.assertEqual(report["verification"]["overlaps"]["train_vs_val_franco_texts"], 0)
            self.assertEqual(report["verification"]["overlaps"]["train_vs_test_franco_texts"], 0)

            # Injecting a case-variant overlap must fail verify_splits_disjoint.
            with (out_dir / "train.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"ID": "9999", "part": 1, "Franco": "SABAH EL KHEIR", "Egyptian": "صباح الخير"}) + "\n")
            with self.assertRaises(AssertionError):
                verify_splits_disjoint(out_dir / "train.jsonl", out_dir / "val.jsonl", out_dir / "test.jsonl")


class EvaluationSliceTests(unittest.TestCase):
    def test_evaluate_predictions_reports_raw_and_ortho_metrics(self):
        metrics = evaluate_predictions(
            ["احمد علي المدرسة"],
            ["أحمد على المدرسة"],
        )
        self.assertGreater(metrics["cer"], 0.0)
        self.assertEqual(metrics["exact_match"], 0.0)
        self.assertEqual(metrics["ortho_cer"], 0.0)
        self.assertEqual(metrics["ortho_wer"], 0.0)
        self.assertEqual(metrics["ortho_exact_match"], 1.0)

    def test_evaluate_slices_breaks_down_ratio_and_script_groups(self):
        records = [
            {"Franco": "ana 3ayez arou7 el gam3a", "Egyptian": "أنا عايز أروح الجامعة", "prediction": "أنا عايز أروح الجامعة"},
            {"Franco": "ده كلام عربي خالص", "Egyptian": "ده كلام عربي خالص", "prediction": "ده كلام عربي خالص"},
            {"Franco": "this is a very long misaligned franco sentence", "Egyptian": "قصير", "prediction": "قصير"},
        ]
        slices = evaluate_slices(records, min_ratio=0.50, max_ratio=1.35)
        self.assertEqual(slices["all"]["pairs"], 3)
        self.assertEqual(slices["ratio_clean"]["pairs"], 2)
        self.assertEqual(slices["ratio_outlier"]["pairs"], 1)
        self.assertEqual(slices["franco_clean"]["pairs"], 2)
        self.assertEqual(slices["arabic_in_franco"]["pairs"], 1)
        self.assertEqual(slices["all"]["cer"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
