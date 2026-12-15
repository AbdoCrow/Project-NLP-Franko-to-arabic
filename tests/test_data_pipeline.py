"""Unit tests for Phase 2 normalization, multi-line alignment, deduplication, and slice evaluation."""

import csv
import gzip
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data import LEGACY_NORMALIZATION, load_split, prepare_data
from src.data_audit import ExampleAudit
from src.evaluate import evaluate_predictions, evaluate_slices
from src.examples import (
    aligned_pairs,
    collect_record_examples,
    example_writer,
    iter_examples,
    split_aligned_sentences,
    split_sentences,
    write_record_examples,
)
from src.preprocessing import (
    _ANY_NUMBER,
    _STANDALONE_NUMBER,
    clean_dataset_pair,
    compute_length_ratio_bounds,
    has_extra_arabic_sentences,
    is_valid_length_ratio,
    normalize_arabic_orthography,
    normalize_arabic_target,
    normalize_franco_source,
    normalize_text,
    remove_matched_arabic_from_franco,
    remove_matched_latin_from_egyptian,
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

    def test_q5_q6_q7_q3_q8_target_normalization(self):
        # Q5/Q6: Arabic-Indic digits, comma-separated numbers -> ،, decimal dot kept, %->٪, ?->؟, ,->،, ;->؛.
        # Q7: " and ' quotes unchanged. Q3/Q8: tashkeel, tatweel, Alef/Ya/Ta Marbuta preserved.
        src, tgt, cases, rej = clean_dataset_pair(
            'el-meeting fe 2026: 1,250,000 w 3.75 w 50%? ah, "tab"; \'ya\' mohammed!',
            'الميتينج في 2026: 1,250,000 و 3.75 و 50%? اه, "طب"; \'يا\' مُحَمَّد مـــرحبـــا إيه آه ى ة ه!',
        )
        self.assertFalse(rej)
        self.assertEqual(
            tgt,
            'الميتينج في ٢٠٢٦: ١،٢٥٠،٠٠٠ و ٣.٧٥ و ٥٠٪؟ اه، "طب"؛ \'يا\' مُحَمَّد مـــرحبـــا إيه آه ى ة ه!',
        )
        self.assertIn("ascii_punct_normalized_in_egyptian", cases)
        # Q1: Transliterated English (meeting -> ميتينج) stays intact.
        self.assertIn("el-meeting", src)
        self.assertIn("الميتينج", tgt)
        # Newline-preserving target normalization collapses double spaces without removing \n or empty lines.
        self.assertEqual(
            normalize_arabic_target("  سعره  1,500  (50%)?  \n\n  3.75  جنيه; تمام,  ", preserve_newlines=True),
            "سعره ١،٥٠٠ (٥٠٪)؟\n\n٣.٧٥ جنيه؛ تمام،",
        )

    def test_paired_script_removal_rescues_matched_and_rejects_unmatched_or_glued(self):
        # Standalone Arabic word in Franco matching Arabic target is stripped from both sides.
        stats = {}
        src, tgt, cases, rej = clean_dataset_pair(
            "el talaab دول byeshtaghalo fe اكتوبر 3ala el-mashroo3",
            "الطلاب دول بيشتغلوا في أكتوبر على المشروع",
            stats=stats,
        )
        self.assertFalse(rej)
        self.assertEqual(src, "el talaab byeshtaghalo fe 3ala el-mashroo3")
        self.assertEqual(tgt, "الطلاب بيشتغلوا في على المشروع")
        self.assertIn("arabic_words_stripped_from_franco", cases)
        self.assertEqual(stats["arabic_words_removed"], 2)

        # Glued hybrid (felدرس / khلال) and whole-Arabic Franco remain rejected.
        for bad_fr, bad_eg in [
            ("felدرس dah mohem", "في الدرس ده مهم"),
            ("khلال el-shahr dah", "خلال الشهر ده"),
            ("ده كلام عربي كامل في العمود الغلط", "ده كلام عربي كامل في العمود الغلط"),
        ]:
            _, _, _, bad_rej = clean_dataset_pair(bad_fr, bad_eg)
            self.assertIn("arabic_letters_in_franco", bad_rej)

        # Matched Latin tokens in Arabic (incl. parenthesized, الـ, and glued و) are stripped from both sides.
        lat_stats = {}
        src2, tgt2, cases2, rej2 = clean_dataset_pair(
            "hagmat el7erman (DoS) w el Markdown w Google fe el-madrasa EPISD",
            "هجمات الحرمان (DoS) والـ Markdown وGoogle في المدرسة EPISD",
            stats=lat_stats,
        )
        self.assertFalse(rej2)
        self.assertEqual(src2, "hagmat el7erman w fe el-madrasa")
        self.assertEqual(tgt2, "هجمات الحرمان و في المدرسة")
        self.assertIn("latin_words_stripped_from_egyptian", cases2)
        self.assertEqual(lat_stats["latin_words_removed"], 4)

        # Unmatched Latin in Arabic (el link -> افتح URL) remains rejected.
        _, _, _, rej_unmatched = clean_dataset_pair("el link dah shagal", "افتح URL ده شغال")
        self.assertIn("latin_letters_in_egyptian", rej_unmatched)

    def test_extra_arabic_sentences_filter_catches_truncation_without_false_positives(self):
        # Truncated Franco paired with extra Arabic sentences is rejected.
        trunc_fr = "el-gawdal howa taree2a le3ard el-bayanat fe shakl gawadeel."
        extra_eg = (
            "الجدول هو طريقة لعرض البيانات في شكل جداول. "
            "هو أداة مهمة في صندوق أدوات المحلل لعرض البيانات. "
            "اتفرج على توثيقنا عشان تشوف كل أنواع التصورات اللي عندنا."
        )
        self.assertTrue(has_extra_arabic_sentences(trunc_fr, extra_eg))
        _, _, _, rej = clean_dataset_pair(trunc_fr, extra_eg)
        self.assertIn("extra_arabic_sentences", rej)

        # Transliterated initials (J. D. Beasley -> جيه. دي. بيزلي) must NOT false-trigger.
        clean_fr = "dy el-mazhria elly smaha 3alam el-klassikyat J. D. Beasley el-rasam ban."
        clean_eg = "دي المزهرية اللي سماها عالم الكلاسيكيات جيه. دي. بيزلي الرسام بان."
        self.assertFalse(has_extra_arabic_sentences(clean_fr, clean_eg))
        _, _, _, clean_rej = clean_dataset_pair(clean_fr, clean_eg)
        self.assertFalse(clean_rej)

    def test_markdown_boilerplate_percentile_bounds_and_sentence_comma_after_digit(self):
        # Markdown code fences and LLM boilerplate are rejected cleanly.
        _, _, _, rej_md = clean_dataset_pair("bernameg ```python x = 1```", "برنامج ```python x = 1```")
        self.assertIn("markdown_code_fence", rej_md)
        _, _, _, rej_llm = clean_dataset_pair(
            "ana kmodel l3'awy zky", "الترجمة بالعامية المصرية: أنا كنموذج لغوي ذكي"
        )
        self.assertIn("llm_boilerplate_refusal", rej_llm)

        # Percentile bounds helper matches linear-interpolation 0.5th and 99.5th percentiles.
        ratios = [0.50 + i * 0.005 for i in range(201)]  # 0.500 .. 1.500
        lo, hi = compute_length_ratio_bounds(ratios, low_pct=0.5, high_pct=99.5)
        self.assertAlmostEqual(lo, 0.505, places=4)
        self.assertAlmostEqual(hi, 1.495, places=4)

        # Sentence commas after digits (e.g., '2020, 3amalna' or '1, 2, 3') are NEVER mistaken for thousands separators.
        self.assertEqual(_STANDALONE_NUMBER.findall("fe 2020, 3amalna 1, 2, 3 w 1,250,000"), ["2020", "1", "2", "3", "1,250,000"])
        self.assertEqual(_ANY_NUMBER.findall("في ٢٠٢٠، عملنا ١، ٢، ٣ و ١،٢٥٠،٠٠٠"), ["٢٠٢٠", "١", "٢", "٣", "١،٢٥٠،٠٠٠"])
        src, tgt, _, rej = clean_dataset_pair(
            "fe 2020, 3ando 25, w akhooh 30 w 1,250,000 w 3.75",
            "في 2020, عنده 25, وأخوه 30 و 1,250,000 و 3.75",
        )
        self.assertFalse(rej)
        self.assertEqual(tgt, "في ٢٠٢٠، عنده ٢٥، وأخوه ٣٠ و ١،٢٥٠،٠٠٠ و ٣.٧٥")

        # Raw-case Franco preservation keeps exact 1-to-1 length with smart_lowercase_franco.
        raw_fr = "Portsaid w El-Sisi w Zamalek 100%؟"
        cased = normalize_franco_source(raw_fr, apply_smart_lowercase=False)
        lowered = smart_lowercase_franco(cased)
        self.assertEqual(cased, "Portsaid w El-Sisi w Zamalek 100%?")
        self.assertEqual(lowered, "portsaid w el-sisi w zamalek 100%?")
        self.assertEqual(len(cased), len(lowered))

        # Glued Franco prefix before comma-separated thousands (w150,000 <-> و150,000) is accepted.
        _, tgt_glued, _, rej_glued = clean_dataset_pair(
            "ben 100,000 w150,000 dolar", "بين 100,000 و150,000 دولار"
        )
        self.assertFalse(rej_glued)
        self.assertEqual(tgt_glued, "بين ١٠٠،٠٠٠ و١٥٠،٠٠٠ دولار")

        # Stripping leading Arabic words from Franco also cleans orphan leading comma/colon on both sides.
        s_lead, t_lead, _, rej_lead = clean_dataset_pair(
            "يا جدعان، ana shoft el5abar elnaharda", "يا جدعان، أنا شفت الخبر النهاردة"
        )
        self.assertFalse(rej_lead)
        self.assertEqual(s_lead, "ana shoft el5abar elnaharda")
        self.assertEqual(t_lead, "أنا شفت الخبر النهاردة")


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

    def test_split_sentences_guards_abbreviations_lists_and_ellipsis(self):
        self.assertEqual(
            split_sentences("Dr. Ahmed w Richard M. Nixon ra7o el-ma3rad. w ba3den rg3o."),
            ["Dr. Ahmed w Richard M. Nixon ra7o el-ma3rad.", "w ba3den rg3o."],
        )
        self.assertEqual(
            split_sentences("أ.د. محمد ود. أحمد راحوا المعرض. وبعدين رجعوا."),
            ["أ.د. محمد ود. أحمد راحوا المعرض.", "وبعدين رجعوا."],
        )
        # Leading list numbers stay attached, while sentences ending in a number still split.
        self.assertEqual(
            split_sentences("1. el-2ema raqm 28. 2. bas aham 7aga."),
            ["1. el-2ema raqm 28.", "2. bas aham 7aga."],
        )
        # Closing quote stays attached to sentence 1; standalone punctuation is not split off.
        self.assertEqual(
            split_sentences('... howa 2al "ana gay." w mshy.'),
            ['... howa 2al "ana gay."', "w mshy."],
        )

    def test_split_aligned_sentences_recovers_long_lines_and_guards_misalignment(self):
        s1_fr = "ya gama3a elnaharda elahad 26 december 2021 welrayyes talab 7aga mohema gedan men kol elnas."
        s1_eg = "يا جماعة النهاردة الأحد ٢٦ ديسمبر ٢٠٢١ والرئيس طلب حاجة مهمة جداً من كل الناس."
        s2_fr = "howa 3ayez el-e3lam yowada7 khareetet el-mashro3at elly eldawla betanfezha 3ashan na3raf kol 7aga."
        s2_eg = "هو عايز الإعلام يوضح خريطة المشروعات اللي الدولة بتنفذها عشان نعرف كل حاجة."
        s3_fr = "ya3ny eldawla betestethmar floss ketir fe el-mashro3at di 3ashan tanmeyet elbalad kolaha."
        s3_eg = "يعني الدولة بتستثمر فلوس كتير في المشاريع دي عشان تنمية البلد كلها."
        long_fr = f"{s1_fr} {s2_fr} {s3_fr}"
        long_eg = f"{s1_eg} {s2_eg} {s3_eg}"
        self.assertGreater(len(long_fr), 250)

        # Short line (<= max_chars) is kept intact.
        self.assertEqual(split_aligned_sentences(long_fr, long_eg, max_chars=500), [(long_fr, long_eg)])

        # Long line (> max_chars) splits cleanly when counts match and ratios hold.
        self.assertEqual(
            split_aligned_sentences(long_fr, long_eg, max_chars=200),
            [(s1_fr, s1_eg), (s2_fr, s2_eg), (s3_fr, s3_eg)],
        )

        # Mismatched sentence count stays unsplit.
        self.assertEqual(
            split_aligned_sentences(long_fr, f"{s1_eg} {s2_eg}", max_chars=200),
            [(long_fr, f"{s1_eg} {s2_eg}")],
        )

        # Coincidental count match with misaligned sub-sentence fails ratio guard and stays unsplit.
        bad_fr = "ok. " + ("ana btkalem 3an mashro3 kbeer gedan fel qahira w iskandaria " * 4).strip()
        bad_eg = ("أنا بتكلم عن مشروع كبير جداً في القاهرة وإسكندرية " * 4).strip() + ". تمام"
        self.assertEqual(
            split_aligned_sentences(bad_fr, bad_eg, max_chars=150),
            [(bad_fr, bad_eg)],
        )

    def test_collect_record_examples_rescues_clean_sentences_and_blocks_subsentence_leakage(self):
        clean_fr_1 = "el-le2a dah kan 3ashan yetnaso2o ma3 ba3d abl ma yerga3o masr tany."
        clean_eg_1 = "اللقاء ده كان عشان يتنسقوا مع بعض قبل ما يرجعوا مصر تاني."
        dirty_fr_2 = "afta7 https://example.com 3ashan teshoof el-video el-gded bta3 el-barnmag."
        dirty_eg_2 = "افتح https://example.com عشان تشوف الفيديو الجديد بتاع البرنامج."
        clean_fr_3 = "ya3ny eldawla betestethmar floss ketir fe el-mashro3at di 3ashan tanmeyet elbalad."
        clean_eg_3 = "يعني الدولة بتستثمر فلوس كتير في المشاريع دي عشان تنمية البلد."
        para_fr = f"{clean_fr_1} {dirty_fr_2} {clean_fr_3}"
        para_eg = f"{clean_eg_1} {dirty_eg_2} {clean_eg_3}"

        dev_sources = set()
        audit = ExampleAudit()
        dev_examples, dev_skipped = collect_record_examples(
            {"ID": "10", "Franco": para_fr, "Egyptian": para_eg},
            unit="line",
            dev_sources=dev_sources,
            fold="dev",
            audit=audit,
            max_line_chars=120,
        )
        # Sentence 2 (URL) rejected; sentences 1 and 3 rescued cleanly with sequential parts.
        self.assertEqual(dev_skipped, 0)
        self.assertEqual(len(dev_examples), 2)
        self.assertEqual([" ".join(ex["source"][:-1]) for ex in dev_examples], [clean_fr_1, clean_fr_3])
        self.assertIn("long_line_sentence_split", audit.cases)

        # A train row containing one of the split dev sentences OR the joined dev line must be skipped.
        train_examples, train_skipped = collect_record_examples(
            {
                "ID": "11",
                "Franco": f"{clean_fr_1}\n{clean_fr_1} {clean_fr_3}\nana raye7 el-shoghl delwa2ty.",
                "Egyptian": f"{clean_eg_1}\n{clean_eg_1} {clean_eg_3}\nأنا رايح الشغل دلوقتي.",
            },
            unit="line",
            dev_sources=dev_sources,
            fold="train",
            max_line_chars=500,
        )
        self.assertEqual(train_skipped, 2)
        self.assertEqual(len(train_examples), 1)
        self.assertEqual(" ".join(train_examples[0]["source"][:-1]), "ana raye7 el-shoghl delwa2ty.")

        # unit="row" never sentence-splits.
        row_examples, _ = collect_record_examples(
            {"ID": "12", "Franco": f"{clean_fr_1} {clean_fr_3}", "Egyptian": f"{clean_eg_1} {clean_eg_3}"},
            unit="row",
            dev_sources=set(),
            fold="train",
            max_line_chars=80,
        )
        self.assertEqual(len(row_examples), 1)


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

    def test_prepare_full_splits_recovers_long_lines_without_leakage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_gz = root / "train.examples.jsonl.gz"
            dev_gz = root / "dev.examples.jsonl.gz"

            d1_fr = "ya gama3a elnaharda elahad 26 december welrayyes talab 7aga mohema gedan."
            d1_eg = "يا جماعة النهاردة الأحد ٢٦ ديسمبر والرئيس طلب حاجة مهمة جداً."
            d2_fr = "howa 3ayez el-e3lam yowada7 khareetet el-mashro3at elly eldawla betanfezha."
            d2_eg = "هو عايز الإعلام يوضح خريطة المشروعات اللي الدولة بتنفذها."

            dev_records = [
                {
                    "ID": "900",
                    "part": 1,
                    "source": [*(f"{d1_fr} {d2_fr}".split()), "<eos>"],
                    "target": ["<bos>", *(f"{d1_eg} {d2_eg}".split()), "<eos>"],
                },
            ]
            train_records = [
                # Contains one sub-sentence from the split dev paragraph -> must be excluded.
                {
                    "ID": "10",
                    "part": 1,
                    "source": [*(d1_fr.split()), "<eos>"],
                    "target": ["<bos>", *(d1_eg.split()), "<eos>"],
                },
            ]
            for idx in range(20, 70):
                s_a_fr = f"ana ro7t el-gam3a youm {idx} w shoft kol sa7aby henak fel mo7adra."
                s_a_eg = f"أنا رحت الجامعة يوم {idx} وشفت كل صحابي هناك في المحاضرة."
                s_b_fr = f"ba3d keda rg3na el-beit youm {idx} w zakerna lel emte7an sawa."
                s_b_eg = f"بعد كده رجعنا البيت يوم {idx} وذاكرنا للامتحان سوا."
                train_records.append({
                    "ID": str(idx),
                    "part": 1,
                    "source": [*(f"{s_a_fr} {s_b_fr}".split()), "<eos>"],
                    "target": ["<bos>", *(f"{s_a_eg} {s_b_eg}".split()), "<eos>"],
                })

            for path, recs in ((dev_gz, dev_records), (train_gz, train_records)):
                with gzip.open(path, "wt", encoding="utf-8") as stream:
                    for rec in recs:
                        stream.write(json.dumps(rec, ensure_ascii=False) + "\n")

            out_dir = root / "splits_long"
            report = prepare_full_splits(
                train_source=train_gz,
                dev_source=dev_gz,
                output_dir=out_dir,
                val_parent_ratio=0.25,
                max_chars=100,
                num_shuffle_buckets=4,
            )
            self.assertEqual(report["stats"]["dev_long_lines_split"], 1)
            self.assertEqual(report["stats"]["test_count"], 2)
            self.assertEqual(report["stats"]["train_long_lines_split"], 50)
            self.assertEqual(report["stats"]["skipped_test_overlap"], 1)
            self.assertEqual(report["stats"]["train_count"] + report["stats"]["val_count"], 100)
            self.assertEqual(report["verification"]["overlaps"]["train_vs_val_franco_texts"], 0)
            self.assertEqual(report["verification"]["overlaps"]["train_vs_test_franco_texts"], 0)
            self.assertEqual(report["verification"]["overlaps"]["val_vs_test_franco_texts"], 0)

    def test_prepare_v5_splits_doc_id_disjoint_packing_dedup_and_newline_dev(self):
        from src.splits_v5 import prepare_v5_splits

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "mini_v5.csv"
            split_path = root / "split.json"
            rows = []
            assignments = {}
            for idx in range(1, 81):
                # Multi-line dialogue with empty line so packing creates inline " - " and dev_docs preserves \n\n!
                fr = f"- Alo ya Ahmed ra2am {idx}, 3amel eh?\n\n- Ahlan ya Kareem ra2am {idx}, el7amdellah 100%!"
                eg = f"- ألو يا أحمد رقم {idx}، عامل إيه؟\n\n- أهلاً يا كريم رقم {idx}، الحمد لله 100%!"
                rows.append((str(idx), fr, eg))
                assignments[str(idx)] = "dev" if idx <= 20 else "train"
            # Add duplicate doc of ID 1 + misaligned fallback doc + extreme ratio doc
            rows.append(("81", rows[0][1].lower(), rows[0][2]))
            assignments["81"] = "train"
            rows.append(("82", "line1\nline2\nline3", "سطر١\nسطر٢"))
            assignments["82"] = "train"
            self._write_csv(csv_path, rows)
            split_path.write_text(json.dumps({"assignments": assignments}), encoding="utf-8")

            out_dir = root / "splits_v5"
            report = prepare_v5_splits(
                dataset_path=csv_path,
                split_json_path=split_path,
                output_dir=out_dir,
                dev_doc_count=5,
                val_target_segments=5,
                pack_max_chars=260,
                num_shuffle_buckets=4,
                workers=1,
            )
            self.assertEqual(report["stats"]["duplicate_docs_dropped"], 1)
            self.assertEqual(report["stats"]["fallback_docs_dropped"], 1)
            self.assertEqual(report["doc_counts"]["dev_docs"], 5)
            self.assertGreaterEqual(report["segment_counts"]["val"], 5)
            self.assertGreater(report["segment_counts"]["train"], 40)
            self.assertGreater(report["segment_counts"]["train_inline_dash_count"], 40)
            for k, v in report["verification"]["overlaps"].items():
                self.assertEqual(v, 0, f"Overlap detected in {k}: {v}")

            # Verify whole dev docs preserve exact \n\n blank line and Q6 %->٪, digits->٠-٩
            dev_docs = [json.loads(line) for line in (out_dir / "dev_docs.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(dev_docs), 5)
            self.assertIn("\n\n", dev_docs[0]["Franco"])
            self.assertIn("\n\n", dev_docs[0]["Egyptian"])
            self.assertIn("١٠٠٪!", dev_docs[0]["Egyptian"])
            self.assertIn(" - ", dev_docs[0]["Franco_single_line"])
            # Confusing test.jsonl duplicate alias must not exist in splits_v5.
            self.assertFalse((out_dir / "test.jsonl").exists())
            self.assertIn("val_docs_with_rejections", report["doc_counts"])
            self.assertIn("dev_docs_with_rejections", report["doc_counts"])
            self.assertIsNotNone(report["length_comparison_chars"]["dev_docs"])

    def test_prepare_v5_splits_unbiased_val_and_dev_drops_rejected_segments(self):
        from src.splits_v5 import prepare_v5_splits

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_path = root / "mini_v5_rej.csv"
            split_path = root / "split.json"
            rows = []
            assignments = {}
            for idx in range(1, 81):
                if idx % 2 == 0:
                    # Include a rejected segment (URL) on line 2; clean lines 1 & 3 must be kept on both sides!
                    fr = f"Alo ya Ahmed ra2am {idx}, 3amel eh?\nhttps://example.com/item/{idx}\nAna tamam ya Kareem ra2am {idx}!"
                    eg = f"ألو يا أحمد رقم {idx}، عامل إيه؟\nhttps://example.com/item/{idx}\nأنا تمام يا كريم رقم {idx}!"
                else:
                    fr = f"Alo ya Ahmed ra2am {idx}, 3amel eh?\nAna tamam ya Kareem ra2am {idx}!"
                    eg = f"ألو يا أحمد رقم {idx}، عامل إيه؟\nأنا تمام يا كريم رقم {idx}!"
                rows.append((str(idx), fr, eg))
                assignments[str(idx)] = "dev" if idx <= 30 else "train"
            self._write_csv(csv_path, rows)
            split_path.write_text(json.dumps({"assignments": assignments}), encoding="utf-8")

            out_dir = root / "splits_v5_rej"
            report = prepare_v5_splits(
                dataset_path=csv_path,
                split_json_path=split_path,
                output_dir=out_dir,
                dev_doc_count=10,
                val_target_segments=10,
                pack_max_chars=260,
                num_shuffle_buckets=4,
                workers=1,
                test_csv_path=None,
            )
            # Both dev_docs and val_docs must be drawn uniformly (containing both clean and rejected-segment docs).
            self.assertGreater(report["doc_counts"]["dev_docs_with_rejections"], 0)
            self.assertLess(report["doc_counts"]["dev_docs_with_rejections"], report["doc_counts"]["dev_docs"])
            self.assertGreater(report["doc_counts"]["val_docs_with_rejections"], 0)
            self.assertLess(report["doc_counts"]["val_docs_with_rejections"], report["doc_counts"]["val_docs"])

            dev_docs = [json.loads(line) for line in (out_dir / "dev_docs.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(dev_docs), 10)
            for doc in dev_docs:
                self.assertNotIn("https://example.com", doc["Franco"])
                self.assertNotIn("https://example.com", doc["Egyptian"])
                self.assertEqual(len(doc["Franco"].split("\n")), len(doc["Egyptian"].split("\n")))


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
