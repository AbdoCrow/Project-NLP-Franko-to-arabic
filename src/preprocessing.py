"""Minimal normalization of in-memory strings; never edit the source CSV."""

from collections import Counter
import re
import unicodedata

import regex

_COMPAT_FORMS_RE = re.compile(r"[\uFB00-\uFB06\uFB50-\uFDFF\uFE70-\uFEFF]+")
_FATHATAN_ALEF_RE = re.compile(r"\u064B\u0627(?=\s|$|[^\u0621-\u064A])")
_CHAR_CLEAN_TABLE = str.maketrans({
    **{cp: None for cp in (
        0x00AD, 0x061C, 0xFEFF,
        *range(0x200B, 0x2010),
        *range(0x202A, 0x202F),
        *range(0x2066, 0x206A),
    )},
    "\u06CC": "\u064A",  # Farsi Yeh -> Arabic Yeh
    "\u06A9": "\u0643",  # Farsi Keheh -> Arabic Kaf
    "\u06C1": "\u0647",  # Urdu Heh Goal -> Arabic Heh
    "\u0671": "\u0627",  # Alef Wasla -> bare Alef
})

_TASHKEEL_TATWEEL_RE = re.compile(r"[\u0640\u064B-\u065F\u0670]")
_ORTHO_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي"})
_ORTHO_MAP_TEH = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})

_ARABIC_LETTER = regex.compile(r"(?=\p{Letter})\p{Script=Arabic}")
_LATIN_LETTER = regex.compile(r"(?=\p{Letter})\p{Script=Latin}")
_ARABIC_LETTER_FAST = re.compile(r"[\u0621-\u064A\u0671-\u06D3]")
_LATIN_LETTER_FAST = re.compile(r"[A-Za-z]")
# Fast pure-C check for strings containing only ASCII/Latin-Extended, Arabic block, and basic punctuation.
_ALLOWED_SCRIPTS_FAST = re.compile(r"^[\x00-\u024F\u0600-\u06FF\u2000-\u206F]+$")
_FOREIGN_LETTER = regex.compile(
    r"[\p{Letter}--\p{Script=Arabic}--\p{Script=Latin}--\p{Script=Common}]",
    regex.VERSION1,
)
# Fast pure-C guard before running the full Unicode emoji regex (skips 99% of rows in C speed).
_POSSIBLE_EMOJI_FAST = re.compile(r"[\u203C-\u3299\uFE0F\u20E3\U00010000-\U0010FFFF]")
_EMOJI = regex.compile(
    r"(?:[0-9#*]\uFE0F?\u20E3|"
    r"(?:\p{Emoji_Presentation}[\uFE0E\uFE0F]?|"
    r"\p{Extended_Pictographic}\uFE0F|"
    r"(?![\p{Punctuation}©®™])\p{Extended_Pictographic}\uFE0E?)"
    r"\p{Emoji_Modifier}*"
    r"(?:[\U000E0020-\U000E007E]+\U000E007F)?)+"
)
_ASCII_DIGITS = re.compile(r"[0-9]")
_ARABIC_INDIC_DIGITS = re.compile(r"[\u0660-\u0669\u06F0-\u06F9]")
_ANY_DECIMAL_FAST = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9]")
_ANY_NUMBER = regex.compile(r"\p{Nd}+(?:[,،\u066C]\p{Nd}{3}(?!\p{Nd}))*")
_STANDALONE_NUMBER = regex.compile(
    r"(?<![\p{L}\p{N}'\u2019\u2032])(?<!\p{Nd}[,،\u066C])\p{Nd}+(?:[,،\u066C]\p{Nd}{3}(?!\p{Nd}))*(?![\p{L}\p{N}'\u2019\u2032])"
)
_FRANCO_GLUED_PREFIX_NUMBER = re.compile(
    r"(?<![A-Za-z0-9'\u2019\u2032])(?:w|b|f|l|el|al|wel|bel|fel|lel|s|j)([0-9]+(?:,[0-9]{3})*)(?![A-Za-z0-9'\u2019\u2032])",
    re.IGNORECASE,
)
_DATE_LIKE = re.compile(r"(?<!\d)\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}(?!\d)")
_WEB_REFERENCE = re.compile(r"https?://|www\.|\b[^\W_][\w.+-]*@[\w.-]+\.\w+", re.IGNORECASE)
_HTML_MARKUP = re.compile(
    r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^>]*)?/?>|"
    r"&(?:amp|lt|gt|quot|nbsp|apos|#\d+|#x[0-9a-fA-F]+);"
)
_PHONE_NUMBER = re.compile(r"(?<!\w)\+\d{1,3}(?:[\s-]?\d){6,}(?!\w)")
_WIKI_EDIT_EG_RE = re.compile(r"\[\s*تعديل(?:\s*\|\s*تعديل المصدر)?\s*\]")
_WIKI_EDIT_FR_RE = re.compile(r"\[\s*(?:t3dyl(?:\s*\|\s*t3dyl\s+almasdr)?|edit)\s*\]", re.IGNORECASE)
_LLM_BOILERPLATE_RE = re.compile(
    r"(?:أنا نموذج ذكاء|كنموذج لغوي|كمساعد ذكاء|إليك الترجمة|الترجمة بالعامية"
    r"|here is the translation|as an ai language model|as an ai assistant)",
    re.IGNORECASE,
)
_FRANCO_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*")
_EMPHATIC_UPPER = frozenset("SDTZH")

# Standalone Arabic-script words embedded in Franco (never matches glued hybrids like felدرس or khلال).
_STANDALONE_ARABIC_IN_FRANCO_RE = re.compile(
    r"(?<![A-Za-z0-9\u0621-\u064A\u0671-\u06D3])"
    r"([\u0621-\u064A\u0671-\u06D3][\u0621-\u064A\u0640\u064B-\u065F\u0670\u0671-\u06D3]*)"
    r"(?![A-Za-z0-9\u0621-\u064A\u0671-\u06D3])"
)
_ARABIC_WORD_TOKEN_RE = re.compile(
    r"[\u0621-\u064A\u0671-\u06D3][\u0621-\u064A\u0640\u064B-\u065F\u0670\u0671-\u06D3]*"
)
# Standalone Latin-script tokens embedded in Arabic (handles HTML, PDF, EPISD, DoS, H2O, TI-Nspire, COVID-19).
# Allows an optional single glued Arabic proclitic (و/ب/ل/ف/ك) directly before a Latin token (e.g. وGoogle).
_EMBEDDED_LATIN_IN_ARABIC_RE = re.compile(
    r"(?<![A-Za-z0-9\u0621-\u064A\u0671-\u06D3])"
    r"(?:([وبلفك])(?=[A-Za-z]))?"
    r"([A-Za-z](?:[A-Za-z0-9'_-]*[A-Za-z0-9])?)"
    r"(?![A-Za-z0-9\u0621-\u064A\u0671-\u06D3])"
)
_CLITIC_FRANCO_MAP = {
    "و": r"(?:w|we|wa)",
    "ب": r"(?:b|be|bi)",
    "ل": r"(?:l|le|li|ll)",
    "ف": r"(?:f|fe|fi)",
    "ك": r"(?:k|ka|ke)",
}
_EMPTY_BRACKETS_RE = re.compile(r"\(\s*[,،;؛/\-]*\s*\)|\[\s*[,،;؛/\-]*\s*\]|«\s*»|\"\s*\"|'\s*'")
_DANGLING_PUNCT_PAIR_RE = re.compile(r"([:؛;,،])\s*([.!?؟])")
_SPACE_BEFORE_CLOSER_RE = re.compile(r"\s+([.,،؛:!؟?\)\]])")
_SPACE_AFTER_OPENER_RE = re.compile(r"([\(\[])\s+")
_MULTI_HORIZ_SPACE_RE = re.compile(r"[ \t]{2,}")

# Sentence boundary regexes (abbreviation-guarded) for Q13 extra-Arabic-sentence filtering.
_SENT_NO_SPLIT_BEFORE_DOT = re.compile(
    r"(?:"
    r"\b(?:dr|mr|mrs|ms|prof|st|jr|sr|vs|etc|fig|no|vol|dept|approx|est|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|e\.g|i\.e|u\.s|u\.k|a\.m|p\.m|ph\.d)"
    r"|\b[A-Za-z]"
    r"|(?:^|[\s.])[\u0621-\u064A]"
    r"|(?:^|\s)[ولب]?[دم]"
    r"|(?:^|\s)هـ"
    r"|^(?:[-•*]\s*)?(?:[A-Za-z]?[0-9]{1,3}|[\u0621-\u064A]?[٠-٩0-9]{1,3})"
    r")\.$",
    re.IGNORECASE,
)
_SENT_BOUNDARY_RE = re.compile(r'([.!?؟]+["\'”’»)\]]*)\s+')
_HAS_ALNUM_SENT_RE = re.compile(r"[A-Za-z0-9\u0621-\u064A\u0660-\u0669\u06F0-\u06F9]")

_FRANCO_NORM_TABLE = str.maketrans({
    **dict(zip("٠١٢٣٤٥٦٧٨٩\u06F0\u06F1\u06F2\u06F3\u06F4\u06F5\u06F6\u06F7\u06F8\u06F9", "01234567890123456789")),
    "،": ",",
    "؟": "?",
    "؛": ";",
    "٪": "%",
    "\u2018": "'",
    "\u2019": "'",
    "\u2032": "'",
    "\u02BC": "'",
})
# Official Q5/Q6 target normalization:
#   Q5: digits -> Arabic-Indic ٠-٩, comma-separated numbers use ، (1,250,000 -> ١،٢٥٠،٠٠٠), decimal dot kept (3.75 -> ٣.٧٥).
#   Q6: % -> ٪, ? -> ؟, , -> ،, ; -> ؛.
#   Q7: " and ' quotes stay unchanged.
#   Q3/Q8: tashkeel, tatweel, and Alef/Ya/Ta Marbuta variants stay untouched.
_TARGET_DIGITS = str.maketrans("0123456789\u06F0\u06F1\u06F2\u06F3\u06F4\u06F5\u06F6\u06F7\u06F8\u06F9", "٠١٢٣٤٥٦٧٨٩٠١٢٣٤٥٦٧٨٩")
_TARGET_Q5_Q6_TABLE = str.maketrans({
    **dict(zip("0123456789\u06F0\u06F1\u06F2\u06F3\u06F4\u06F5\u06F6\u06F7\u06F8\u06F9", "٠١٢٣٤٥٦٧٨٩٠١٢٣٤٥٦٧٨٩")),
    "%": "٪",
    "?": "؟",
    ",": "،",
    ";": "؛",
})
_NORM_NUMBER_TABLE = str.maketrans({
    **dict(zip("٠١٢٣٤٥٦٧٨٩\u06F0\u06F1\u06F2\u06F3\u06F4\u06F5\u06F6\u06F7\u06F8\u06F9", "01234567890123456789")),
    ",": None,
    "،": None,
    "\u066C": None,
})

# Pure-digit colloquial Franco words/letters discovered across all 4.39M training lines,
# whitelisted during number-mismatch filtering ONLY when their matching Arabic form appears in target.
_ARABIZI_DIGIT_WORD_TARGETS = {
    "3": re.compile(r"(?:^|\s)(?:ع(?=\s|$|[.,،؛:!؟]|ال)|على(?=\s|$|[.,،؛:!؟])|علي(?=\s|$|[.,،؛:!؟]))"),
    "72": re.compile(r"(?:^|\s|[وبفال]{1,3})حق(?:ق|وق)?(?=\s|$|[.,،؛:!؟])"),
    "2": re.compile(r"(?:^|\s)(?:أ|ق|إلى)(?=\s|$|[.,،؛:!؟])"),
    "7": re.compile(r"(?:^|\s)ح(?=\s|$|[.,،؛:!؟])"),
    "5": re.compile(r"(?:^|\s)(?:خ|أخ|اخ)(?=\s|$|[.,،؛:!؟])"),
    "76": re.compile(r"(?:^|\s|[وفتنيب]{0,2})حط"),
    "56": re.compile(r"(?:^|\s|[وبفال]{0,3})خط(?=\s|$|[.,،؛:!؟])"),
}


def normalize_text(text):
    """Normalize Unicode presentation forms, strip invisibles, and collapse whitespace."""
    if _COMPAT_FORMS_RE.search(text):
        text = _COMPAT_FORMS_RE.sub(lambda m: unicodedata.normalize("NFKC", m.group(0)), text)
    text = unicodedata.normalize("NFC", text).translate(_CHAR_CLEAN_TABLE)
    if "\u064B\u0627" in text:
        text = _FATHATAN_ALEF_RE.sub("\u0627\u064B", text)
    return " ".join(text.replace("\\n", "\n").split())


def normalize_arabic_target(text, preserve_newlines=False):
    """Apply Q5/Q6 Arabic target formatting while preserving Q3/Q7/Q8 and optionally newlines (Q4/Q9)."""
    translated = text.translate(_TARGET_Q5_Q6_TABLE)
    if preserve_newlines:
        lines = translated.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        return "\n".join(_MULTI_HORIZ_SPACE_RE.sub(" ", line).strip() for line in lines)
    return " ".join(translated.split())


def normalize_arabic_orthography(text, normalize_teh_marbuta=False):
    """Normalize Arabic orthographic variants for secondary diagnostic evaluation only."""
    text = normalize_text(text)
    text = _TASHKEEL_TATWEEL_RE.sub("", text)
    text = text.translate(_ORTHO_MAP_TEH if normalize_teh_marbuta else _ORTHO_MAP)
    return " ".join(text.split())


def _remove_emoji(text):
    if not text or _POSSIBLE_EMOJI_FAST.search(text) is None:
        return text, False

    def replace(match):
        start, end = match.span()
        between_words = start > 0 and end < len(text) and text[start - 1].isalnum() and text[end].isalnum()
        return " " if between_words else ""

    cleaned, count = _EMOJI.subn(replace, text)
    return " ".join(cleaned.split()) if count else cleaned, bool(count)


def strip_emojis(text):
    """Remove emoji characters while preserving spacing between adjacent words."""
    return _remove_emoji(text)[0]


def smart_lowercase_franco(text):
    """Lowercase word-initial capitals and ALL-CAPS tokens while preserving mid-word emphatic S/D/T/Z/H."""
    if not any("A" <= ch <= "Z" for ch in text):
        return text

    def _convert_token(match):
        tok = match.group(0)
        letters = [ch for ch in tok if ch.isalpha()]
        if not letters:
            return tok
        if len(letters) >= 2 and all(ch.isupper() for ch in letters):
            return tok.lower()
        chars = list(tok)
        chars[0] = chars[0].lower()
        for idx in range(1, len(chars)):
            ch = chars[idx]
            if "A" <= ch <= "Z" and ch not in _EMPHATIC_UPPER:
                chars[idx] = ch.lower()
        return "".join(chars)

    return _FRANCO_WORD_TOKEN_RE.sub(_convert_token, text)


def normalize_franco_source(text, apply_smart_lowercase=True):
    """Normalize Franco source: unify Arabic digits/punct/apostrophes, strip stray Arabic marks, optional smart case."""
    text = _TASHKEEL_TATWEEL_RE.sub("", text.translate(_FRANCO_NORM_TABLE))
    if apply_smart_lowercase:
        text = smart_lowercase_franco(text)
    return " ".join(text.split())


def compute_length_ratio_bounds(ratios, low_pct=0.5, high_pct=99.5):
    """Compute (min_ratio, max_ratio) percentile bounds strictly from training ratios (linear interpolation)."""
    vals = sorted(float(r) for r in ratios if r > 0.0)
    if not vals:
        raise ValueError("Need non-empty positive training ratios to compute percentile bounds")
    if not (0.0 <= low_pct < high_pct <= 100.0):
        raise ValueError("Require 0 <= low_pct < high_pct <= 100")

    def _pct(p):
        if len(vals) == 1:
            return vals[0]
        pos = (p / 100.0) * (len(vals) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(vals) - 1)
        frac = pos - lo
        return vals[lo] + frac * (vals[hi] - vals[lo])

    return round(_pct(low_pct), 4), round(_pct(high_pct), 4)


def is_valid_length_ratio(source, target, min_ratio=0.55, max_ratio=1.30):
    """Length-aware target/source char ratio check that preserves valid short Egyptian phrases."""
    fr_len, eg_len = len(source), len(target)
    if fr_len == 0 or eg_len == 0:
        return False
    ratio = eg_len / fr_len
    if fr_len <= 10:
        return 0.40 <= ratio <= 2.50 and abs(eg_len - fr_len) <= 15
    if fr_len <= 25:
        return 0.40 <= ratio <= 2.00 and abs(eg_len - fr_len) <= 20
    return min_ratio <= ratio <= max_ratio


def _has_foreign_letters(text):
    """Return True if text contains letters outside Arabic, Latin, and Common (e.g., Greek/CJK/Cyrillic/Hebrew)."""
    if not text or _ALLOWED_SCRIPTS_FAST.match(text):
        return False
    return _FOREIGN_LETTER.search(text) is not None


def _has_web_reference(text):
    if not text:
        return False
    low = text.lower()
    if "@" not in low and "http" not in low and "www." not in low:
        return False
    return _WEB_REFERENCE.search(text) is not None


def _has_html_markup(text):
    if not text or ("<" not in text and "&" not in text):
        return False
    return _HTML_MARKUP.search(text) is not None


def _has_phone_number(text):
    if not text or "+" not in text:
        return False
    return _PHONE_NUMBER.search(text) is not None


def _has_markdown_code_fence(text):
    return bool(text and "```" in text)


def _has_llm_boilerplate(text):
    if not text:
        return False
    if (
        "ذكاء" not in text
        and "الترجمة" not in text
        and "لغوي" not in text
        and "translation" not in text.lower()
        and "as an ai" not in text.lower()
    ):
        return False
    return _LLM_BOILERPLATE_RE.search(text) is not None


_LEADING_ORPHAN_PUNCT_RE = re.compile(r"^[,،;:؛]+\s*")


def _cleanup_after_token_strip(text, had_leading_punct=False):
    """Collapse leftover empty brackets, dangling punctuation pairs, and extra spaces after paired removal."""
    prev = None
    while text != prev:
        prev = text
        text = _EMPTY_BRACKETS_RE.sub(" ", text)
        text = _DANGLING_PUNCT_PAIR_RE.sub(r"\2", text)
        text = _SPACE_BEFORE_CLOSER_RE.sub(r"\1", text)
        text = _SPACE_AFTER_OPENER_RE.sub(r"\1", text)
        if not had_leading_punct:
            text = _LEADING_ORPHAN_PUNCT_RE.sub("", text)
        text = " ".join(text.split())
    return text


def _ortho_key(word):
    return _TASHKEEL_TATWEEL_RE.sub("", word).translate(_ORTHO_MAP)


def remove_matched_arabic_from_franco(source, target):
    """Remove standalone Arabic-script words from Franco together with their matched Arabic counterparts.

    Leaves glued hybrid tokens (e.g. felدرس, khلال), unmatched Arabic words, and predominantly-Arabic rows
    untouched so downstream script rejection catches them cleanly without corrupting alignment.
    """
    if not source or not target or _ARABIC_LETTER_FAST.search(source) is None:
        return source, target, 0

    matches = list(_STANDALONE_ARABIC_IN_FRANCO_RE.finditer(source))
    if not matches:
        return source, target, 0

    ar_chars = sum(len(m.group(1)) for m in matches)
    lat_chars = len(_LATIN_LETTER_FAST.findall(source))
    # Do not strip whole-Arabic / predominantly-Arabic rows (let rejection drop them cleanly).
    if lat_chars == 0 or (ar_chars / (ar_chars + lat_chars)) >= 0.30:
        return source, target, 0

    new_src, new_tgt = source, target
    removed = 0
    for m in matches:
        tok = m.group(1)
        exact_tgt_re = re.compile(
            r"(?<![\u0621-\u064A\u0671-\u06D3])" + re.escape(tok) + r"(?![\u0621-\u064A\u0671-\u06D3])"
        )
        matched_tgt_span = exact_tgt_re.search(new_tgt)
        if matched_tgt_span is None:
            # Fallback: allow Alef/Ya orthographic match (e.g. اكتوبر in Franco vs أكتوبر in Arabic).
            tok_key = _ortho_key(tok)
            for cand in _ARABIC_WORD_TOKEN_RE.finditer(new_tgt):
                if _ortho_key(cand.group(0)) == tok_key:
                    matched_tgt_span = cand
                    break
        if matched_tgt_span is None:
            continue

        src_pat = re.compile(
            r"(?<![A-Za-z0-9\u0621-\u064A\u0671-\u06D3])"
            + re.escape(tok)
            + r"(?![A-Za-z0-9\u0621-\u064A\u0671-\u06D3])"
        )
        new_src, n_sub = src_pat.subn(" ", new_src, count=1)
        if n_sub:
            s_idx, e_idx = matched_tgt_span.span()
            new_tgt = new_tgt[:s_idx] + " " + new_tgt[e_idx:]
            removed += 1

    if removed:
        new_src = _cleanup_after_token_strip(new_src, had_leading_punct=bool(_LEADING_ORPHAN_PUNCT_RE.match(source)))
        new_tgt = _cleanup_after_token_strip(new_tgt, had_leading_punct=bool(_LEADING_ORPHAN_PUNCT_RE.match(target)))
    return new_src, new_tgt, removed


def remove_matched_latin_from_egyptian(source, target):
    """Remove Latin-script tokens from Arabic together with their matched counterparts in Franco (Q1).

    Never touches transliterated English written in Arabic letters (e.g. meeting -> ميتينج).
    Leaves unmatched Latin leftovers (e.g. el link -> افتح URL) and mostly-English rows untouched
    so downstream rejection catches them cleanly.
    """
    if not source or not target or _LATIN_LETTER_FAST.search(target) is None:
        return source, target, 0

    matches = list(_EMBEDDED_LATIN_IN_ARABIC_RE.finditer(target))
    if not matches:
        return source, target, 0

    lat_chars = sum(len(m.group(2)) for m in matches)
    ar_chars = len(_ARABIC_LETTER_FAST.findall(target))
    # Do not strip whole-English / predominantly-Latin targets (let rejection drop them cleanly).
    if ar_chars == 0 or (lat_chars >= ar_chars and lat_chars >= 10):
        return source, target, 0

    new_src, new_tgt = source, target
    removed = 0
    for m in matches:
        clitic, tok = m.group(1), m.group(2)
        esc = re.escape(tok)
        if clitic:
            fr_clitic = _CLITIC_FRANCO_MAP[clitic]
            pat_src = re.compile(
                rf"(?<![A-Za-z0-9]){fr_clitic}[\s-]+{esc}(?![A-Za-z0-9])",
                re.IGNORECASE,
            )
            pat_tgt = re.compile(
                rf"(?<![A-Za-z0-9\u0621-\u064A\u0671-\u06D3]){re.escape(clitic)}{esc}(?![A-Za-z0-9\u0621-\u064A\u0671-\u06D3])"
            )
            if pat_src.search(new_src) and pat_tgt.search(new_tgt):
                new_src = pat_src.sub(" ", new_src, count=1)
                new_tgt = pat_tgt.sub(" ", new_tgt, count=1)
                removed += 1
            continue

        # Handle paired 'el/al <LATIN>' <-> '(و/ب/ل/ف/ك)?الـ <LATIN>' without leaving an orphaned 'الـ'.
        pat_tgt_al = re.compile(
            rf"(?<![\u0621-\u064A\u0671-\u06D3])([وبلفك])?الـ\s*{esc}(?![A-Za-z0-9\u0621-\u064A\u0671-\u06D3])"
        )
        pat_src_al = re.compile(
            rf"(?<![A-Za-z0-9])(?:el|al)[\s-]+{esc}(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        m_al = pat_tgt_al.search(new_tgt)
        if m_al and pat_src_al.search(new_src):
            repl_tgt = f" {m_al.group(1)} " if m_al.group(1) else " "
            new_tgt = new_tgt[:m_al.start()] + repl_tgt + new_tgt[m_al.end():]
            new_src = pat_src_al.sub(" ", new_src, count=1)
            removed += 1
            continue

        pat_src = re.compile(rf"(?<![A-Za-z0-9]){esc}(?![A-Za-z0-9])", re.IGNORECASE)
        pat_tgt = re.compile(
            rf"(?<![A-Za-z0-9\u0621-\u064A\u0671-\u06D3]){esc}(?![A-Za-z0-9\u0621-\u064A\u0671-\u06D3])"
        )
        if pat_src.search(new_src) and pat_tgt.search(new_tgt):
            new_src = pat_src.sub(" ", new_src, count=1)
            new_tgt = pat_tgt.sub(" ", new_tgt, count=1)
            removed += 1

    if removed:
        new_src = _cleanup_after_token_strip(new_src, had_leading_punct=bool(_LEADING_ORPHAN_PUNCT_RE.match(source)))
        new_tgt = _cleanup_after_token_strip(new_tgt, had_leading_punct=bool(_LEADING_ORPHAN_PUNCT_RE.match(target)))
    return new_src, new_tgt, removed


def _count_substantive_sentences(text):
    """Count abbreviation-guarded sentences containing substantive text (ignores initials like 'جيه. دي.')."""
    if not text:
        return 0
    if "." not in text and "!" not in text and "?" not in text and "؟" not in text:
        return 1
    parts = []
    start = 0
    for match in _SENT_BOUNDARY_RE.finditer(text):
        punct = match.group(1)
        seg = text[start:match.end(1)].strip()
        if not seg or not _HAS_ALNUM_SENT_RE.search(seg):
            continue
        if punct == "." and _SENT_NO_SPLIT_BEFORE_DOT.search(seg):
            continue
        parts.append(seg)
        start = match.end()
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    substantive = [p for p in parts if len(p) >= 15 or len(p.split()) >= 3]
    return len(substantive) if substantive else len(parts)


def has_extra_arabic_sentences(source, target):
    """Detect pairs where the Arabic column contains extra sentence(s) missing from Franco (Q13)."""
    if not source or not target or len(source) < 15:
        return False
    # Fast path: single-sentence targets cannot have extra sentences.
    if "." not in target and "!" not in target and "?" not in target and "؟" not in target:
        return False
    ratio = len(target) / len(source)
    if ratio <= 0.90:
        return False
    eg_sents = _count_substantive_sentences(target)
    if eg_sents <= 1:
        return False
    fr_sents = _count_substantive_sentences(source)
    if eg_sents <= fr_sents:
        return False
    diff = eg_sents - fr_sents
    if diff >= 1 and ratio > 1.10:
        return True
    if diff >= 2 and ratio > 0.95:
        return True
    if eg_sents >= 2 * max(1, fr_sents) and eg_sents >= 3 and ratio > 0.90:
        return True
    return False


def _norm_number(token):
    return token.translate(_NORM_NUMBER_TABLE).lstrip("0") or "0"


def _number_mismatch_reasons(source, target):
    """Detect Franco-vs-Egyptian digit mismatches while whitelisting pure-digit Arabizi words and glued prefixes."""
    if not (_ANY_DECIMAL_FAST.search(source) or _ANY_DECIMAL_FAST.search(target)):
        return []
    src_counts = Counter(_norm_number(n) for n in _STANDALONE_NUMBER.findall(source))
    tgt_counts = Counter(_norm_number(n) for n in _ANY_NUMBER.findall(target))
    if src_counts == tgt_counts:
        return []

    # Whitelist pure-digit colloquial Franco tokens (e.g. 3 -> ع/على, 72 -> حق, 7 -> ح) if matching Arabic appears.
    extra_src = src_counts - tgt_counts
    for num in list(extra_src.keys()):
        pattern = _ARABIZI_DIGIT_WORD_TARGETS.get(num)
        if pattern is not None and pattern.search(target):
            del extra_src[num]

    # Allow valid glued Arabic clitic or Q&A prefixes in Franco (e.g. w60 -> و٦٠, s1. -> س١.).
    extra_tgt = tgt_counts - src_counts
    if extra_tgt and not extra_src:
        glued_counts = Counter(_norm_number(n) for n in _FRANCO_GLUED_PREFIX_NUMBER.findall(source))
        if all(glued_counts[num] >= cnt for num, cnt in extra_tgt.items()):
            extra_tgt.clear()

    if not extra_src and not extra_tgt:
        return []

    reasons = ["number_mismatch"]
    if extra_src and not tgt_counts:
        reasons.append("source_number_without_target_digits")
    elif extra_tgt and not src_counts:
        reasons.append("target_digits_without_source_number")
    return reasons


def clean_dataset_pair(franco, egyptian, stats=None, apply_smart_lowercase=True,
                       min_ratio=0.55, max_ratio=1.30):
    """Clean an already normalized aligned pair and classify its dataset-specific noise."""
    source, source_emoji = _remove_emoji(franco)
    target, target_emoji = _remove_emoji(egyptian)
    cases = []
    rejection = []

    # Strip Wikipedia edit-link artifacts from targets (and matching Franco brackets) instead of dropping rows.
    wiki_eg_n = wiki_fr_n = 0
    if "[" in target:
        target, wiki_eg_n = _WIKI_EDIT_EG_RE.subn("", target)
    if "[" in source:
        source, wiki_fr_n = _WIKI_EDIT_FR_RE.subn("", source)
    if wiki_eg_n or wiki_fr_n:
        cases.append("wiki_edit_artifact_stripped")
        target = " ".join(target.split())
        source = " ".join(source.split())

    if source_emoji:
        cases.append("emoji_in_franco")
    if target_emoji:
        cases.append("emoji_in_egyptian")
    if "\uFFFD" in source or "\uFFFD" in target:
        rejection.append("replacement_char_corrupted")
    if _has_foreign_letters(source) or _has_foreign_letters(target):
        rejection.append("foreign_script_letters")
    if _has_web_reference(source) or _has_web_reference(target):
        rejection.append("url_or_email")
    if _has_html_markup(source) or _has_html_markup(target):
        rejection.append("html_markup")
    if _has_phone_number(source) or _has_phone_number(target):
        rejection.append("phone_number")
    if _has_markdown_code_fence(source) or _has_markdown_code_fence(target):
        rejection.append("markdown_code_fence")
    if _has_llm_boilerplate(source) or _has_llm_boilerplate(target):
        rejection.append("llm_boilerplate_refusal")

    # Paired removal of standalone Arabic words in Franco & standalone Latin words in Arabic (only on clean non-URL/HTML rows).
    ar_words_removed = 0
    lat_words_removed = 0
    if not rejection:
        source, target, ar_words_removed = remove_matched_arabic_from_franco(source, target)
        if ar_words_removed:
            cases.append("arabic_words_stripped_from_franco")
        source, target, lat_words_removed = remove_matched_latin_from_egyptian(source, target)
        if lat_words_removed:
            cases.append("latin_words_stripped_from_egyptian")

    if stats is not None:
        if ar_words_removed:
            stats["arabic_words_removed"] = stats.get("arabic_words_removed", 0) + ar_words_removed
        if lat_words_removed:
            stats["latin_words_removed"] = stats.get("latin_words_removed", 0) + lat_words_removed

    if _ARABIC_LETTER.search(source):
        rejection.append("arabic_letters_in_franco")
    if _LATIN_LETTER.search(target):
        rejection.append("latin_letters_in_egyptian")

    # Normalize Franco digits (٠–٩ -> 0–9), punctuation (،/؟/؛/٪), apostrophes (’/′ -> '), stray marks, and optional smart case.
    source = normalize_franco_source(source, apply_smart_lowercase=apply_smart_lowercase)
    if not source or not target:
        rejection.append("blank_after_cleaning")

    if _ASCII_DIGITS.search(target):
        cases.append("western_digits_in_egyptian")
        if _ARABIC_INDIC_DIGITS.search(target):
            cases.append("mixed_digit_scripts_in_egyptian")
    if "%" in target or "," in target or ";" in target or "?" in target:
        cases.append("ascii_punct_normalized_in_egyptian")
    if _DATE_LIKE.search(source) or _DATE_LIKE.search(target):
        cases.append("date_like_sequence")
    if source and target:
        if has_extra_arabic_sentences(source, target):
            rejection.append("extra_arabic_sentences")
        rejection.extend(_number_mismatch_reasons(source, target))
        if not is_valid_length_ratio(source, target, min_ratio=min_ratio, max_ratio=max_ratio):
            cases.append("length_ratio_outside_bounds")

    return source, normalize_arabic_target(target), cases + rejection, rejection
