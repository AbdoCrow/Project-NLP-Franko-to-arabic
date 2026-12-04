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
# Fast pure-C check for strings containing only ASCII/Latin-Extended, Arabic block, and basic punctuation.
_ALLOWED_SCRIPTS_FAST = re.compile(r"^[\x00-\u024F\u0600-\u06FF\u2000-\u206F]+$")
_FOREIGN_LETTER = regex.compile(
    r"[\p{Letter}--\p{Script=Arabic}--\p{Script=Latin}--\p{Script=Common}]",
    regex.VERSION1,
)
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
    r"(?<![\p{L}\p{N}'\u2019\u2032])\p{Nd}+(?:[,،\u066C]\p{Nd}{3}(?!\p{Nd}))*(?![\p{L}\p{N}'\u2019\u2032])"
)
_FRANCO_GLUED_PREFIX_NUMBER = re.compile(
    r"(?<![A-Za-z0-9'\u2019\u2032])(?:w|b|f|l|el|al|wel|bel|fel|lel|s|j)([0-9]+)(?![A-Za-z0-9'\u2019\u2032])",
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
_FRANCO_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*")
_EMPHATIC_UPPER = frozenset("SDTZH")

_FRANCO_NORM_TABLE = str.maketrans({
    **dict(zip("٠١٢٣٤٥٦٧٨٩\u06F0\u06F1\u06F2\u06F3\u06F4\u06F5\u06F6\u06F7\u06F8\u06F9", "01234567890123456789")),
    "،": ",",
    "؟": "?",
    "؛": ";",
    "\u2018": "'",
    "\u2019": "'",
    "\u2032": "'",
    "\u02BC": "'",
})
_TARGET_DIGITS = str.maketrans("0123456789\u06F0\u06F1\u06F2\u06F3\u06F4\u06F5\u06F6\u06F7\u06F8\u06F9", "٠١٢٣٤٥٦٧٨٩٠١٢٣٤٥٦٧٨٩")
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


def normalize_arabic_orthography(text, normalize_teh_marbuta=False):
    """Normalize Arabic orthographic variants for secondary diagnostic evaluation only."""
    text = normalize_text(text)
    text = _TASHKEEL_TATWEEL_RE.sub("", text)
    text = text.translate(_ORTHO_MAP_TEH if normalize_teh_marbuta else _ORTHO_MAP)
    return " ".join(text.split())


def _remove_emoji(text):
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


def normalize_franco_source(text):
    """Normalize Franco source: unify Arabic digits/punct/apostrophes, strip stray Arabic marks, smart-lowercase."""
    text = _TASHKEEL_TATWEEL_RE.sub("", text.translate(_FRANCO_NORM_TABLE))
    text = smart_lowercase_franco(text)
    return " ".join(text.split())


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


def clean_dataset_pair(franco, egyptian):
    """Clean an already normalized aligned pair and classify its dataset-specific noise."""
    source, source_emoji = _remove_emoji(franco)
    target, target_emoji = _remove_emoji(egyptian)
    cases = []
    rejection = []

    # Strip Wikipedia edit-link artifacts from targets (and matching Franco brackets) instead of dropping rows.
    target_no_wiki, wiki_eg_n = _WIKI_EDIT_EG_RE.subn("", target)
    source_no_wiki, wiki_fr_n = _WIKI_EDIT_FR_RE.subn("", source)
    if wiki_eg_n or wiki_fr_n:
        cases.append("wiki_edit_artifact_stripped")
        target = " ".join(target_no_wiki.split())
        source = " ".join(source_no_wiki.split())

    if source_emoji:
        cases.append("emoji_in_franco")
    if target_emoji:
        cases.append("emoji_in_egyptian")
    if "\uFFFD" in source or "\uFFFD" in target:
        rejection.append("replacement_char_corrupted")
    if _ARABIC_LETTER.search(source):
        rejection.append("arabic_letters_in_franco")
    if _LATIN_LETTER.search(target):
        rejection.append("latin_letters_in_egyptian")
    if _has_foreign_letters(source) or _has_foreign_letters(target):
        rejection.append("foreign_script_letters")
    if _WEB_REFERENCE.search(source) or _WEB_REFERENCE.search(target):
        rejection.append("url_or_email")
    if _HTML_MARKUP.search(source) or _HTML_MARKUP.search(target):
        rejection.append("html_markup")
    if _PHONE_NUMBER.search(source) or _PHONE_NUMBER.search(target):
        rejection.append("phone_number")

    # Normalize Franco digits (٠–٩ -> 0–9), punctuation (،/؟/؛), apostrophes (’/′ -> '), stray marks, and smart case.
    source = normalize_franco_source(source)
    if not source or not target:
        rejection.append("blank_after_cleaning")

    if _ASCII_DIGITS.search(target):
        cases.append("western_digits_in_egyptian")
        if _ARABIC_INDIC_DIGITS.search(target):
            cases.append("mixed_digit_scripts_in_egyptian")
    if _DATE_LIKE.search(source) or _DATE_LIKE.search(target):
        cases.append("date_like_sequence")
    if source and target:
        rejection.extend(_number_mismatch_reasons(source, target))
        if not is_valid_length_ratio(source, target):
            cases.append("length_ratio_outside_bounds")

    return source, target.translate(_TARGET_DIGITS), cases + rejection, rejection
