"""Minimal normalization of in-memory strings; never edit the source CSV."""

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
_STANDALONE_NUMBER = regex.compile(r"(?<![\p{L}\p{N}'\u2019])\p{Nd}+(?![\p{L}\p{N}'\u2019])")
_DATE_LIKE = re.compile(r"(?<!\d)\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}(?!\d)")
_WEB_REFERENCE = re.compile(r"https?://|www\.|\b[^\W_][\w.+-]*@[\w.-]+\.\w+", re.IGNORECASE)
_TARGET_DIGITS = str.maketrans("0123456789\u06F0\u06F1\u06F2\u06F3\u06F4\u06F5\u06F6\u06F7\u06F8\u06F9", "٠١٢٣٤٥٦٧٨٩٠١٢٣٤٥٦٧٨٩")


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


def clean_dataset_pair(franco, egyptian):
    """Clean an already normalized aligned pair and classify its dataset-specific noise."""
    source, source_emoji = _remove_emoji(franco)
    target, target_emoji = _remove_emoji(egyptian)
    cases = []
    rejection = []
    if source_emoji:
        cases.append("emoji_in_franco")
    if target_emoji:
        cases.append("emoji_in_egyptian")
    if _ARABIC_LETTER.search(source):
        rejection.append("arabic_letters_in_franco")
    if _LATIN_LETTER.search(target):
        rejection.append("latin_letters_in_egyptian")
    if not source or not target:
        rejection.append("blank_after_cleaning")

    if _ASCII_DIGITS.search(target):
        cases.append("western_digits_in_egyptian")
        if _ARABIC_INDIC_DIGITS.search(target):
            cases.append("mixed_digit_scripts_in_egyptian")
    if _DATE_LIKE.search(source) or _DATE_LIKE.search(target):
        cases.append("date_like_sequence")
    if _STANDALONE_NUMBER.search(source) and not any(ch.isdecimal() for ch in target):
        cases.append("source_number_without_target_digits")
    if _WEB_REFERENCE.search(source) or _WEB_REFERENCE.search(target):
        cases.append("url_or_email")
    if source and target and not 0.55 <= len(target) / len(source) <= 1.30:
        cases.append("length_ratio_outside_0.55_to_1.30")

    return source, target.translate(_TARGET_DIGITS), cases + rejection, rejection
