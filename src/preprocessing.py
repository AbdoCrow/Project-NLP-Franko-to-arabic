"""Minimal normalization of in-memory strings; never edit the source CSV."""

import re
import unicodedata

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
