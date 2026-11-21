"""Minimal normalization of in-memory strings; never edit the source CSV."""

import unicodedata


def normalize_text(text):
    """Keep spelling, case, punctuation, and numerals; normalize whitespace."""
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.replace("\\n", "\n").split())
