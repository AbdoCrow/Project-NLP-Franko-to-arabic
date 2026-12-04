"""Protected span masking/restoration, corpus pass-through mining, and Arabizi augmentation."""

import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from src.lexicons import (
    ENGLISH_BRIDGE_WORDS,
    ENGLISH_LEADING_BRIDGE_WORDS,
    FRANCO_COLLISION_BLOCKLIST,
    FRANCO_HYPHEN_PREFIXES,
    is_english_word,
)

# Private-Use sentinel character (1 token, never collides with normal Franco/Arabic text).
SPAN_CHAR = "\uE000"

_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A\u0671-\u06D3]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
_ASCII_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
_ARABIC_PREFIX_DIGIT_RE = re.compile(r"^(?:El|Al|Wel|Bel|Fel|Lel)[0-9]")
_ARABIZI_WORD_DIGIT_RE = re.compile(r"[235789]")
_PASSTHROUGH_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z][A-Za-z0-9+#.-]{1,23}(?![A-Za-z0-9_])")
_SIMPLE_WORD_RE = re.compile(r"\b[A-Za-z0-9_]+\b")
_ALPHA_WORD_RE = re.compile(r"(?<![A-Za-z0-9_'-])[A-Za-z]{2,}(?![A-Za-z0-9_'-])")
_SIMPLE_TERM_RE = re.compile(r"^[A-Za-z0-9_]+$")

_KNOWN_FILE_EXTS = (
    r"py|js|ts|tsx|jsx|java|cpp|cc|cxx|hpp|c|h|cs|go|rs|rb|php|sh|bat|ps1|"
    r"json|yaml|yml|toml|ini|xml|csv|tsv|txt|pdf|pptx|ppt|docx|doc|xlsx|xls|"
    r"html|htm|css|scss|md|sql|log|zip|tar|gz|rar|exe|dll|png|jpg|jpeg|gif|svg|"
    r"mp4|mp3|wav|pt|pth|ckpt|onnx|ipynb"
)

# Tier 1: competition-safe structured spans (never touch Arabizi digits embedded in words).
_TIER1_PATTERNS = [
    # URLs and emails
    r"https?://[^\s<>\"')\]،؛؟]+|www\.[^\s<>\"')\]،؛؟]+",
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    # Localhost host:port, Windows, absolute Unix, and relative file paths with known extensions
    r"\blocalhost:[0-9]{2,5}\b",
    r"[A-Za-z]:\\[^\s\"'،؛؟<>|]+",
    r"(?<![A-Za-z0-9])/(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]+",
    rf"\b[A-Za-z0-9_-]+(?:/[A-Za-z0-9._-]+)+\.(?:{_KNOWN_FILE_EXTS})\b",
    # Filenames with common extensions (including leading-dot like .pptx)
    rf"(?<![A-Za-z0-9])(?:[A-Za-z0-9_-]*)\.(?:{_KNOWN_FILE_EXTS})\b",
    # Web domains
    r"\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:com|org|net|edu|gov|io|ai|eg|co|uk|dev|app)\b",
    # Code / complexity / slash-acronym / tech-version tokens
    r"O\([A-Za-z0-9^*/+\- ]{1,16}\)",
    r"\b[A-Z]{2,5}/[A-Z]{2,5}\b",
    r"\b[A-Za-z]+(?:\+\+|#)(?=\s|$|[,.;:!?،؛؟\"'])",
    r"\b[A-Z]{2,}(?:-)?[0-9]+[A-Za-z]*\b",
    # Clock times (e.g., 2:45 AM, 11:30 PM, 10:00)
    r"\b[0-9]{1,2}:[0-9]{2}(?::[0-9]{2})?(?:\s?(?:AM|PM|am|pm))?\b",
    # Comma-formatted numbers, decimals, ratios, numeric units, hashtags, percentages, integers
    r"(?<![A-Za-z0-9'])#?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?%?(?![A-Za-z0-9'])",
    r"(?<![A-Za-z0-9'])#?[0-9]+\.[0-9]+%?(?![A-Za-z0-9'])",
    r"(?<![A-Za-z0-9'])[0-9]+/[0-9]+(?:/[0-9]+)?(?![A-Za-z0-9'])",
    r"(?<![A-Za-z0-9'])(?:[0-9]{2,}|[0-9]+\.[0-9]+|[014])(?:ms|us|ns|px|fps|kg|km|cm|mm)(?![A-Za-z0-9'])",
    r"(?<![A-Za-z0-9'])[0-9]+(?:\.[0-9]+)?(?:Hz|kHz|MHz|GHz|KB|MB|GB|TB|PB|EGP|USD|EUR)(?![A-Za-z0-9'])",
    r"(?<![A-Za-z0-9'])#[0-9]+(?![A-Za-z0-9'])",
    r"(?<![A-Za-z0-9'])[0-9]+%(?![A-Za-z0-9'])",
    r"(?<![A-Za-z0-9'])[0-9]+(?![A-Za-z0-9'])",
]
STRUCTURED_SPAN_RE = re.compile("|".join(_TIER1_PATTERNS))

# Tier 2: interactive-demo English/code spans (CLI flags, snake_case, kebab-case packages, ALL-CAPS, CamelCase).
_TIER2_PATTERNS = [
    r"(?<![A-Za-z0-9-])--[A-Za-z][A-Za-z0-9-]*",
    r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b",
    r"\b[a-z]{2,}(?:-[a-z0-9]{2,})+\b",
    r"\b[A-Z]{2,6}s?\b",
    r"\b[A-Za-z]*[a-z][A-Z][A-Za-z]*\b",
    r"\b[A-Z][A-Za-z]*-[A-Z][A-Za-z]*\b",
    r"\b[A-Z][a-z]+[014][A-Za-z0-9]*\b",
]
ENGLISH_TECH_SPAN_RE = re.compile("|".join(_TIER2_PATTERNS))


def _is_franco_hyphenated(token):
    """Reject hyphenated Egyptian Franco compounds (e.g. el-gam3a, wel-beit, El-Tejareb, ba3d-keda)."""
    if "-" not in token or token.startswith("--"):
        return False
    parts = token.split("-")
    if parts[0].lower() in FRANCO_HYPHEN_PREFIXES:
        return True
    # Reject Arabizi-digit words mixed with lowercase letters (e.g. ba3d-keda, 7a2ee2a-di).
    for part in parts:
        if _LATIN_LETTER_RE.search(part) and _ARABIZI_WORD_DIGIT_RE.search(part):
            return True
    return False


@lru_cache(maxsize=16)
def _prepare_terms_matcher(terms_tuple):
    cleaned = sorted({t.strip() for t in terms_tuple if t and t.strip()}, key=len, reverse=True)
    if not cleaned:
        return frozenset(), None, True
    simple = frozenset(t for t in cleaned if _SIMPLE_TERM_RE.match(t))
    complex_terms = [t for t in cleaned if t not in simple]
    all_require_alnum = all(_ASCII_ALNUM_RE.search(t) is not None for t in cleaned)
    if not complex_terms:
        return simple, None, all_require_alnum
    parts = []
    for term in complex_terms:
        prefix = r"\b" if term[0].isalnum() else ""
        suffix = r"\b" if term[-1].isalnum() else ""
        parts.append(prefix + re.escape(term) + suffix)
    return simple, re.compile("|".join(parts)), all_require_alnum


def load_keep_terms(keep_terms=None, keep_terms_file=None, base_terms=None):
    """Merge base pass-through terms, wordlist file (collision-filtered), and explicit CLI overrides."""
    merged = []
    seen = set()

    def _add(term):
        cleaned = term.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            merged.append(cleaned)

    if base_terms:
        for term in base_terms:
            _add(term)

    if keep_terms_file is not None:
        with Path(keep_terms_file).open("r", encoding="utf-8-sig") as stream:
            for raw_line in stream:
                term = raw_line.split("#", 1)[0].strip()
                if not term:
                    continue
                if " " not in term and not term.isupper() and term.lower() in FRANCO_COLLISION_BLOCKLIST:
                    continue
                _add(term)

    if keep_terms:
        items = keep_terms.split(",") if isinstance(keep_terms, str) else keep_terms
        for term in items:
            _add(term)

    return merged or None


def mine_passthrough_lexicon(train_path, min_freq=50, min_rate=0.85, max_terms=500):
    """Mine competition-safe pass-through Latin tokens strictly from the training split."""
    total_counts = Counter()
    kept_counts = Counter()
    with Path(train_path).open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            franco, egyptian = row["Franco"], row["Egyptian"]
            if not is_clean_training_pair(franco, egyptian):
                continue
            seen_in_row = set()
            for match in _PASSTHROUGH_TOKEN_RE.finditer(franco):
                token = match.group(0).rstrip(".")
                if len(token) < 2 or token in seen_in_row:
                    continue
                if not token.isupper() and token.lower() in FRANCO_COLLISION_BLOCKLIST:
                    continue
                if STRUCTURED_SPAN_RE.fullmatch(token):
                    continue
                seen_in_row.add(token)
                total_counts[token] += 1
                pos = egyptian.find(token)
                while pos != -1:
                    if _has_clean_boundaries(egyptian, pos, len(token)):
                        kept_counts[token] += 1
                        break
                    pos = egyptian.find(token, pos + 1)

    selected = [
        (token, count)
        for token, count in total_counts.items()
        if count >= min_freq and (kept_counts[token] / count) >= min_rate
    ]
    selected.sort(key=lambda item: (-item[1], item[0]))
    if max_terms is not None:
        selected = selected[:max_terms]
    return [token for token, _ in selected]


def _trim_match_span(text, start, end):
    """Strip trailing sentence punctuation from URLs/paths so punctuation stays outside the span."""
    segment = text[start:end]
    if segment.startswith(("http://", "https://", "www.")):
        stripped = segment.rstrip(".,;:!?،؛؟)\"'")
        end = start + len(stripped)
    elif len(segment) > 3 and segment[1:3] == ":\\":
        stripped = segment.rstrip(",;:!?،؛؟)\"'")
        end = start + len(stripped)
    return start, end


def _absorb_leading_bridge_words(text, start, min_start):
    """Extend an English span start leftwards over unambiguous leading bridge words (e.g. 'the', 'before')."""
    while start > min_start and text[start - 1] == " ":
        word_end = start - 1
        word_start = word_end
        while word_start > min_start and text[word_start - 1].isalpha():
            word_start -= 1
        if word_start == word_end:
            break
        if word_start > min_start and not text[word_start - 1].isspace():
            break
        word = text[word_start:word_end]
        if word.isascii() and word.lower() in ENGLISH_LEADING_BRIDGE_WORDS:
            start = word_start
        else:
            break
    return start


def _merge_english_phrases(text, selected):
    """Merge adjacent English spans (and short English bridge words between them) into single spans."""
    if not selected:
        return selected

    expanded = []
    prev_end = 0
    for start, end, span_text in selected:
        if _LATIN_LETTER_RE.search(span_text):
            start = _absorb_leading_bridge_words(text, start, prev_end)
            span_text = text[start:end]
        expanded.append((start, end, span_text))
        prev_end = end

    merged = [expanded[0]]
    for start, end, span_text in expanded[1:]:
        prev_start, prev_end, prev_text = merged[-1]
        gap = text[prev_end:start]
        both_alpha = bool(_LATIN_LETTER_RE.search(prev_text) and _LATIN_LETTER_RE.search(span_text))
        can_merge = False
        if both_alpha and "\n" not in gap:
            stripped_gap = gap.strip()
            if not stripped_gap:
                can_merge = True
            else:
                gap_words = stripped_gap.split()
                if (
                    len(gap_words) <= 2
                    and all(w.isascii() and w.isalpha() and w.lower() in ENGLISH_BRIDGE_WORDS for w in gap_words)
                ):
                    can_merge = True
        if can_merge:
            merged[-1] = (prev_start, end, text[prev_start:end])
        else:
            merged.append((start, end, span_text))
    return merged


def _collect_candidate_spans(text, preserve_english=False, extra_terms=None,
                             preserve_english_words=False):
    """Find non-overlapping protected spans sorted left-to-right."""
    candidates = []
    use_tier2 = preserve_english or preserve_english_words

    if extra_terms:
        simple_terms, complex_pattern, _ = _prepare_terms_matcher(tuple(extra_terms))
        if simple_terms:
            for match in _SIMPLE_WORD_RE.finditer(text):
                if match.group(0) in simple_terms:
                    candidates.append((match.start(), match.end()))
        if complex_pattern is not None:
            for match in complex_pattern.finditer(text):
                candidates.append((match.start(), match.end()))

    for match in STRUCTURED_SPAN_RE.finditer(text):
        start, end = _trim_match_span(text, match.start(), match.end())
        if end > start:
            candidates.append((start, end))

    if use_tier2:
        for match in ENGLISH_TECH_SPAN_RE.finditer(text):
            token = match.group(0)
            if _ARABIC_PREFIX_DIGIT_RE.match(token) or _is_franco_hyphenated(token):
                continue
            candidates.append((match.start(), match.end()))

    if preserve_english_words:
        for match in _ALPHA_WORD_RE.finditer(text):
            if is_english_word(match.group(0)):
                candidates.append((match.start(), match.end()))

    # Keep longest match on overlap, then resolve left-to-right.
    candidates.sort(key=lambda span: (span[0], -(span[1] - span[0])))
    selected = []
    last_end = 0
    for start, end in candidates:
        if start >= last_end:
            selected.append((start, end, text[start:end]))
            last_end = end

    if preserve_english_words:
        selected = _merge_english_phrases(text, selected)
    return selected


def mask_source_spans(text, preserve_english=False, extra_terms=None,
                      preserve_english_words=False):
    """Replace protected spans in Franco input with SPAN_CHAR and return (masked_text, spans)."""
    selected = _collect_candidate_spans(
        text,
        preserve_english=preserve_english,
        extra_terms=extra_terms,
        preserve_english_words=preserve_english_words,
    )
    if not selected:
        return text, []

    parts = []
    spans = []
    cursor = 0
    for start, end, span_text in selected:
        parts.append(text[cursor:start])
        parts.append(SPAN_CHAR)
        spans.append(span_text)
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts), spans


def _has_clean_boundaries(text, pos, length):
    if text[pos].isalnum() and pos > 0 and text[pos - 1].isalnum():
        return False
    end = pos + length
    if text[end - 1].isalnum() and end < len(text) and text[end].isalnum():
        return False
    return True


def mask_paired_spans(franco, egyptian, extra_terms=None):
    """Replace candidate spans with SPAN_CHAR in both strings only when identical spans align in order."""
    if _ASCII_ALNUM_RE.search(egyptian) is None:
        if not extra_terms or _prepare_terms_matcher(tuple(extra_terms))[2]:
            return franco, egyptian, []
    candidates = _collect_candidate_spans(franco, preserve_english=True, extra_terms=extra_terms)
    if not candidates:
        return franco, egyptian, []

    fr_matches = []
    eg_matches = []
    matched_spans = []
    eg_cursor = 0

    for f_start, f_end, span_text in candidates:
        search_from = eg_cursor
        found_pos = -1
        while True:
            pos = egyptian.find(span_text, search_from)
            if pos == -1:
                break
            if _has_clean_boundaries(egyptian, pos, len(span_text)):
                found_pos = pos
                break
            search_from = pos + 1

        if found_pos != -1:
            fr_matches.append((f_start, f_end))
            eg_matches.append((found_pos, found_pos + len(span_text)))
            matched_spans.append(span_text)
            eg_cursor = found_pos + len(span_text)

    if not matched_spans:
        return franco, egyptian, []

    def _apply(text, spans_pos):
        out = []
        cursor = 0
        for s, e in spans_pos:
            out.append(text[cursor:s])
            out.append(SPAN_CHAR)
            cursor = e
        out.append(text[cursor:])
        return "".join(out)

    return _apply(franco, fr_matches), _apply(egyptian, eg_matches), matched_spans


def restore_spans(predicted_text, spans):
    """Substitute predicted SPAN_CHAR slots back to original spans in order."""
    if not spans and SPAN_CHAR not in predicted_text:
        return predicted_text, True

    emitted_count = predicted_text.count(SPAN_CHAR)
    out = []
    span_idx = 0
    for ch in predicted_text:
        if ch == SPAN_CHAR:
            if span_idx < len(spans):
                out.append(spans[span_idx])
                span_idx += 1
        else:
            out.append(ch)
    return "".join(out), (emitted_count == len(spans))


def is_clean_training_pair(franco, egyptian):
    """Reject corrupted training targets where Egyptian is pure/mostly Latin noise."""
    if not franco or not egyptian or SPAN_CHAR in franco or SPAN_CHAR in egyptian:
        return False
    if _LATIN_LETTER_RE.search(egyptian) is None:
        return True
    eg_ar = len(_ARABIC_LETTER_RE.findall(egyptian))
    eg_la = len(_LATIN_LETTER_RE.findall(egyptian))
    if eg_la > 0 and eg_ar == 0:
        return False
    if eg_la > eg_ar and eg_la >= 10:
        return False
    return True


_LOWER_FRANCO_WORD_RE = re.compile(r"^[a-z0-9']+$")
_ELONGATED_LATIN_RE = re.compile(r"([a-z])\1{2,}")
_CONSONANTS = frozenset("bcdfghjklmnpqrstvwxyz2356789")
_DROPPABLE_VOWELS = frozenset("aei")
_ELONGATABLE_VOWELS = frozenset("aeiouy")


def _drop_one_internal_vowel(token, rng):
    """Drop a single unstressed internal vowel between consonants (e.g. nazel -> nazl, lazem -> lazm)."""
    if len(token) < 5:
        return token
    positions = [
        idx for idx in range(1, len(token) - 1)
        if token[idx] in _DROPPABLE_VOWELS
        and token[idx - 1] in _CONSONANTS
        and token[idx + 1] in _CONSONANTS
    ]
    if not positions:
        return token
    drop_idx = rng.choice(positions)
    return token[:drop_idx] + token[drop_idx + 1:]


def _elongate_one_letter(token, rng):
    """Stretch a vowel or final Latin letter 3-5x (e.g. bokra -> bokraaaa, keteer -> keteeeeer)."""
    if len(token) < 4 or _ELONGATED_LATIN_RE.search(token):
        return token
    runs = []
    idx = 0
    while idx < len(token):
        ch = token[idx]
        end = idx + 1
        while end < len(token) and token[end] == ch:
            end += 1
        if ch in _ELONGATABLE_VOWELS or (end == len(token) and ch.isalpha()):
            runs.append((idx, end, ch))
        idx = end
    if not runs:
        return token
    start, end, ch = rng.choice(runs)
    return token[:start] + (ch * rng.randint(3, 5)) + token[end:]


def augment_franco_for_training(franco, egyptian, rng, prob=0.12):
    """Apply lightweight, target-conditioned Arabizi spelling and elongation augmentation for training only."""
    if rng.random() > prob:
        return franco

    has_ghain = "غ" in egyptian
    has_khaa = "خ" in egyptian
    has_qaf = "ق" in egyptian
    has_initial_qaf = any(w.startswith("ق") for w in egyptian.split())
    has_alef_qaf = ("أق" in egyptian or "اق" in egyptian or "أع" in egyptian or "اع" in egyptian)

    tokens = franco.split(" ")
    out_tokens = []
    for tok in tokens:
        if SPAN_CHAR in tok:
            out_tokens.append(tok)
            continue

        # Toggle el- / wel- / bel- / fel- / lel- hyphenation on lowercase words.
        if "-" in tok and rng.random() < 0.4:
            parts = tok.split("-", 1)
            if parts[0].lower() in ("el", "wel", "bel", "fel", "lel") and _LOWER_FRANCO_WORD_RE.match(parts[1]):
                out_tokens.append(parts[0] + " " + parts[1])
                continue

        if _LOWER_FRANCO_WORD_RE.match(tok):
            updated = tok
            if has_ghain and ("gh" in updated or "3'" in updated) and rng.random() < 0.5:
                if "3'" in updated:
                    updated = updated.replace("3'", "8")
                elif "gh" in updated:
                    updated = updated.replace("gh", "8" if rng.random() < 0.5 else "3'")
            if has_khaa and rng.random() < 0.4:
                if "kh" in updated:
                    updated = updated.replace("kh", "5")
                elif "5" in updated:
                    updated = updated.replace("5", "kh")
            if has_initial_qaf and len(updated) >= 4 and updated.startswith("2") and updated[1] in "aeio" and rng.random() < 0.25:
                updated = updated[1:]
            elif has_qaf and rng.random() < 0.25:
                if "q" in updated:
                    updated = updated.replace("q", "2")
                elif "2" in updated:
                    updated = updated.replace("2", "q", 1)
            if has_alef_qaf and updated.startswith(("a2", "a3")) and len(updated) >= 4 and rng.random() < 0.35:
                updated = "2" + updated
            if len(updated) >= 5 and rng.random() < 0.15:
                updated = _drop_one_internal_vowel(updated, rng)
            out_tokens.append(updated)
        else:
            out_tokens.append(tok)

    # Stretch at most one eligible word per augmented sentence (~30% of augmented pairs) for elongation robustness.
    if rng.random() < 0.30:
        elongatable = [
            idx for idx, tok in enumerate(out_tokens)
            if SPAN_CHAR not in tok
            and len(tok) >= 4
            and _LOWER_FRANCO_WORD_RE.match(tok)
            and any(ch.isalpha() for ch in tok)
            and not _ELONGATED_LATIN_RE.search(tok)
        ]
        if elongatable:
            pick = rng.choice(elongatable)
            out_tokens[pick] = _elongate_one_letter(out_tokens[pick], rng)

    return " ".join(out_tokens)
