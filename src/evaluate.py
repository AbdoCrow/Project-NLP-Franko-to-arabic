"""Corpus CER/WER, orthographic CER, exact-match accuracy, and slice metrics."""

import re

from rapidfuzz.distance import Levenshtein

from src.preprocessing import normalize_arabic_orthography

_ARABIC_RE = re.compile(r"[\u0621-\u064A\u0671-\u06D3]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def _corpus_scores(predictions, references):
    character_errors = sum(
        Levenshtein.distance(ref, pred) for pred, ref in zip(predictions, references)
    )
    word_errors = sum(
        Levenshtein.distance(ref.split(), pred.split()) for pred, ref in zip(predictions, references)
    )
    ref_chars = max(sum(map(len, references)), 1)
    ref_words = max(sum(len(ref.split()) for ref in references), 1)
    exact = sum(pred == ref for pred, ref in zip(predictions, references)) / len(references)
    return character_errors / ref_chars, word_errors / ref_words, exact


def evaluate_predictions(predictions, references):
    """Score strings as supplied plus secondary orthographically normalized metrics."""
    if not references or len(predictions) != len(references):
        raise ValueError("Need equal, non-empty prediction/reference lists")
    if any(not reference.strip() for reference in references):
        raise ValueError("References must contain text")
    cer, wer, exact = _corpus_scores(predictions, references)
    norm_preds = [normalize_arabic_orthography(pred) for pred in predictions]
    norm_refs = [normalize_arabic_orthography(ref) for ref in references]
    ortho_cer, ortho_wer, ortho_exact = _corpus_scores(norm_preds, norm_refs)
    return {
        "cer": cer,
        "wer": wer,
        "exact_match": exact,
        "ortho_cer": ortho_cer,
        "ortho_wer": ortho_wer,
        "ortho_exact_match": ortho_exact,
        "pairs": len(references),
    }


def evaluate_slices(records, min_ratio=0.50, max_ratio=1.35):
    """Break down evaluation across length-ratio and script-composition slices."""
    if not records:
        return {}

    groups = {
        "all": list(records),
        "ratio_clean": [],
        "ratio_outlier": [],
        "franco_clean": [],
        "arabic_in_franco": [],
    }
    for row in records:
        franco = row["Franco"]
        egyptian = row["Egyptian"]
        ratio = len(egyptian) / max(len(franco), 1)
        if min_ratio <= ratio <= max_ratio:
            groups["ratio_clean"].append(row)
        else:
            groups["ratio_outlier"].append(row)

        has_latin = bool(_LATIN_RE.search(franco))
        has_arabic = bool(_ARABIC_RE.search(franco))
        if has_latin:
            groups["franco_clean"].append(row)
        elif has_arabic:
            groups["arabic_in_franco"].append(row)

    return {
        name: evaluate_predictions(
            [row["prediction"] for row in group],
            [row["Egyptian"] for row in group],
        )
        for name, group in groups.items()
        if group
    }


def evaluate_by_length(records, length_key=None, buckets=None):
    """Group by a chosen token length, or by max(source, reference) by default."""
    if buckets is None:
        buckets = [(0, 60), (60, 120), (120, 250), (250, float("inf"))]
    results = {}
    for low, high in buckets:
        group = [row for row in records if low < (
            row[length_key] if length_key else max(row["source_tokens"], row["target_tokens"])) <= high]
        if group:
            label = f"{low + 1}-{int(high)}" if high != float("inf") else f">{low}"
            results[label] = evaluate_predictions([row["prediction"] for row in group],
                                                   [row["Egyptian"] for row in group])
    return results
