"""Corpus CER/WER and pair exact-match accuracy on decoded strings."""

from rapidfuzz.distance import Levenshtein


def evaluate_predictions(predictions, references):
    """Score strings as supplied. Notebooks explicitly use normalized references."""
    if not references or len(predictions) != len(references):
        raise ValueError("Need equal, non-empty prediction/reference lists")
    if any(not reference.strip() for reference in references):
        raise ValueError("References must contain text")
    character_errors = sum(Levenshtein.distance(ref, pred)
                           for pred, ref in zip(predictions, references))
    word_errors = sum(Levenshtein.distance(ref.split(), pred.split())
                      for pred, ref in zip(predictions, references))
    return {
        "cer": character_errors / sum(map(len, references)),
        "wer": word_errors / sum(len(ref.split()) for ref in references),
        "exact_match": sum(pred == ref for pred, ref in zip(predictions, references))
                       / len(references),
        "pairs": len(references),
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
