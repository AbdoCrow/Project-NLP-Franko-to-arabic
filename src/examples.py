import gzip
import hashlib
import json
import re
from contextlib import contextmanager

from src.preprocessing import clean_dataset_pair, is_valid_length_ratio, normalize_text

BOS_TOKEN, EOS_TOKEN = "<bos>", "<eos>"
DEFAULT_MAX_LINE_CHARS = 300

# Abbreviations, single-letter initials, and leading list markers that should not end a sentence.
_NO_SPLIT_BEFORE_DOT = re.compile(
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
_CANDIDATE_SENTENCE_BOUNDARY = re.compile(r'([.!?؟]+["\'”’»)\]]*)\s+')
_HAS_ALNUM_RE = re.compile(r"[A-Za-z0-9\u0621-\u064A\u0660-\u0669\u06F0-\u06F9]")


def split_sentences(text):
    """Split text on sentence boundaries while guarding abbreviations, initials, and numbered lists."""
    parts = []
    start = 0
    for match in _CANDIDATE_SENTENCE_BOUNDARY.finditer(text):
        punct = match.group(1)
        seg = text[start:match.end(1)].strip()
        if not seg or not _HAS_ALNUM_RE.search(seg):
            continue
        if punct == "." and _NO_SPLIT_BEFORE_DOT.search(seg):
            continue
        parts.append(seg)
        start = match.end()
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def split_aligned_sentences(source, target, max_chars=DEFAULT_MAX_LINE_CHARS):
    """Split an aligned >max_chars line into sentence pairs when counts match and every sub-pair is well-aligned."""
    if not max_chars or (len(source) <= max_chars and len(target) <= max_chars):
        return [(source, target)]
    fr_sents = split_sentences(source)
    eg_sents = split_sentences(target)
    if len(fr_sents) <= 1 or len(fr_sents) != len(eg_sents):
        return [(source, target)]
    for fs, es in zip(fr_sents, eg_sents):
        if len(fs) < 2 or len(es) < 2:
            return [(source, target)]
        if not (_HAS_ALNUM_RE.search(fs) and _HAS_ALNUM_RE.search(es)):
            return [(source, target)]
        if not is_valid_length_ratio(fs, es):
            return [(source, target)]
    return list(zip(fr_sents, eg_sents))


def _aligned_pairs_with_fallback(franco, egyptian, unit="line"):
    """Yield (source, target, is_fallback), aligning nonblank lines when counts match."""
    if unit == "line":
        source_lines = [
            s for line in franco.replace(r"\n", "\n").splitlines()
            if (s := normalize_text(line))
        ]
        target_lines = [
            t for line in egyptian.replace(r"\n", "\n").splitlines()
            if (t := normalize_text(line))
        ]
        if source_lines and len(source_lines) == len(target_lines):
            for source, target in zip(source_lines, target_lines):
                yield source, target, False
            return
    elif unit != "row":
        raise ValueError("example unit must be 'line' or 'row'")

    source, target = normalize_text(franco), normalize_text(egyptian)
    if source and target:
        yield source, target, (unit == "line")


def aligned_pairs(franco, egyptian, unit="line"):
    """Use corresponding nonblank lines when their counts match, else the whole pair."""
    for source, target, _ in _aligned_pairs_with_fallback(franco, egyptian, unit):
        yield source, target


def _example(parent_id, part, source_tokens, target_tokens, bos, eos, fallback=False):
    record = {
        "ID": parent_id,
        "part": part,
        "source": [*source_tokens, eos],
        "target": [bos, *target_tokens, eos],
    }
    if fallback:
        record["fallback"] = True
    return record


@contextmanager
def example_writer(path):
    # A fixed gzip timestamp also makes repeated exports byte-for-byte reproducible.
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=1, mtime=0) as stream:
            yield stream


def source_digest(source):
    return hashlib.sha256(source.lower().encode("utf-8")).digest()


def collect_record_examples(row, unit, dev_sources, fold, audit=None, max_line_chars=DEFAULT_MAX_LINE_CHARS):
    """Clean paired segments (sub-splitting aligned long lines) before comparing against held-out source text."""
    examples, skipped = [], 0
    part = 0
    split_limit = max_line_chars if (unit == "line" and max_line_chars and max_line_chars > 0) else None
    for source, target, is_fallback in _aligned_pairs_with_fallback(row["Franco"], row["Egyptian"], unit):
        segments = (
            split_aligned_sentences(source, target, max_chars=split_limit)
            if (not is_fallback and split_limit is not None)
            else [(source, target)]
        )
        was_split = len(segments) > 1
        kept_dev_segments = []
        for seg_source, seg_target in segments:
            part += 1
            cleaned_source, cleaned_target, cases, rejection = clean_dataset_pair(seg_source, seg_target)
            if was_split:
                cases = [*cases, "long_line_sentence_split"]
            if audit is not None:
                audit.record(row["ID"], part, seg_source, seg_target, is_fallback, cases, rejection)
            if rejection:
                continue
            key = source_digest(cleaned_source)
            if fold == "dev":
                dev_sources.add(key)
                if was_split:
                    kept_dev_segments.append(cleaned_source)
            elif key in dev_sources:
                skipped += 1
                continue
            examples.append(_example(
                row["ID"], part, cleaned_source.split(), cleaned_target.split(),
                BOS_TOKEN, EOS_TOKEN, fallback=is_fallback,
            ))
        if was_split and fold == "dev" and len(kept_dev_segments) > 1:
            dev_sources.add(source_digest(" ".join(kept_dev_segments)))
    return examples, skipped


def write_examples(stream, examples):
    for example in examples:
        line = json.dumps(example, ensure_ascii=False, separators=(",", ":"))
        stream.write((line + "\n").encode("utf-8"))


def write_record_examples(stream, row, unit, dev_sources, fold, max_line_chars=DEFAULT_MAX_LINE_CHARS):
    """Write sanitized examples, keeping the original count-and-overlap interface."""
    examples, skipped = collect_record_examples(
        row, unit, dev_sources, fold, max_line_chars=max_line_chars,
    )
    write_examples(stream, examples)
    return len(examples), skipped


def iter_examples(path):
    """Stream word tokens. Feed target[:-1] to the decoder and use target[1:] as labels."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def iter_encoded_examples(path, encode_source, encode_target, *, bos_id, eos_id):
    """Use plain-text encoders fitted on train and the vocabulary's boundary IDs."""
    for row in iter_examples(path):
        # Joining recovers the exact cleaned text. Only the outer entries are structural.
        source = " ".join(row["source"][:-1])
        target = " ".join(row["target"][1:-1])
        yield _example(row["ID"], row["part"], encode_source(source), encode_target(target),
                       bos_id, eos_id, fallback=row.get("fallback", False))
