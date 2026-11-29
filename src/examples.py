import gzip
import hashlib
import json
from contextlib import contextmanager

from src.preprocessing import clean_dataset_pair, normalize_text

BOS_TOKEN, EOS_TOKEN = "<bos>", "<eos>"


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


def collect_record_examples(row, unit, dev_sources, fold, audit=None):
    """Clean paired segments before comparing them against held-out source text."""
    examples, skipped = [], 0
    for part, (source, target, is_fallback) in enumerate(
        _aligned_pairs_with_fallback(row["Franco"], row["Egyptian"], unit), 1
    ):
        cleaned_source, cleaned_target, cases, rejection = clean_dataset_pair(source, target)
        if audit is not None:
            audit.record(row["ID"], part, source, target, is_fallback, cases, rejection)
        if rejection:
            continue
        key = source_digest(cleaned_source)
        if fold == "dev":
            dev_sources.add(key)
        elif key in dev_sources:
            skipped += 1
            continue
        examples.append(_example(
            row["ID"], part, cleaned_source.split(), cleaned_target.split(),
            BOS_TOKEN, EOS_TOKEN, fallback=is_fallback,
        ))
    return examples, skipped


def write_examples(stream, examples):
    for example in examples:
        line = json.dumps(example, ensure_ascii=False, separators=(",", ":"))
        stream.write((line + "\n").encode("utf-8"))


def write_record_examples(stream, row, unit, dev_sources, fold):
    """Write sanitized examples, keeping the original count-and-overlap interface."""
    examples, skipped = collect_record_examples(row, unit, dev_sources, fold)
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
