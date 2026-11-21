import gzip
import hashlib
import json
from contextlib import contextmanager

from src.preprocessing import normalize_text

BOS_TOKEN, EOS_TOKEN = "<bos>", "<eos>"


def aligned_pairs(franco, egyptian, unit="line"):
    """Use corresponding nonblank lines when their layout matches, else the whole pair."""
    if unit == "line":
        source_lines = franco.replace(r"\n", "\n").strip().splitlines()
        target_lines = egyptian.replace(r"\n", "\n").strip().splitlines()
        if len(source_lines) == len(target_lines):
            lines = [(normalize_text(s), normalize_text(t)) for s, t in zip(source_lines, target_lines)]
            if all(bool(s) == bool(t) for s, t in lines):
                yield from ((s, t) for s, t in lines if s)
                return
    elif unit != "row":
        raise ValueError("example unit must be 'line' or 'row'")

    source, target = normalize_text(franco), normalize_text(egyptian)
    if source and target:
        yield source, target


def _example(parent_id, part, source_tokens, target_tokens, bos, eos):
    return {
        "ID": parent_id,
        "part": part,
        "source": [*source_tokens, eos],
        "target": [bos, *target_tokens, eos],
    }


@contextmanager
def example_writer(path):
    # A fixed gzip timestamp also makes repeated exports byte-for-byte reproducible.
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=1, mtime=0) as stream:
            yield stream


def write_record_examples(stream, row, unit, dev_sources, fold):
    """Record dev sources first. Omit training segments that exactly repeat one."""
    written = skipped = 0
    for part, (source, target) in enumerate(aligned_pairs(row["Franco"], row["Egyptian"], unit), 1):
        key = hashlib.sha256(source.encode("utf-8")).digest()
        if fold == "dev":
            dev_sources.add(key)
        elif key in dev_sources:
            skipped += 1
            continue
        example = _example(row["ID"], part, source.split(), target.split(),
                           BOS_TOKEN, EOS_TOKEN)
        line = json.dumps(example, ensure_ascii=False, separators=(",", ":"))
        stream.write((line + "\n").encode("utf-8"))
        written += 1
    return written, skipped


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
                       bos_id, eos_id)
