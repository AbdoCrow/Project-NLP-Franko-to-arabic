"""Shared split management, batching, training, and evaluation helpers (RNN, GRU, LSTM, Transformer)."""

import argparse
import csv
import gc
import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Sampler

from src.evaluate import evaluate_predictions, evaluate_slices
from src.examples import iter_examples, split_aligned_sentences
from src.preprocessing import is_valid_length_ratio, normalize_text, smart_lowercase_franco
from src.spans import (
    SPAN_CHAR,
    augment_franco_for_training,
    is_clean_training_pair,
    mask_paired_spans,
    mask_source_spans,
    mine_passthrough_lexicon,
    restore_spans,
)
from src.tokenization import (
    BOS_ID,
    BOS_TOKEN,
    CORE_CHAR_SEEDS,
    EOS_ID,
    EOS_TOKEN,
    PAD_ID,
    PAD_TOKEN,
    UNK_ID,
    UNK_TOKEN,
    decode_ids,
    encode_text,
    get_tokenizer,
    invert_vocab,
    is_valid_vocab_char,
)


def seed_everything(seed=42):
    """Set Python, NumPy, and PyTorch random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


_EDGE_PUNCT = "\"'()[]{}<>.,;:!?،؛؟«»…-_"
_NON_APOSTROPHE_EDGE_PUNCT = "\"()[]{}<>.,;:!?،؛؟«»…-_"
NUM_WORD_TOKEN = "<num>"
DIALOGUE_DASH_TOKEN = "-"
_PURE_NUMERIC_WORD_RE = re.compile(r"^[+#$€£]?\d+(?:[.,:/-]\d+)*%?$")
# Keep ambiguous pure-digit Arabizi words (e.g. 3 -> ع/٣, 72 -> حق/٧٢) as distinct word embeddings.
_AMBIGUOUS_DIGIT_WORDS = frozenset({"2", "3", "5", "7", "56", "72", "76"})
_ELONGATED_CHAR_RE = re.compile(r"([a-z])\1{2,}")
_HYPHEN_FALLBACK_PREFIXES = (
    "wel-", "wal-", "bel-", "bal-", "fel-", "fal-", "lel-", "lal-",
    "el-", "al-", "be-", "le-", "ll-", "il-",
)
_VOWEL_CHARS = frozenset("aeiouy")
_ARABIZI_DIGIT_CHARS = frozenset("2356789")
_PLAIN_DIGIT_CHARS = frozenset("014")
NUM_CHAR_META_CLASSES = 1 + 2 * 4 * 7  # 0=PAD, plus 2(case) x 4(word_pos) x 7(char_class) = 57


def _strip_word_edge_punct(token):
    """Strip outer punctuation while preserving standalone '-' and trailing Arabizi apostrophes (e.g. daw', 722')."""
    if token == DIALOGUE_DASH_TOKEN:
        return DIALOGUE_DASH_TOKEN
    core = token.strip(_NON_APOSTROPHE_EDGE_PUNCT)
    if not core:
        return ""
    had_leading_quote = core.startswith("'")
    if had_leading_quote:
        core = core.lstrip("'")
    # Strip trailing ' ONLY when paired with a leading quote ('word') or not preceded by an Arabizi letter/digit.
    while core.endswith("'"):
        if had_leading_quote:
            core = core[:-1]
            had_leading_quote = False
        elif len(core) == 1 or not core[-2].isalnum():
            core = core[:-1]
        else:
            break
    # Re-strip non-apostrophe punctuation exposed after removing outer single quotes (e.g., 'yaaaah!' -> yaaaah).
    core = core.strip(_NON_APOSTROPHE_EDGE_PUNCT)
    return core


def _is_numeric_word_token(token):
    """Return True for pure numeric/date/time/percent/currency tokens with zero Latin letters."""
    if not token or token in _AMBIGUOUS_DIGIT_WORDS:
        return False
    return _PURE_NUMERIC_WORD_RE.match(token) is not None


def _lookup_deelongated(candidate, word_vocab):
    """Guarded OOV de-elongation lookup on a lowercase Franco candidate (never alters raw chars)."""
    if len(set(candidate)) > 1 and _ELONGATED_CHAR_RE.search(candidate):
        collapsed_2 = _ELONGATED_CHAR_RE.sub(r"\1\1", candidate)
        word_id = word_vocab.get(collapsed_2)
        if word_id is not None:
            return word_id
        collapsed_1 = _ELONGATED_CHAR_RE.sub(r"\1", candidate)
        if len(collapsed_1) >= 4:
            word_id = word_vocab.get(collapsed_1)
            if word_id is not None:
                return word_id
    return None


def _lookup_word_id(token, word_vocab):
    if token == DIALOGUE_DASH_TOKEN:
        return word_vocab.get(DIALOGUE_DASH_TOKEN, UNK_ID)

    num_id = word_vocab.get(NUM_WORD_TOKEN)
    stripped = _strip_word_edge_punct(token)
    if num_id is not None and (_is_numeric_word_token(token) or (stripped and _is_numeric_word_token(stripped))):
        return num_id

    word_id = word_vocab.get(token)
    if word_id is not None:
        return word_id
    lower = token.lower()
    word_id = word_vocab.get(lower)
    if word_id is not None:
        return word_id

    candidate = lower
    if stripped and stripped != token:
        word_id = word_vocab.get(stripped)
        if word_id is not None:
            return word_id
        candidate = stripped.lower()
        word_id = word_vocab.get(candidate)
        if word_id is not None:
            return word_id

    # Guarded OOV de-elongation lookup (e.g., bokraaaa -> bokra, keteeeer -> keteer).
    deelong_id = _lookup_deelongated(candidate, word_vocab)
    if deelong_id is not None:
        return deelong_id

    # Hyphen-prefix stem fallback for OOV Egyptian clitic compounds (e.g., bel-markez -> markez, el-watr -> watr).
    for prefix in _HYPHEN_FALLBACK_PREFIXES:
        if candidate.startswith(prefix):
            stem = candidate[len(prefix):]
            if len(stem) >= 2:
                stem_id = word_vocab.get(stem)
                if stem_id is not None:
                    return stem_id
                deelong_stem_id = _lookup_deelongated(stem, word_vocab)
                if deelong_stem_id is not None:
                    return deelong_stem_id
            break

    return UNK_ID


def _extract_word_tokens(text, use_num_token=True):
    """Yield normalized word tokens for building src_word_vocab, keeping standalone '-' and trailing Arabizi '."""
    for raw in text.split():
        if raw == DIALOGUE_DASH_TOKEN:
            yield DIALOGUE_DASH_TOKEN
            continue
        if SPAN_CHAR in raw:
            for piece in raw.split(SPAN_CHAR):
                cleaned = _strip_word_edge_punct(piece).lower()
                if cleaned:
                    yield NUM_WORD_TOKEN if (use_num_token and _is_numeric_word_token(cleaned)) else cleaned
            yield SPAN_CHAR
        else:
            cleaned = _strip_word_edge_punct(raw).lower()
            if cleaned:
                yield NUM_WORD_TOKEN if (use_num_token and _is_numeric_word_token(cleaned)) else cleaned


def align_char_word_ids(text, word_vocab, add_eos=True):
    """Map each character to its parent word ID in word_vocab (PAD_ID for spaces and <eos>)."""
    word_ids = [PAD_ID] * len(text)
    span_word_id = word_vocab.get(SPAN_CHAR, UNK_ID)
    for match in re.finditer(r"\S+", text):
        raw_word = match.group(0)
        start, end = match.start(), match.end()
        if SPAN_CHAR in raw_word:
            cleaned = raw_word.replace(SPAN_CHAR, "")
            non_span_id = _lookup_word_id(cleaned, word_vocab) if cleaned else span_word_id
            for offset, ch in enumerate(raw_word):
                word_ids[start + offset] = span_word_id if ch == SPAN_CHAR else non_span_id
        else:
            word_id = _lookup_word_id(raw_word, word_vocab)
            for pos in range(start, end):
                word_ids[pos] = word_id
    if add_eos:
        word_ids.append(PAD_ID)
    return word_ids


def extract_centered_char_ngrams(text):
    """Return one centered char-3gram per character position (None for whitespace)."""
    length = len(text)
    grams = [None] * length
    for idx, ch in enumerate(text):
        if ch.isspace():
            continue
        left = text[idx - 1] if idx > 0 and not text[idx - 1].isspace() else "^"
        right = text[idx + 1] if idx + 1 < length and not text[idx + 1].isspace() else "$"
        grams[idx] = left + ch + right
    return grams


def align_char_ngram_ids(text, ngram_vocab, add_eos=True):
    """Map each character to its centered char-3gram ID in ngram_vocab (PAD_ID for spaces and <eos>)."""
    ids = [
        PAD_ID if gram is None else ngram_vocab.get(gram, UNK_ID)
        for gram in extract_centered_char_ngrams(text)
    ]
    if add_eos:
        ids.append(PAD_ID)
    return ids


def extract_char_meta_ids(raw_text, add_eos=True):
    """Extract per-character pre-lowercase case, word-boundary position, and char-class IDs (0=PAD, 1..56).

    Must be called on raw cased Franco BEFORE smart_lowercase_franco so Title-Case proper nouns are preserved.
    """
    length = len(raw_text)
    meta_ids = [PAD_ID] * length
    for match in re.finditer(r"\S+", raw_text):
        start, end = match.start(), match.end()
        wlen = end - start
        for offset in range(wlen):
            pos = start + offset
            ch = raw_text[pos]
            was_upper = 1 if ("A" <= ch <= "Z") else 0
            if wlen == 1:
                wpos = 3  # SINGLE
            elif offset == 0:
                wpos = 0  # START
            elif offset == wlen - 1:
                wpos = 2  # END
            else:
                wpos = 1  # MID

            low = ch.lower()
            if low in _VOWEL_CHARS:
                ccls = 0
            elif "a" <= low <= "z":
                ccls = 1
            elif ch in _ARABIZI_DIGIT_CHARS:
                ccls = 2
            elif ch in _PLAIN_DIGIT_CHARS:
                ccls = 3
            elif ch == "'" and offset > 0 and raw_text[pos - 1].isalnum():
                ccls = 4
            elif ch == "-":
                ccls = 5
            else:
                ccls = 6
            meta_ids[pos] = 1 + (was_upper * 28) + (wpos * 7) + ccls
    if add_eos:
        meta_ids.append(PAD_ID)
    return meta_ids


def _is_val_parent(parent_id, val_ratio, seed):
    digest = hashlib.sha256(f"{seed}\0{parent_id}".encode("utf-8")).digest()
    return (int.from_bytes(digest[:8], "big") / 2**64) < val_ratio


def _reservoir_add(pool, seen_count, item, capacity, rng):
    if len(pool) < capacity:
        pool.append(item)
    else:
        slot = rng.randrange(seen_count)
        if slot < capacity:
            pool[slot] = item


def _write_jsonl(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def load_jsonl_split(path, max_examples=None, seed=42):
    """Load examples quickly from a prepared JSONL split file."""
    examples = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            examples.append(json.loads(line))
    if max_examples is not None and max_examples < len(examples):
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(examples)), max_examples))
        examples = [examples[i] for i in indices]
    return examples


def _text_digest(text):
    return hashlib.sha256(normalize_text(text).lower().encode("utf-8")).digest()[:16]


def _collect_split_keys(path):
    count = 0
    parent_ids, source_digests = set(), set()
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            count += 1
            parent_ids.add(row["ID"])
            source_digests.add(_text_digest(row["Franco"]))
    return count, parent_ids, source_digests


def verify_splits_disjoint(train_path, val_path, test_path):
    """Stream all three split files and assert zero parent-ID or source-text leakage."""
    counts, ids, sources = {}, {}, {}
    for name, path in (("train", train_path), ("val", val_path), ("test", test_path)):
        counts[name], ids[name], sources[name] = _collect_split_keys(path)

    report = {"counts": counts, "overlaps": {}}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        id_overlap = len(ids[left] & ids[right])
        src_overlap = len(sources[left] & sources[right])
        report["overlaps"][f"{left}_vs_{right}_parent_ids"] = id_overlap
        report["overlaps"][f"{left}_vs_{right}_franco_texts"] = src_overlap
        assert id_overlap == 0, f"Parent ID leakage between {left} and {right}: {id_overlap}"
        assert src_overlap == 0, f"Source text leakage between {left} and {right}: {src_overlap}"
    return report


def _expand_long_row(row, franco, egyptian, max_chars, split_long_lines):
    """Sub-split aligned non-fallback lines longer than max_chars into aligned sentences."""
    if split_long_lines and not row.get("fallback") and (len(franco) > max_chars or len(egyptian) > max_chars):
        pairs = split_aligned_sentences(franco, egyptian, max_chars=max_chars)
        return pairs, len(pairs) > 1
    return [(franco, egyptian)], False


def prepare_splits(
    train_source="data/train.examples.jsonl.gz",
    dev_source="data/dev.examples.jsonl.gz",
    output_dir="data/splits",
    train_size=100000,
    val_size=2000,
    test_size=2000,
    val_parent_ratio=0.10,
    max_chars=300,
    min_chars=2,
    min_ratio=0.55,
    max_ratio=1.30,
    split_long_lines=True,
    seed=42,
):
    """Build strictly disjoint train.jsonl, val.jsonl, and untouched test.jsonl files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sample untouched test examples strictly from the team's held-out dev file.
    test_rng = random.Random(seed + 2)
    test_pool, test_scanned, test_eligible, dev_long_lines_split = [], 0, 0, 0
    for row in iter_examples(dev_source):
        test_scanned += 1
        franco = normalize_text(" ".join(row["source"][:-1]))
        egyptian = normalize_text(" ".join(row["target"][1:-1]))
        pairs, was_split = _expand_long_row(row, franco, egyptian, max_chars, split_long_lines)
        if was_split:
            dev_long_lines_split += 1
        for sub_idx, (fr_seg, eg_seg) in enumerate(pairs, 1):
            if min_chars <= len(fr_seg) <= max_chars and min_chars <= len(eg_seg) <= max_chars:
                test_eligible += 1
                part = f"{row['part']}.{sub_idx}" if was_split else row["part"]
                item = {"ID": row["ID"], "part": part, "Franco": fr_seg, "Egyptian": eg_seg}
                _reservoir_add(test_pool, test_eligible, item, test_size, test_rng)
    test_rng.shuffle(test_pool)
    test_sources = {normalize_text(row["Franco"]).lower() for row in test_pool}

    # 2. Partition train.examples.jsonl.gz by parent ID hash into train vs val pools.
    train_rng = random.Random(seed)
    val_rng = random.Random(seed + 1)
    train_capacity = int(train_size * 1.15)
    train_pool, val_pool = [], []
    stats = {
        "train_source_scanned": 0,
        "train_long_lines_split": 0,
        "skipped_test_overlap": 0,
        "skipped_length_bounds": 0,
        "train_skipped_fallback": 0,
        "train_skipped_ratio": 0,
        "train_eligible": 0,
        "val_eligible": 0,
        "dev_source_scanned": test_scanned,
        "dev_long_lines_split": dev_long_lines_split,
        "test_eligible": test_eligible,
    }

    for row in iter_examples(train_source):
        stats["train_source_scanned"] += 1
        franco = normalize_text(" ".join(row["source"][:-1]))
        egyptian = normalize_text(" ".join(row["target"][1:-1]))
        pairs, was_split = _expand_long_row(row, franco, egyptian, max_chars, split_long_lines)
        if was_split:
            stats["train_long_lines_split"] += 1
        is_val = _is_val_parent(row["ID"], val_parent_ratio, seed)
        for sub_idx, (fr_seg, eg_seg) in enumerate(pairs, 1):
            if not (min_chars <= len(fr_seg) <= max_chars and min_chars <= len(eg_seg) <= max_chars):
                stats["skipped_length_bounds"] += 1
                continue
            if fr_seg.lower() in test_sources:
                stats["skipped_test_overlap"] += 1
                continue

            part = f"{row['part']}.{sub_idx}" if was_split else row["part"]
            item = {"ID": row["ID"], "part": part, "Franco": fr_seg, "Egyptian": eg_seg}
            if is_val:
                stats["val_eligible"] += 1
                _reservoir_add(val_pool, stats["val_eligible"], item, val_size, val_rng)
            else:
                if row.get("fallback"):
                    stats["train_skipped_fallback"] += 1
                    continue
                if not is_valid_length_ratio(fr_seg, eg_seg, min_ratio=min_ratio, max_ratio=max_ratio):
                    stats["train_skipped_ratio"] += 1
                    continue
                stats["train_eligible"] += 1
                _reservoir_add(train_pool, stats["train_eligible"], item, train_capacity, train_rng)

    val_rng.shuffle(val_pool)
    train_rng.shuffle(train_pool)
    val_sources = {normalize_text(row["Franco"]).lower() for row in val_pool}

    # Drop any sampled training sentence that shares case-insensitive normalized Franco text with val.
    filtered_train = [row for row in train_pool if normalize_text(row["Franco"]).lower() not in val_sources]
    stats["train_dropped_val_overlap"] = len(train_pool) - len(filtered_train)
    train_pool = filtered_train[:train_size]
    if len(train_pool) < train_size or len(val_pool) < val_size or len(test_pool) < test_size:
        raise ValueError("Insufficient eligible examples to build requested split sizes")

    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "val.jsonl"
    test_path = output_dir / "test.jsonl"
    _write_jsonl(train_path, train_pool)
    _write_jsonl(val_path, val_pool)
    _write_jsonl(test_path, test_pool)

    disjoint_report = verify_splits_disjoint(train_path, val_path, test_path)
    report = {
        "seed": seed,
        "max_chars": max_chars,
        "min_chars": min_chars,
        "split_long_lines": split_long_lines,
        "train_ratio_filter": [min_ratio, max_ratio],
        "val_parent_ratio": val_parent_ratio,
        "stats": stats,
        "verification": disjoint_report,
    }
    (output_dir / "split_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


# Backwards-compatible alias for earlier callers.
prepare_rnn_splits = prepare_splits


def prepare_full_splits(
    train_source="data/train.examples.jsonl.gz",
    dev_source="data/dev.examples.jsonl.gz",
    output_dir="data/splits_full",
    val_parent_ratio=0.10,
    max_chars=300,
    min_chars=2,
    min_ratio=0.55,
    max_ratio=1.30,
    num_shuffle_buckets=32,
    split_long_lines=True,
    seed=42,
):
    """Stream all eligible examples into deterministic, disjoint train/val/test JSONL files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "val.jsonl"
    test_path = output_dir / "test.jsonl"

    stats = {
        "dev_source_scanned": 0,
        "dev_long_lines_split": 0,
        "test_skipped_length_bounds": 0,
        "test_count": 0,
        "train_source_scanned": 0,
        "train_long_lines_split": 0,
        "skipped_length_bounds": 0,
        "skipped_test_overlap": 0,
        "val_count": 0,
        "train_skipped_fallback": 0,
        "train_skipped_ratio": 0,
        "train_candidates": 0,
        "train_dropped_val_overlap": 0,
        "train_count": 0,
    }

    # Pass 1: export every eligible held-out line into test.jsonl and record source digests.
    test_digests = set()
    test_tmp = output_dir / "test.tmp"
    with test_tmp.open("w", encoding="utf-8", newline="\n") as test_stream:
        for row in iter_examples(dev_source):
            stats["dev_source_scanned"] += 1
            franco = normalize_text(" ".join(row["source"][:-1]))
            egyptian = normalize_text(" ".join(row["target"][1:-1]))
            pairs, was_split = _expand_long_row(row, franco, egyptian, max_chars, split_long_lines)
            if was_split:
                stats["dev_long_lines_split"] += 1
                test_digests.add(_text_digest(franco))
            for sub_idx, (fr_seg, eg_seg) in enumerate(pairs, 1):
                if not (min_chars <= len(fr_seg) <= max_chars and min_chars <= len(eg_seg) <= max_chars):
                    stats["test_skipped_length_bounds"] += 1
                    continue
                test_digests.add(_text_digest(fr_seg))
                part = f"{row['part']}.{sub_idx}" if was_split else row["part"]
                item = {"ID": row["ID"], "part": part, "Franco": fr_seg, "Egyptian": eg_seg}
                test_stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
                stats["test_count"] += 1
    test_tmp.replace(test_path)

    # Pass 2: partition train.examples.jsonl.gz by parent ID into val.jsonl and 32 shuffle buckets.
    val_digests = set()
    with TemporaryDirectory(dir=output_dir) as staging_dir:
        staging = Path(staging_dir)
        val_tmp = output_dir / "val.tmp"
        bucket_paths = [staging / f"bucket_{i}.jsonl" for i in range(num_shuffle_buckets)]
        bucket_streams = [p.open("w", encoding="utf-8", newline="\n") for p in bucket_paths]
        try:
            with val_tmp.open("w", encoding="utf-8", newline="\n") as val_stream:
                for row in iter_examples(train_source):
                    stats["train_source_scanned"] += 1
                    franco = normalize_text(" ".join(row["source"][:-1]))
                    egyptian = normalize_text(" ".join(row["target"][1:-1]))
                    pairs, was_split = _expand_long_row(row, franco, egyptian, max_chars, split_long_lines)
                    if was_split:
                        stats["train_long_lines_split"] += 1
                    is_val = _is_val_parent(row["ID"], val_parent_ratio, seed)
                    if was_split and is_val:
                        val_digests.add(_text_digest(franco))
                    for sub_idx, (fr_seg, eg_seg) in enumerate(pairs, 1):
                        if not (min_chars <= len(fr_seg) <= max_chars and min_chars <= len(eg_seg) <= max_chars):
                            stats["skipped_length_bounds"] += 1
                            continue
                        digest = _text_digest(fr_seg)
                        if digest in test_digests:
                            stats["skipped_test_overlap"] += 1
                            continue

                        part = f"{row['part']}.{sub_idx}" if was_split else row["part"]
                        item = {"ID": row["ID"], "part": part, "Franco": fr_seg, "Egyptian": eg_seg}
                        line_str = json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n"
                        if is_val:
                            val_digests.add(digest)
                            val_stream.write(line_str)
                            stats["val_count"] += 1
                        else:
                            if row.get("fallback"):
                                stats["train_skipped_fallback"] += 1
                                continue
                            if not is_valid_length_ratio(fr_seg, eg_seg, min_ratio=min_ratio, max_ratio=max_ratio):
                                stats["train_skipped_ratio"] += 1
                                continue
                            b_digest = hashlib.sha256(
                                f"{seed}\0{row['ID']}\0{part}".encode("utf-8")
                            ).digest()
                            bucket_idx = int.from_bytes(b_digest[:4], "big") % num_shuffle_buckets
                            bucket_streams[bucket_idx].write(line_str)
                            stats["train_candidates"] += 1
        finally:
            for stream in bucket_streams:
                stream.close()
        val_tmp.replace(val_path)

        del test_digests
        gc.collect()

        # Pass 3: filter val text overlaps and shuffle each bucket deterministically into train.jsonl.
        train_tmp = output_dir / "train.tmp"
        with train_tmp.open("w", encoding="utf-8", newline="\n") as train_stream:
            for bucket_idx, bucket_path in enumerate(bucket_paths):
                kept = []
                with bucket_path.open("r", encoding="utf-8") as b_stream:
                    for line in b_stream:
                        row = json.loads(line)
                        if _text_digest(row["Franco"]) in val_digests:
                            stats["train_dropped_val_overlap"] += 1
                            continue
                        kept.append(line)
                random.Random(seed + 100 + bucket_idx).shuffle(kept)
                train_stream.writelines(kept)
                stats["train_count"] += len(kept)
                del kept
                bucket_path.unlink()
        train_tmp.replace(train_path)

    del val_digests
    gc.collect()

    disjoint_report = verify_splits_disjoint(train_path, val_path, test_path)
    report = {
        "seed": seed,
        "full_split": True,
        "max_chars": max_chars,
        "min_chars": min_chars,
        "split_long_lines": split_long_lines,
        "train_ratio_filter": [min_ratio, max_ratio],
        "val_parent_ratio": val_parent_ratio,
        "num_shuffle_buckets": num_shuffle_buckets,
        "stats": stats,
        "verification": disjoint_report,
    }
    (output_dir / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def encode_examples(examples, src_vocab, tgt_vocab, tokenizer_name="char",
                    src_word_vocab=None, src_ngram_vocab=None, use_char_meta=False,
                    apply_smart_lowercase=False):
    """Encode Franco/Egyptian pairs into token IDs plus optional word, char-3gram, and case/boundary meta IDs."""
    tokenizer = get_tokenizer(tokenizer_name)
    encoded = []
    for row in examples:
        raw_fr = row["Franco"]
        model_fr = smart_lowercase_franco(raw_fr) if apply_smart_lowercase else raw_fr
        src_ids = encode_text(model_fr, src_vocab, tokenizer, add_bos=False, add_eos=True)
        tgt_ids = encode_text(row["Egyptian"], tgt_vocab, tokenizer, add_bos=True, add_eos=True)
        item = {**row, "src_ids": src_ids, "tgt_ids": tgt_ids}
        if src_word_vocab is not None:
            if tokenizer_name != "char":
                raise ValueError("src_word_vocab hybrid alignment requires tokenizer_name='char'")
            item["src_word_ids"] = align_char_word_ids(model_fr, src_word_vocab, add_eos=True)
        if src_ngram_vocab is not None:
            if tokenizer_name != "char":
                raise ValueError("src_ngram_vocab alignment requires tokenizer_name='char'")
            item["src_ngram_ids"] = align_char_ngram_ids(model_fr, src_ngram_vocab, add_eos=True)
        if use_char_meta:
            if tokenizer_name != "char":
                raise ValueError("use_char_meta alignment requires tokenizer_name='char'")
            item["src_meta_ids"] = extract_char_meta_ids(raw_fr, add_eos=True)
        encoded.append(item)
    return encoded


class Seq2SeqDataset(Dataset):
    """In-memory dataset of encoded sequence pairs."""

    def __init__(self, encoded_examples):
        self.examples = encoded_examples
        self.lengths = [max(len(row["src_ids"]), len(row["tgt_ids"])) for row in encoded_examples]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        row = self.examples[index]
        word_ids = (
            torch.tensor(row["src_word_ids"], dtype=torch.long)
            if "src_word_ids" in row else None
        )
        ngram_ids = (
            torch.tensor(row["src_ngram_ids"], dtype=torch.long)
            if "src_ngram_ids" in row else None
        )
        meta_ids = (
            torch.tensor(row["src_meta_ids"], dtype=torch.long)
            if "src_meta_ids" in row else None
        )
        return (
            index,
            torch.tensor(row["src_ids"], dtype=torch.long),
            torch.tensor(row["tgt_ids"], dtype=torch.long),
            word_ids,
            ngram_ids,
            meta_ids,
        )


class LengthSortedBatchSampler(Sampler):
    """Group similarly lengthed sequences into batches to minimize padding overhead."""

    def __init__(self, lengths, batch_size, shuffle=True, seed=42, chunk_factor=50):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.chunk_factor = chunk_factor
        self._iteration = 0

    def __iter__(self):
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            rng = random.Random(self.seed + self._iteration)
            self._iteration += 1
            rng.shuffle(indices)
            chunk_size = self.batch_size * self.chunk_factor
            batches = []
            for start in range(0, len(indices), chunk_size):
                chunk = indices[start:start + chunk_size]
                chunk.sort(key=self.lengths.__getitem__)
                for batch_start in range(0, len(chunk), self.batch_size):
                    batches.append(chunk[batch_start:batch_start + self.batch_size])
            rng.shuffle(batches)
            yield from batches
        else:
            indices.sort(key=self.lengths.__getitem__)
            for start in range(0, len(indices), self.batch_size):
                yield indices[start:start + self.batch_size]

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


class TokenBudgetBatchSampler(Sampler):
    """Pack length-sorted sequences dynamically up to max_tokens_per_batch for high GPU throughput and zero OOM."""

    def __init__(self, lengths, max_tokens=32000, max_batch_size=384, shuffle=True, seed=42):
        self.lengths = list(lengths)
        self.max_tokens = int(max_tokens)
        self.max_batch_size = int(max_batch_size)
        self.shuffle = shuffle
        self.seed = seed
        self._iteration = 0
        self._cached_batches = self._build_batches(seed)

    def _build_batches(self, run_seed):
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            rng = random.Random(run_seed)
            rng.shuffle(indices)
            # Sort within large mega-chunks so length packing is tight while preserving cross-epoch randomness.
            mega = 8192
            batches = []
            for start in range(0, len(indices), mega):
                chunk = indices[start:start + mega]
                chunk.sort(key=self.lengths.__getitem__)
                batches.extend(self._pack_sorted(chunk))
            rng.shuffle(batches)
            return batches
        indices.sort(key=self.lengths.__getitem__)
        return self._pack_sorted(indices)

    def _pack_sorted(self, sorted_indices):
        batches, cur, max_len = [], [], 0
        for idx in sorted_indices:
            seq_len = self.lengths[idx]
            new_max = seq_len if seq_len > max_len else max_len
            if cur and (len(cur) >= self.max_batch_size or new_max * (len(cur) + 1) > self.max_tokens):
                batches.append(cur)
                cur = [idx]
                max_len = seq_len
            else:
                cur.append(idx)
                max_len = new_max
        if cur:
            batches.append(cur)
        return batches

    def __iter__(self):
        if self._iteration == 0:
            batches = self._cached_batches
        else:
            batches = self._build_batches(self.seed + self._iteration)
        self._iteration += 1
        yield from batches

    def __len__(self):
        return len(self._cached_batches)


class ModelEMA:
    """FP32 exponential moving average of model parameters with warmup for smoother convergence and lower CER."""

    def __init__(self, model, decay=0.999, warmup=True):
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.num_updates = 0
        self.shadow = {
            k: v.detach().clone().float()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }
        self._backup = None

    def effective_decay(self):
        """Ramp decay from ~0.18 up to self.decay via min(decay, (1 + t) / (10 + t))."""
        if not self.warmup:
            return self.decay
        t = self.num_updates
        return min(self.decay, (1.0 + t) / (10.0 + t))

    @torch.no_grad()
    def update(self, model):
        self.num_updates += 1
        d = self.effective_decay()
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def apply_to(self, model):
        """Temporarily swap EMA shadow weights into model (restore with restore_to)."""
        self._backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        merged = dict(self._backup)
        for k, s in self.shadow.items():
            if k in merged:
                merged[k] = s.to(dtype=merged[k].dtype, device=merged[k].device)
        model.load_state_dict(merged)

    def restore_to(self, model):
        if self._backup is not None:
            model.load_state_dict(self._backup)
            self._backup = None

    def state_dict(self):
        return {
            "decay": self.decay,
            "warmup": self.warmup,
            "num_updates": self.num_updates,
            "shadow": self.shadow,
        }

    def load_state_dict(self, state):
        self.decay = float(state["decay"])
        self.warmup = bool(state.get("warmup", True))
        self.num_updates = int(state.get("num_updates", 0))
        self.shadow = {k: v.detach().clone().float() for k, v in state["shadow"].items()}


def collate_batch(batch):
    """Pad variable-length source, target, and optional word/char-3gram/meta alignment tensors."""
    indices, sources, targets, word_sources, ngram_sources, meta_sources = zip(*batch)
    source_lengths = torch.tensor([len(seq) for seq in sources], dtype=torch.long)
    source_ids = pad_sequence(sources, batch_first=True, padding_value=PAD_ID)
    target_ids = pad_sequence(targets, batch_first=True, padding_value=PAD_ID)
    source_word_ids = (
        pad_sequence(word_sources, batch_first=True, padding_value=PAD_ID)
        if word_sources[0] is not None else None
    )
    source_ngram_ids = (
        pad_sequence(ngram_sources, batch_first=True, padding_value=PAD_ID)
        if ngram_sources[0] is not None else None
    )
    source_meta_ids = (
        pad_sequence(meta_sources, batch_first=True, padding_value=PAD_ID)
        if meta_sources[0] is not None else None
    )
    return (
        list(indices),
        source_ids,
        source_lengths,
        target_ids,
        source_word_ids,
        source_ngram_ids,
        source_meta_ids,
    )


def _make_loader(encoded_examples, batch_size, shuffle, seed,
                 max_tokens_per_batch=None, pin_memory=False):
    dataset = Seq2SeqDataset(encoded_examples)
    if max_tokens_per_batch is not None and max_tokens_per_batch > 0:
        sampler = TokenBudgetBatchSampler(
            dataset.lengths,
            max_tokens=max_tokens_per_batch,
            max_batch_size=max(batch_size, 384),
            shuffle=shuffle,
            seed=seed,
        )
    else:
        sampler = LengthSortedBatchSampler(dataset.lengths, batch_size, shuffle=shuffle, seed=seed)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_batch, pin_memory=pin_memory)


def _extra_feature_kwargs(source_ngram_ids, source_meta_ids):
    kw = {}
    if source_ngram_ids is not None:
        kw["source_ngram_ids"] = source_ngram_ids
    if source_meta_ids is not None:
        kw["source_meta_ids"] = source_meta_ids
    return kw


def train_epoch(model, loader, optimizer, device, clip_norm=1.0,
                teacher_forcing_ratio=1.0, label_smoothing=0.05,
                scaler=None, track_plain_loss=False, ema=None):
    """Run one training epoch with teacher forcing, label smoothing, optional AMP/EMA, and gradient clipping."""
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    total_loss, total_target_tokens, total_tokens = 0.0, 0, 0
    total_plain_loss = 0.0
    use_amp = scaler is not None
    non_block = device.type == "cuda"

    for _, source_ids, source_lengths, target_ids, source_word_ids, source_ngram_ids, source_meta_ids in loader:
        source_ids = source_ids.to(device, non_blocking=non_block)
        target_ids = target_ids.to(device, non_blocking=non_block)
        if source_word_ids is not None:
            source_word_ids = source_word_ids.to(device, non_blocking=non_block)
        if source_ngram_ids is not None:
            source_ngram_ids = source_ngram_ids.to(device, non_blocking=non_block)
        if source_meta_ids is not None:
            source_meta_ids = source_meta_ids.to(device, non_blocking=non_block)
        extra_kw = _extra_feature_kwargs(source_ngram_ids, source_meta_ids)

        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                logits = model(
                    source_ids,
                    source_lengths,
                    target_ids[:, :-1],
                    source_word_ids=source_word_ids,
                    teacher_forcing_ratio=teacher_forcing_ratio,
                    **extra_kw,
                )
            logits = logits.float()
        else:
            logits = model(
                source_ids,
                source_lengths,
                target_ids[:, :-1],
                source_word_ids=source_word_ids,
                teacher_forcing_ratio=teacher_forcing_ratio,
                **extra_kw,
            )
        expected = target_ids[:, 1:]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            expected.reshape(-1),
            ignore_index=PAD_ID,
            label_smoothing=label_smoothing,
        )
        if not torch.isfinite(loss):
            raise RuntimeError("Encountered non-finite training loss")

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            optimizer.step()

        if ema is not None:
            ema.update(model)

        target_count = int(expected.ne(PAD_ID).sum().item())
        total_loss += loss.item() * target_count
        if track_plain_loss:
            with torch.no_grad():
                plain = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), expected.reshape(-1), ignore_index=PAD_ID
                )
            total_plain_loss += plain.item() * target_count
        total_target_tokens += target_count
        total_tokens += target_count + int(source_lengths.sum().item())
        del source_ids, target_ids, source_word_ids, source_ngram_ids, source_meta_ids, logits, expected, loss
        if device.type == "cuda" and torch.cuda.memory_reserved(device) > 7000 * 2**20:
            torch.cuda.empty_cache()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    stats = {
        "train_loss": total_loss / total_target_tokens,
        "train_seconds": seconds,
        "tokens_per_second": total_tokens / max(seconds, 1e-6),
    }
    if track_plain_loss:
        stats["train_loss_plain"] = total_plain_loss / total_target_tokens
    return stats


@torch.inference_mode()
def evaluate_loss(model, loader, device):
    """Compute teacher-forced cross-entropy loss on a validation loader."""
    model.eval()
    total_loss, total_target_tokens = 0.0, 0

    for _, source_ids, source_lengths, target_ids, source_word_ids, source_ngram_ids, source_meta_ids in loader:
        source_ids = source_ids.to(device)
        target_ids = target_ids.to(device)
        if source_word_ids is not None:
            source_word_ids = source_word_ids.to(device)
        if source_ngram_ids is not None:
            source_ngram_ids = source_ngram_ids.to(device)
        if source_meta_ids is not None:
            source_meta_ids = source_meta_ids.to(device)

        logits = model(
            source_ids,
            source_lengths,
            target_ids[:, :-1],
            source_word_ids=source_word_ids,
            teacher_forcing_ratio=1.0,
            **_extra_feature_kwargs(source_ngram_ids, source_meta_ids),
        )
        expected = target_ids[:, 1:]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            expected.reshape(-1),
            ignore_index=PAD_ID,
        )
        target_count = int(expected.ne(PAD_ID).sum().item())
        total_loss += loss.item() * target_count
        total_target_tokens += target_count

    return total_loss / total_target_tokens


@torch.inference_mode()
def evaluate_generation(model, encoded_examples, tgt_vocab, tokenizer_name, device,
                        batch_size=64, max_steps=None, beam_size=1,
                        length_penalty=0.8, no_repeat_ngram_size=0):
    """Generate predictions freely and compute CER, WER, exact match, and EOS rate."""
    model.eval()
    join_with = "" if tokenizer_name == "char" else " "
    itos = invert_vocab(tgt_vocab)
    loader = _make_loader(encoded_examples, batch_size=batch_size, shuffle=False, seed=0)

    started = time.perf_counter()
    records_by_idx = {}
    for indices, source_ids, source_lengths, _, source_word_ids, source_ngram_ids, source_meta_ids in loader:
        source_ids = source_ids.to(device)
        if source_word_ids is not None:
            source_word_ids = source_word_ids.to(device)
        if source_ngram_ids is not None:
            source_ngram_ids = source_ngram_ids.to(device)
        if source_meta_ids is not None:
            source_meta_ids = source_meta_ids.to(device)

        generated, hit_limit = model.generate(
            source_ids,
            source_lengths,
            source_word_ids=source_word_ids,
            max_steps=max_steps,
            beam_size=beam_size,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            **_extra_feature_kwargs(source_ngram_ids, source_meta_ids),
        )
        token_lists = generated.cpu().tolist()
        limit_flags = hit_limit.cpu().tolist()

        for idx, token_ids, capped in zip(indices, token_lists, limit_flags):
            row = encoded_examples[idx]
            prediction = decode_ids(token_ids, itos, join_with=join_with)
            records_by_idx[idx] = {
                "ID": row["ID"],
                "part": row["part"],
                "Franco": row["Franco"],
                "Egyptian": row["Egyptian"],
                "prediction": prediction,
                "hit_decode_limit": bool(capped),
                "source_tokens": len(row["src_ids"]) - 1,
                "target_tokens": len(row["tgt_ids"]) - 2,
                "prediction_tokens": sum(val not in (PAD_ID, EOS_ID) for val in token_ids),
            }

    records = [records_by_idx[i] for i in range(len(encoded_examples))]
    metrics = evaluate_predictions(
        [row["prediction"] for row in records],
        [row["Egyptian"] for row in records],
    )
    metrics["decode_limit_hits"] = sum(row["hit_decode_limit"] for row in records)
    metrics["eos_rate"] = 1.0 - metrics["decode_limit_hits"] / len(records)
    metrics["mean_prediction_tokens"] = sum(row["prediction_tokens"] for row in records) / len(records)
    metrics["mean_reference_tokens"] = sum(row["target_tokens"] for row in records) / len(records)
    metrics["decode_seconds"] = time.perf_counter() - started
    return metrics, records


def fit(model, train_examples, val_examples, src_vocab, tgt_vocab, tokenizer_name,
        device, checkpoint_path, epochs=12, batch_size=128, lr=1e-3, seed=42,
        max_decode_steps=None, label_smoothing=0.05, src_word_vocab=None,
        src_ngram_vocab=None, use_char_meta=False, use_amp=False,
        max_tokens_per_batch=None, ema_decay=0.0, no_repeat_ngram_size=0):
    """Train a Seq2Seq model (RNN/GRU/LSTM/Transformer) on train_examples, select best checkpoint on val_examples, and restore best weights."""
    if not train_examples or not val_examples or epochs < 1:
        raise ValueError("Need non-empty train/val examples and at least 1 epoch")

    seed_everything(seed)
    model.to(device)
    pin = device.type == "cuda"
    train_loader = _make_loader(
        train_examples, batch_size=batch_size, shuffle=True, seed=seed,
        max_tokens_per_batch=max_tokens_per_batch, pin_memory=pin,
    )
    val_loader = _make_loader(val_examples, batch_size=batch_size, shuffle=False, seed=seed, pin_memory=pin)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    scaler = torch.amp.GradScaler(device.type) if (use_amp and device.type == "cuda") else None
    ema = ModelEMA(model, decay=ema_decay) if (ema_decay and ema_decay > 0.0) else None

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    history, best_records, best_metrics = [], [], None
    for epoch in range(1, epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        train_stats = train_epoch(
            model, train_loader, optimizer, device, label_smoothing=label_smoothing,
            scaler=scaler, ema=ema,
        )
        if ema is not None:
            ema.apply_to(model)
        val_loss = evaluate_loss(model, val_loader, device)
        scheduler.step(val_loss)
        metrics, records = evaluate_generation(
            model, val_examples, tgt_vocab, tokenizer_name, device,
            batch_size=max(batch_size, 64), max_steps=max_decode_steps,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        peak_mb = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0

        result = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            **train_stats,
            "val_loss": val_loss,
            **metrics,
            "peak_vram_mb": peak_mb,
        }
        history.append(result)
        print(
            f"Epoch {epoch:2d}/{epochs} | train_loss={train_stats['train_loss']:.4f} | "
            f"val_loss={val_loss:.4f} | val_CER={metrics['cer']:.4f} | val_WER={metrics['wer']:.4f} | "
            f"exact={metrics['exact_match']:.2%} | EOS={metrics['eos_rate']:.1%} | "
            f"{train_stats['train_seconds']:.1f}s",
            flush=True,
        )

        if best_metrics is None or metrics["cer"] < best_metrics["cer"]:
            best_records, best_metrics = records, metrics
            payload = {
                "config": model.config,
                "state_dict": model.state_dict(),
                "src_vocab": src_vocab,
                "tgt_vocab": tgt_vocab,
                "tokenizer_name": tokenizer_name,
                "epoch": epoch,
                "metrics": metrics,
                "history": history,
                "seed": seed,
            }
            if src_word_vocab is not None:
                payload["src_word_vocab"] = src_word_vocab
            if src_ngram_vocab is not None:
                payload["src_ngram_vocab"] = src_ngram_vocab
            if use_char_meta:
                payload["use_char_meta"] = True
            torch.save(payload, checkpoint_path)
        if ema is not None:
            ema.restore_to(model)

    saved = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(saved["state_dict"])
    return history, best_records, best_metrics


def _rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except Exception:
        return 0.0


def _log_line(msg, log_path=None):
    print(msg, flush=True)
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(msg + "\n")


def _atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _vocab_from_counter(counts, min_freq=1, max_size=None, seed_tokens=(), token_filter=None):
    vocab = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID, BOS_TOKEN: BOS_ID, EOS_TOKEN: EOS_ID}
    reserved_seeds = [t for t in seed_tokens if t not in vocab and (token_filter is None or token_filter(t))]
    candidates = [
        (token, count)
        for token, count in counts.items()
        if count >= min_freq and token not in vocab and (token_filter is None or token_filter(token))
    ]
    candidates.sort(key=lambda item: (-item[1], item[0]))
    if max_size is not None:
        limit = max(0, max_size - len(vocab))
        chosen = [token for token, _ in candidates[:limit]]
        chosen_set = set(chosen)
        missing_seeds = [t for t in reserved_seeds if t not in chosen_set]
        if missing_seeds and len(chosen) + len(missing_seeds) > limit:
            chosen = chosen[: max(0, limit - len(missing_seeds))]
        for token in chosen:
            vocab[token] = len(vocab)
        for token in missing_seeds:
            if len(vocab) < max_size:
                vocab[token] = len(vocab)
    else:
        for token, _ in candidates:
            vocab[token] = len(vocab)
        for token in reserved_seeds:
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab


def build_streaming_vocabs(train_path, char_min_freq=25, word_min_freq=5,
                           word_max_size=80000, use_spans=False, extra_terms=None,
                           use_num_token=None, return_ngram_vocab=False,
                           ngram_min_freq=10, ngram_max_size=12000,
                           apply_smart_lowercase=False):
    """Stream train.jsonl once to build seeded Franco/Egyptian char vocabs, Franco word vocab, and optional char-3gram vocab."""
    if use_num_token is None:
        use_num_token = not use_spans
    src_chars, tgt_chars, src_words = Counter(), Counter(), Counter()
    src_ngrams = Counter() if return_ngram_vocab else None
    with Path(train_path).open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            fr, eg = row["Franco"], row["Egyptian"]
            if apply_smart_lowercase:
                fr = smart_lowercase_franco(fr)
            if use_spans:
                if not is_clean_training_pair(fr, eg):
                    continue
                fr, eg, _ = mask_paired_spans(fr, eg, extra_terms=extra_terms)
            src_chars.update(fr)
            tgt_chars.update(eg)
            src_words.update(_extract_word_tokens(fr, use_num_token=use_num_token))
            if src_ngrams is not None:
                src_ngrams.update(g for g in extract_centered_char_ngrams(fr) if g is not None)

    src_vocab = _vocab_from_counter(
        src_chars, min_freq=char_min_freq, seed_tokens=CORE_CHAR_SEEDS, token_filter=is_valid_vocab_char
    )
    tgt_vocab = _vocab_from_counter(
        tgt_chars, min_freq=char_min_freq, seed_tokens=CORE_CHAR_SEEDS, token_filter=is_valid_vocab_char
    )
    word_seeds = (NUM_WORD_TOKEN, DIALOGUE_DASH_TOKEN) if use_num_token else (DIALOGUE_DASH_TOKEN,)
    src_word_vocab = _vocab_from_counter(
        src_words, min_freq=word_min_freq, max_size=word_max_size, seed_tokens=word_seeds
    )
    src_ngram_vocab = (
        _vocab_from_counter(src_ngrams, min_freq=ngram_min_freq, max_size=ngram_max_size)
        if src_ngrams is not None else None
    )
    if use_spans:
        for vocab in (src_vocab, tgt_vocab, src_word_vocab):
            if SPAN_CHAR not in vocab:
                vocab[SPAN_CHAR] = len(vocab)
    del src_chars, tgt_chars, src_words, src_ngrams
    gc.collect()
    if return_ngram_vocab:
        return src_vocab, tgt_vocab, src_word_vocab, src_ngram_vocab
    return src_vocab, tgt_vocab, src_word_vocab


def iter_jsonl_chunks(path, chunk_size=40000):
    """Yield parsed JSONL records in bounded chunks to keep RAM usage low."""
    chunk = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            chunk.append(json.loads(line))
            if len(chunk) >= chunk_size:
                yield chunk
                chunk = []
    if chunk:
        yield chunk


def _sample_jsonl_split(path, sample_size, seed=42):
    rng = random.Random(seed)
    pool = []
    seen = 0
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            seen += 1
            if len(pool) < sample_size:
                pool.append(json.loads(line))
            else:
                slot = rng.randrange(seen)
                if slot < sample_size:
                    pool[slot] = json.loads(line)
    rng.shuffle(pool)
    return pool


@torch.inference_mode()
def evaluate_streaming_split(model, path, src_vocab, tgt_vocab, tokenizer_name, device,
                             src_word_vocab=None, src_ngram_vocab=None, use_char_meta=False,
                             apply_smart_lowercase=False, batch_size=256, chunk_size=4000, max_examples=None):
    """Evaluate generation metrics over a large JSONL file without storing all predictions in RAM."""
    model.eval()
    join_with = "" if tokenizer_name == "char" else " "
    itos = invert_vocab(tgt_vocab)
    totals = dict(pairs=0, character_errors=0, reference_characters=0,
                  word_errors=0, reference_words=0, exact_matches=0, decode_limit_hits=0)
    started = time.perf_counter()

    for raw_chunk in iter_jsonl_chunks(path, chunk_size=chunk_size):
        if max_examples is not None:
            remaining = max_examples - totals["pairs"]
            if remaining <= 0:
                break
            raw_chunk = raw_chunk[:remaining]

        enc_chunk = encode_examples(
            raw_chunk, src_vocab, tgt_vocab, tokenizer_name,
            src_word_vocab=src_word_vocab,
            src_ngram_vocab=src_ngram_vocab,
            use_char_meta=use_char_meta,
            apply_smart_lowercase=apply_smart_lowercase,
        )
        loader = _make_loader(enc_chunk, batch_size=batch_size, shuffle=False, seed=0)
        for indices, source_ids, source_lengths, _, source_word_ids, source_ngram_ids, source_meta_ids in loader:
            source_ids = source_ids.to(device)
            if source_word_ids is not None:
                source_word_ids = source_word_ids.to(device)
            if source_ngram_ids is not None:
                source_ngram_ids = source_ngram_ids.to(device)
            if source_meta_ids is not None:
                source_meta_ids = source_meta_ids.to(device)
            generated, hit_limit = model.generate(
                source_ids, source_lengths, source_word_ids=source_word_ids,
                **_extra_feature_kwargs(source_ngram_ids, source_meta_ids),
            )
            for idx, token_ids, capped in zip(indices, generated.cpu().tolist(), hit_limit.cpu().tolist()):
                ref = enc_chunk[idx]["Egyptian"]
                pred = decode_ids(token_ids, itos, join_with=join_with)
                totals["pairs"] += 1
                totals["character_errors"] += Levenshtein.distance(ref, pred)
                totals["reference_characters"] += len(ref)
                totals["word_errors"] += Levenshtein.distance(ref.split(), pred.split())
                totals["reference_words"] += len(ref.split())
                totals["exact_matches"] += int(pred == ref)
                totals["decode_limit_hits"] += int(bool(capped))

        del raw_chunk, enc_chunk, loader
        if max_examples is not None and totals["pairs"] >= max_examples:
            break

    return {
        "cer": totals["character_errors"] / max(totals["reference_characters"], 1),
        "wer": totals["word_errors"] / max(totals["reference_words"], 1),
        "exact_match": totals["exact_matches"] / max(totals["pairs"], 1),
        "pairs": totals["pairs"],
        "decode_limit_hits": totals["decode_limit_hits"],
        "eos_rate": 1.0 - totals["decode_limit_hits"] / max(totals["pairs"], 1),
        "decode_seconds": time.perf_counter() - started,
    }


@torch.inference_mode()
def evaluate_generation_with_spans(model, raw_examples, src_vocab, tgt_vocab, device,
                                   src_word_vocab=None, batch_size=256, beam_size=1,
                                   length_penalty=0.8, no_repeat_ngram_size=18,
                                   preserve_english=False, extra_terms=None):
    """Evaluate Franco-only span-masked generation against unmasked Egyptian references."""
    model.eval()
    itos = invert_vocab(tgt_vocab)
    masked_rows = []
    span_lists = []
    for row in raw_examples:
        fr_masked, spans = mask_source_spans(
            row["Franco"], preserve_english=preserve_english, extra_terms=extra_terms
        )
        masked_rows.append({
            "ID": row["ID"],
            "part": row["part"],
            "Franco": fr_masked,
            "Egyptian": row["Egyptian"],
        })
        span_lists.append(spans)

    enc_rows = encode_examples(
        masked_rows, src_vocab, tgt_vocab, "char", src_word_vocab=src_word_vocab
    )
    loader = _make_loader(enc_rows, batch_size=batch_size, shuffle=False, seed=0)
    started = time.perf_counter()
    records_by_idx = {}

    for indices, source_ids, source_lengths, _, source_word_ids, source_ngram_ids, source_meta_ids in loader:
        source_ids = source_ids.to(device)
        if source_word_ids is not None:
            source_word_ids = source_word_ids.to(device)
        if source_ngram_ids is not None:
            source_ngram_ids = source_ngram_ids.to(device)
        if source_meta_ids is not None:
            source_meta_ids = source_meta_ids.to(device)
        generated, hit_limit = model.generate(
            source_ids,
            source_lengths,
            source_word_ids=source_word_ids,
            beam_size=beam_size,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            **_extra_feature_kwargs(source_ngram_ids, source_meta_ids),
        )
        for idx, token_ids, capped in zip(indices, generated.cpu().tolist(), hit_limit.cpu().tolist()):
            row = raw_examples[idx]
            spans = span_lists[idx]
            raw_pred = decode_ids(token_ids, itos, join_with="")
            pred, exact_count = restore_spans(raw_pred, spans)

            preserved = 0
            cursor = 0
            for sp in spans:
                pos = pred.find(sp, cursor)
                if pos != -1:
                    preserved += 1
                    cursor = pos + len(sp)

            records_by_idx[idx] = {
                "ID": row["ID"],
                "part": row["part"],
                "Franco": row["Franco"],
                "Egyptian": row["Egyptian"],
                "prediction": pred,
                "hit_decode_limit": bool(capped),
                "spans_total": len(spans),
                "spans_preserved": preserved,
                "span_count_matched": bool(exact_count),
                "source_tokens": len(enc_rows[idx]["src_ids"]) - 1,
                "target_tokens": len(enc_rows[idx]["tgt_ids"]) - 2,
                "prediction_tokens": sum(val not in (PAD_ID, EOS_ID) for val in token_ids),
            }

    records = [records_by_idx[i] for i in range(len(raw_examples))]
    metrics = evaluate_predictions(
        [row["prediction"] for row in records],
        [row["Egyptian"] for row in records],
    )
    total_spans = sum(row["spans_total"] for row in records)
    preserved_spans = sum(row["spans_preserved"] for row in records)
    metrics["decode_limit_hits"] = sum(row["hit_decode_limit"] for row in records)
    metrics["eos_rate"] = 1.0 - metrics["decode_limit_hits"] / len(records)
    metrics["protected_spans_total"] = total_spans
    metrics["protected_spans_preserved"] = preserved_spans
    metrics["protected_span_exact_rate"] = preserved_spans / total_spans if total_spans else 1.0
    metrics["span_count_match_rate"] = sum(row["span_count_matched"] for row in records) / len(records)
    metrics["mean_prediction_tokens"] = sum(row["prediction_tokens"] for row in records) / len(records)
    metrics["mean_reference_tokens"] = sum(row["target_tokens"] for row in records) / len(records)
    metrics["decode_seconds"] = time.perf_counter() - started
    return metrics, records


def _build_streaming_optimizer(model, lr, weight_decay, no_decay_embeddings=False):
    """AdamW over all parameters; opt-in `no_decay_embeddings` exempts embeddings, biases and norms from decay."""
    if not no_decay_embeddings:
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    embedding_ids = {
        id(module.weight) for module in model.modules() if isinstance(module, torch.nn.Embedding)
    }
    decay, no_decay = [], []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        (no_decay if param.dim() < 2 or id(param) in embedding_ids else decay).append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )


def _average_state_dicts(paths, device):
    """Average the floating-point tensors of several saved state dicts (others are taken from the last one)."""
    averaged = None
    for path in paths:
        state = torch.load(path, map_location=device, weights_only=True)
        if averaged is None:
            averaged = {key: value.clone().double() if value.is_floating_point() else value.clone()
                        for key, value in state.items()}
        else:
            for key, value in state.items():
                if value.is_floating_point():
                    averaged[key] += value.double()
                else:
                    averaged[key] = value.clone()
        del state
    return {
        key: (value / len(paths)).float() if value.is_floating_point() else value
        for key, value in averaged.items()
    }


def _dump_val_predictions(records, final_report, train_path, checkpoint_path, log_path):
    """Write source/reference/prediction rows for error analysis and add length-bucket metrics to the report."""
    from src.evaluate import evaluate_by_length

    dump_path = Path(train_path).parent / f"{Path(checkpoint_path).stem}_val10k_predictions.jsonl"
    with dump_path.open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(
                {key: row.get(key) for key in ("ID", "Franco", "Egyptian", "prediction")},
                ensure_ascii=False,
            ) + "\n")
    final_report["val_10k_greedy_by_length"] = evaluate_by_length(records)
    _log_line(f"Saved {len(records)} validation predictions to {dump_path}", log_path)


def _build_streaming_scheduler(optimizer, scheduler_type, total_steps, warmup_chunks, lr, min_lr):
    if scheduler_type == "cosine":
        min_ratio = min_lr / max(lr, 1e-12)
        decay_steps = max(1, total_steps - warmup_chunks)

        def lr_lambda(step):
            if warmup_chunks > 0 and step < warmup_chunks:
                return float(step + 1) / float(warmup_chunks)
            progress = min(1.0, float(step - warmup_chunks) / float(decay_steps))
            return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )


def fit_streaming(
    train_path="data/splits_full/train.jsonl",
    val_path="data/splits_full/val.jsonl",
    test_path="data/splits_full/test.jsonl",
    shared_test_path="data/splits/test.jsonl",
    checkpoint_path="saved_models/gru_full_hybrid.pt",
    latest_path="saved_models/gru_full_hybrid_latest.pt",
    epochs=3,
    chunk_size=20000,
    eval_every_chunks=10,
    val_monitor_size=2000,
    batch_size=256,
    lr=1.5e-3,
    weight_decay=1e-4,
    scheduler_type="plateau",
    warmup_chunks=0,
    min_lr=5e-5,
    label_smoothing=0.05,
    hidden_dim=256,
    num_layers=1,
    embedding_dim=128,
    word_embedding_dim=64,
    char_min_freq=25,
    word_min_freq=5,
    word_max_size=80000,
    dropout=0.1,
    seed=42,
    resume=False,
    init_from=None,
    max_chunks=None,
    log_path=None,
    use_spans=False,
    augment_arabizi=False,
    aug_prob=0.12,
    normalize_franco=None,
    skip_test_eval=False,
    model_type="gru",
    cell_type="gru",
    nhead=4,
    num_decoder_layers=None,
    transformer_word_dim=None,
    use_amp=False,
    no_decay_embeddings=False,
    avg_last=0,
    early_stop_patience=0,
    dump_predictions=False,
    metrics_path=None,
    run_args=None,
    use_char_ngrams=False,
    ngram_min_freq=10,
    ngram_max_size=12000,
    ngram_embedding_dim=64,
    use_char_meta=False,
    char_meta_dim=16,
    conv_frontend=False,
    residual_layers=False,
    num_attn_heads=1,
    ema_decay=0.0,
    max_tokens_per_batch=None,
    apply_smart_lowercase=None,
    save_each_epoch=False,
    max_hours=None,
):
    """Stream full-split training in bounded RAM chunks with periodic validation and resume support.

    Everything from `num_decoder_layers` on is opt-in and off by default: transformer decoder depth and
    word-embedding width, mixed precision, decay-free embeddings, averaging of the last `avg_last`
    evaluation checkpoints, early stopping on validation loss, a validation prediction dump, a custom
    report path, and the command-line arguments to record in the log.
    """
    from src.models import model_from_config
    from src.models.rnn import Seq2Seq
    from src.models.transformer import TransformerSeq2Seq

    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_path, val_path = Path(train_path), Path(val_path)
    checkpoint_path, latest_path = Path(checkpoint_path), Path(latest_path)
    if run_args is not None:
        _log_line(f"ARGS {json.dumps(run_args, default=str, sort_keys=True)}", log_path)

    with train_path.open("r", encoding="utf-8") as stream:
        total_train_lines = sum(1 for _ in stream)
    total_chunks = (total_train_lines + chunk_size - 1) // chunk_size
    total_steps = epochs * total_chunks

    if resume:
        if not latest_path.exists():
            raise FileNotFoundError(f"No latest checkpoint to resume: {latest_path}")
        saved = torch.load(latest_path, map_location=device, weights_only=True)
        src_vocab = saved["src_vocab"]
        tgt_vocab = saved["tgt_vocab"]
        src_word_vocab = saved["src_word_vocab"]
        src_ngram_vocab = saved.get("src_ngram_vocab")
        use_char_meta = saved.get("use_char_meta", use_char_meta)
        use_spans = saved.get("use_spans", use_spans)
        if normalize_franco is None:
            normalize_franco = saved.get("normalize_franco", not use_spans)
        if apply_smart_lowercase is None:
            apply_smart_lowercase = saved.get("apply_smart_lowercase", bool(normalize_franco))
        passthrough_terms = saved.get("passthrough_terms")
        scheduler_type = saved.get("scheduler_type", scheduler_type)
        warmup_chunks = saved.get("warmup_chunks", warmup_chunks)
        min_lr = saved.get("min_lr", min_lr)
        weight_decay = saved.get("weight_decay", weight_decay)
        # The optimizer's parameter groups and the AMP scaler must match the run being resumed.
        no_decay_embeddings = saved.get("no_decay_embeddings", no_decay_embeddings)
        use_amp = saved.get("use_amp", use_amp)
        model = model_from_config(saved["config"]).to(device)
        model.load_state_dict(saved["state_dict"])
        optimizer = _build_streaming_optimizer(model, lr, weight_decay, no_decay_embeddings)
        scheduler = _build_streaming_scheduler(
            optimizer, scheduler_type, total_steps, warmup_chunks, lr, min_lr
        )
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        best_val_cer = saved["best_val_cer"]
        history = list(saved["history"])
        examples_seen = saved["examples_seen"]
        if saved["chunk"] >= total_chunks:
            start_epoch, start_chunk = saved["epoch"] + 1, 0
        else:
            start_epoch, start_chunk = saved["epoch"], saved["chunk"]
        _log_line(
            f"Resumed {latest_path} at epoch={start_epoch} after chunk={start_chunk}/{total_chunks} "
            f"(best_val_CER={best_val_cer}, spans={use_spans}, norm_franco={normalize_franco}, RSS={_rss_mb():.0f}MB)",
            log_path,
        )
    elif init_from is not None:
        init_path = Path(init_from)
        if not init_path.exists():
            raise FileNotFoundError(f"No checkpoint to initialize from: {init_path}")
        saved = torch.load(init_path, map_location=device, weights_only=True)
        src_vocab = saved["src_vocab"]
        tgt_vocab = saved["tgt_vocab"]
        src_word_vocab = saved["src_word_vocab"]
        src_ngram_vocab = saved.get("src_ngram_vocab")
        use_char_meta = saved.get("use_char_meta", use_char_meta)
        use_spans = saved.get("use_spans", use_spans)
        if normalize_franco is None:
            normalize_franco = saved.get("normalize_franco", False)
        if apply_smart_lowercase is None:
            apply_smart_lowercase = saved.get("apply_smart_lowercase", bool(normalize_franco))
        passthrough_terms = saved.get("passthrough_terms")
        model = model_from_config(saved["config"]).to(device)
        model.load_state_dict(saved["state_dict"])
        optimizer = _build_streaming_optimizer(model, lr, weight_decay, no_decay_embeddings)
        scheduler = _build_streaming_scheduler(
            optimizer, scheduler_type, total_steps, warmup_chunks, lr, min_lr
        )
        best_val_cer = saved.get("metrics", {}).get("cer")
        history = list(saved.get("history", []))
        examples_seen = 0
        start_epoch, start_chunk = 1, 0
        _log_line(
            f"Initialized weights/vocabs from {init_path} with fresh AdamW(lr={lr}, wd={weight_decay}) "
            f"(prior_best_CER={best_val_cer}, spans={use_spans}, norm_franco={normalize_franco}, "
            f"passthrough={len(passthrough_terms) if passthrough_terms else 0}, RSS={_rss_mb():.0f}MB)",
            log_path,
        )
    else:
        if normalize_franco is None:
            normalize_franco = not use_spans
        if apply_smart_lowercase is None:
            apply_smart_lowercase = bool(normalize_franco)
        t0 = time.perf_counter()
        passthrough_terms = mine_passthrough_lexicon(train_path) if use_spans else None
        if passthrough_terms is not None:
            _log_line(
                f"Mined {len(passthrough_terms)} pass-through terms in {time.perf_counter()-t0:.1f}s "
                f"(RSS={_rss_mb():.0f}MB)",
                log_path,
            )
        if use_char_ngrams:
            src_vocab, tgt_vocab, src_word_vocab, src_ngram_vocab = build_streaming_vocabs(
                train_path,
                char_min_freq=char_min_freq,
                word_min_freq=word_min_freq,
                word_max_size=word_max_size,
                use_spans=use_spans,
                extra_terms=passthrough_terms,
                return_ngram_vocab=True,
                ngram_min_freq=ngram_min_freq,
                ngram_max_size=ngram_max_size,
                apply_smart_lowercase=apply_smart_lowercase,
            )
        else:
            src_ngram_vocab = None
            src_vocab, tgt_vocab, src_word_vocab = build_streaming_vocabs(
                train_path,
                char_min_freq=char_min_freq,
                word_min_freq=word_min_freq,
                word_max_size=word_max_size,
                use_spans=use_spans,
                extra_terms=passthrough_terms,
                apply_smart_lowercase=apply_smart_lowercase,
            )
        _log_line(
            f"Built vocabs in {time.perf_counter()-t0:.1f}s -> "
            f"Franco chars={len(src_vocab)}, Egyptian chars={len(tgt_vocab)}, "
            f"Franco words={len(src_word_vocab)}, char3grams={len(src_ngram_vocab) if src_ngram_vocab else 0}, "
            f"char_meta={use_char_meta}, num_token={NUM_WORD_TOKEN in src_word_vocab}, "
            f"spans={use_spans}, norm_franco={normalize_franco}, "
            f"passthrough={len(passthrough_terms) if passthrough_terms else 0} (RSS={_rss_mb():.0f}MB)",
            log_path,
        )
        if model_type == "transformer":
            model = TransformerSeq2Seq(
                src_vocab_size=len(src_vocab),
                tgt_vocab_size=len(tgt_vocab),
                hidden_dim=hidden_dim,
                nhead=nhead,
                num_layers=num_layers,
                dim_ff=4 * hidden_dim,
                dropout=dropout,
                word_vocab_size=len(src_word_vocab),
                num_decoder_layers=num_decoder_layers,
                word_embedding_dim=transformer_word_dim,
            ).to(device)
        else:
            model = Seq2Seq(
                src_vocab_size=len(src_vocab),
                tgt_vocab_size=len(tgt_vocab),
                cell_type=cell_type,
                embedding_dim=embedding_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                bidirectional=True,
                dropout=dropout,
                use_one_hot=False,
                word_vocab_size=len(src_word_vocab),
                word_embedding_dim=word_embedding_dim,
                ngram_vocab_size=len(src_ngram_vocab) if src_ngram_vocab is not None else None,
                ngram_embedding_dim=ngram_embedding_dim,
                char_meta_vocab_size=NUM_CHAR_META_CLASSES if use_char_meta else None,
                char_meta_dim=char_meta_dim,
                conv_frontend=conv_frontend,
                residual_layers=residual_layers,
                num_attn_heads=num_attn_heads,
            ).to(device)
        optimizer = _build_streaming_optimizer(model, lr, weight_decay, no_decay_embeddings)
        scheduler = _build_streaming_scheduler(
            optimizer, scheduler_type, total_steps, warmup_chunks, lr, min_lr
        )
        best_val_cer = None
        history = []
        examples_seen = 0
        start_epoch, start_chunk = 1, 0

    # Opt-in extras; with the defaults none of this changes the run.
    use_amp = bool(use_amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type) if use_amp else None
    if scaler is not None and resume and saved.get("scaler_state_dict"):
        scaler.load_state_dict(saved["scaler_state_dict"])
    ema = ModelEMA(model, decay=ema_decay) if (ema_decay and ema_decay > 0.0) else None
    if ema is not None and resume and saved.get("ema_state_dict"):
        ema.load_state_dict(saved["ema_state_dict"])
    # Early stopping only looks at evaluations made by this run (a resumed run keeps its own history).
    early_stop_from = len(history) if (init_from is not None and not resume) else 0
    avg_dir = checkpoint_path.parent / f"{checkpoint_path.stem}_avg"
    if avg_last > 0 and not resume and avg_dir.exists():
        # A fresh run must not average in weights left behind by an earlier run of the same name.
        for stale in avg_dir.glob("e*_c*.pt"):
            stale.unlink()
    extra_latest = {}
    if no_decay_embeddings:
        extra_latest["no_decay_embeddings"] = True
    if use_amp:
        extra_latest["use_amp"] = True
    if src_ngram_vocab is not None:
        extra_latest["src_ngram_vocab"] = src_ngram_vocab
    if use_char_meta:
        extra_latest["use_char_meta"] = True
    if apply_smart_lowercase:
        extra_latest["apply_smart_lowercase"] = True
    if any((use_amp, no_decay_embeddings, avg_last, early_stop_patience, ema_decay, max_tokens_per_batch)):
        _log_line(
            f"Options: amp={use_amp} | no_decay_embeddings={no_decay_embeddings} | "
            f"avg_last={avg_last} | early_stop_patience={early_stop_patience} | "
            f"ema_decay={ema_decay} | max_tokens={max_tokens_per_batch}",
            log_path,
        )

    is_transformer = model.config.get("model_type") == "transformer"
    # The transformer's greedy decode re-runs the decoder over the whole prefix each step,
    # so long validation batches need far more VRAM than a training batch of the same size.
    gen_batch_size = min(batch_size, 32) if is_transformer else batch_size
    params = sum(p.numel() for p in model.parameters())
    _log_line(
        f"Streaming {'Transformer' if is_transformer else 'BiGRU'} Hybrid | params={params:,} | layers={model.config['num_layers']} | "
        f"hidden={model.config['hidden_dim']} | spans={use_spans} | augment={augment_arabizi} | "
        f"train_lines={total_train_lines:,} ({total_chunks} chunks/epoch) | epochs={epochs} | device={device}",
        log_path,
    )

    val_raw = _sample_jsonl_split(val_path, val_monitor_size, seed=seed)
    if use_spans:
        val_paired = []
        for r in val_raw:
            fr_m, eg_m, _ = mask_paired_spans(r["Franco"], r["Egyptian"], extra_terms=passthrough_terms)
            val_paired.append({"ID": r["ID"], "part": r["part"], "Franco": fr_m, "Egyptian": eg_m})
        val_enc_loss = encode_examples(
            val_paired, src_vocab, tgt_vocab, "char",
            src_word_vocab=src_word_vocab,
            src_ngram_vocab=src_ngram_vocab,
            use_char_meta=use_char_meta,
            apply_smart_lowercase=apply_smart_lowercase,
        )
        del val_paired
    else:
        val_enc_loss = encode_examples(
            val_raw, src_vocab, tgt_vocab, "char",
            src_word_vocab=src_word_vocab,
            src_ngram_vocab=src_ngram_vocab,
            use_char_meta=use_char_meta,
            apply_smart_lowercase=apply_smart_lowercase,
        )
    val_loader = _make_loader(val_enc_loss, batch_size=batch_size, shuffle=False, seed=seed)
    if not use_spans:
        val_enc = val_enc_loss
        del val_raw
    gc.collect()

    processed_chunks = 0
    stop_early = False
    run_started = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        for chunk_num, raw_chunk in enumerate(iter_jsonl_chunks(train_path, chunk_size), start=1):
            if epoch == start_epoch and chunk_num <= start_chunk:
                continue

            if use_spans or augment_arabizi:
                aug_rng = random.Random(seed + epoch * 10000 + chunk_num)
                prepared = []
                for row in raw_chunk:
                    fr, eg = row["Franco"], row["Egyptian"]
                    if use_spans:
                        if not is_clean_training_pair(fr, eg):
                            continue
                        fr, eg, _ = mask_paired_spans(fr, eg, extra_terms=passthrough_terms)
                    if augment_arabizi:
                        fr = augment_franco_for_training(fr, eg, aug_rng, prob=aug_prob)
                    prepared.append({
                        "ID": row["ID"],
                        "part": row["part"],
                        "Franco": fr,
                        "Egyptian": eg,
                    })
                del raw_chunk
                chunk_len = len(prepared)
                enc_chunk = encode_examples(
                    prepared, src_vocab, tgt_vocab, "char",
                    src_word_vocab=src_word_vocab,
                    src_ngram_vocab=src_ngram_vocab,
                    use_char_meta=use_char_meta,
                    apply_smart_lowercase=apply_smart_lowercase,
                )
                del prepared
            else:
                chunk_len = len(raw_chunk)
                enc_chunk = encode_examples(
                    raw_chunk, src_vocab, tgt_vocab, "char",
                    src_word_vocab=src_word_vocab,
                    src_ngram_vocab=src_ngram_vocab,
                    use_char_meta=use_char_meta,
                    apply_smart_lowercase=apply_smart_lowercase,
                )
                del raw_chunk

            for item in enc_chunk:
                item.pop("Franco", None)
                item.pop("Egyptian", None)
            loader = _make_loader(
                enc_chunk, batch_size=batch_size, shuffle=True, seed=seed + epoch * 1000 + chunk_num,
                max_tokens_per_batch=max_tokens_per_batch, pin_memory=(device.type == "cuda"),
            )
            chunk_lr = optimizer.param_groups[0]["lr"]
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            train_stats = train_epoch(
                model, loader, optimizer, device, label_smoothing=label_smoothing,
                scaler=scaler, track_plain_loss=early_stop_patience > 0, ema=ema,
            )
            peak_vram_mb = (
                torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else 0.0
            )
            if scheduler_type == "cosine":
                scheduler.step()
            examples_seen += chunk_len
            processed_chunks += 1
            del enc_chunk, loader
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            _log_line(
                f"Epoch {epoch}/{epochs} | Chunk {chunk_num:2d}/{total_chunks} | "
                f"seen={examples_seen:,} | train_loss={train_stats['train_loss']:.4f} | "
                f"lr={chunk_lr:.6f} | peakVRAM={peak_vram_mb:.0f}MB | "
                f"{train_stats['train_seconds']:.1f}s | RSS={_rss_mb():.0f}MB",
                log_path,
            )

            hit_max = max_chunks is not None and processed_chunks >= max_chunks
            hit_time_cap = (
                max_hours is not None and max_hours > 0
                and (time.perf_counter() - run_started) >= max_hours * 3600.0
            )
            if chunk_num % eval_every_chunks == 0 or chunk_num == total_chunks or hit_max or hit_time_cap:
                if ema is not None:
                    ema.apply_to(model)
                val_loss = evaluate_loss(model, val_loader, device)
                if scheduler_type == "plateau":
                    scheduler.step(val_loss)
                if use_spans:
                    val_metrics, _ = evaluate_generation_with_spans(
                        model, val_raw, src_vocab, tgt_vocab, device,
                        src_word_vocab=src_word_vocab, batch_size=gen_batch_size,
                        beam_size=1, no_repeat_ngram_size=18,
                        extra_terms=passthrough_terms,
                    )
                    span_str = f" | spans={val_metrics['protected_span_exact_rate']:.1%}"
                else:
                    val_metrics, _ = evaluate_generation(
                        model, val_enc, tgt_vocab, "char", device, batch_size=gen_batch_size,
                        no_repeat_ngram_size=18,
                    )
                    span_str = ""
                eval_state_dict = {k: v.detach().clone() for k, v in model.state_dict().items()}
                if ema is not None:
                    ema.restore_to(model)
                entry = {
                    "epoch": epoch,
                    "chunk": chunk_num,
                    "examples_seen": examples_seen,
                    "lr": optimizer.param_groups[0]["lr"],
                    "train_loss": train_stats["train_loss"],
                    "val_loss": val_loss,
                    **val_metrics,
                    "rss_mb": _rss_mb(),
                }
                plain_str = ""
                if "train_loss_plain" in train_stats:
                    # Same scale as val_loss (no label smoothing): the gap between them is the overfitting signal.
                    entry["train_loss_plain"] = train_stats["train_loss_plain"]
                    plain_str = f" | train_plain={train_stats['train_loss_plain']:.4f}"
                history.append(entry)
                _log_line(
                    f"  -> EVAL E{epoch} C{chunk_num}: val_loss={val_loss:.4f} | "
                    f"val_CER={val_metrics['cer']:.4f} | ortho_CER={val_metrics['ortho_cer']:.4f} | "
                    f"val_WER={val_metrics['wer']:.4f} | exact={val_metrics['exact_match']:.2%} | "
                    f"EOS={val_metrics['eos_rate']:.1%}{span_str}{plain_str} | lr={entry['lr']:.6f}",
                    log_path,
                )

                _atomic_torch_save(
                    {
                        "config": model.config,
                        "state_dict": model.state_dict(),
                        "src_vocab": src_vocab,
                        "tgt_vocab": tgt_vocab,
                        "tokenizer_name": "char",
                        "src_word_vocab": src_word_vocab,
                        "use_spans": use_spans,
                        "normalize_franco": normalize_franco,
                        "passthrough_terms": passthrough_terms,
                        "scheduler_type": scheduler_type,
                        "warmup_chunks": warmup_chunks,
                        "min_lr": min_lr,
                        "weight_decay": weight_decay,
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "epoch": epoch,
                        "chunk": chunk_num,
                        "examples_seen": examples_seen,
                        "best_val_cer": (
                            val_metrics["cer"]
                            if best_val_cer is None else min(best_val_cer, val_metrics["cer"])
                        ),
                        "history": history,
                        "seed": seed,
                        **extra_latest,
                        **({"scaler_state_dict": scaler.state_dict()} if scaler is not None else {}),
                        **({"ema_state_dict": ema.state_dict()} if ema is not None else {}),
                    },
                    latest_path,
                )
                if avg_last > 0:
                    # Keep the last `avg_last` evaluation-time weights for averaging at the end of the run.
                    avg_dir.mkdir(parents=True, exist_ok=True)
                    _atomic_torch_save(eval_state_dict, avg_dir / f"e{epoch:03d}_c{chunk_num:05d}.pt")
                    for stale in sorted(avg_dir.glob("e*_c*.pt"))[:-avg_last]:
                        stale.unlink()

                prev_best_cer = best_val_cer
                ckpt_payload = {
                    "config": model.config,
                    "state_dict": eval_state_dict,
                    "src_vocab": src_vocab,
                    "tgt_vocab": tgt_vocab,
                    "tokenizer_name": "char",
                    "src_word_vocab": src_word_vocab,
                    "use_spans": use_spans,
                    "normalize_franco": normalize_franco,
                    "passthrough_terms": passthrough_terms,
                    "epoch": epoch,
                    "chunk": chunk_num,
                    "metrics": val_metrics,
                    "history": history,
                    "seed": seed,
                }
                if src_ngram_vocab is not None:
                    ckpt_payload["src_ngram_vocab"] = src_ngram_vocab
                if use_char_meta:
                    ckpt_payload["use_char_meta"] = True
                if apply_smart_lowercase:
                    ckpt_payload["apply_smart_lowercase"] = True

                if best_val_cer is None or val_metrics["cer"] < best_val_cer:
                    best_val_cer = val_metrics["cer"]
                    _atomic_torch_save(ckpt_payload, checkpoint_path)
                    _log_line(f"  -> Saved new best checkpoint ({checkpoint_path}) CER={best_val_cer:.4f}", log_path)

                if save_each_epoch and (chunk_num == total_chunks or hit_time_cap):
                    cer_now = val_metrics["cer"]
                    is_higher = prev_best_cer is not None and cer_now > prev_best_cer
                    ep_tag = f"ep{epoch}" if chunk_num == total_chunks else f"ep{epoch}_c{chunk_num}"
                    suffix = f"higher_cer_{cer_now:.4f}" if is_higher else f"cer_{cer_now:.4f}"
                    ep_path = checkpoint_path.parent / f"{checkpoint_path.stem}_{ep_tag}_{suffix}.pt"
                    _atomic_torch_save(ckpt_payload, ep_path)
                    if is_higher:
                        _log_line(
                            f"  -> Saved epoch snapshot ({ep_path}) | HIGHER CER: {cer_now:.4f} ({cer_now:.2%}) "
                            f"vs best {prev_best_cer:.4f} ({prev_best_cer:.2%}, +{cer_now - prev_best_cer:.4f})",
                            log_path,
                        )
                    else:
                        _log_line(
                            f"  -> Saved epoch snapshot ({ep_path}) | CER={cer_now:.4f} ({cer_now:.2%})",
                            log_path,
                        )
                del ckpt_payload, eval_state_dict
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                if hit_time_cap:
                    elapsed_h = (time.perf_counter() - run_started) / 3600.0
                    _log_line(
                        f"  -> Reached --max-hours cap ({elapsed_h:.2f}h >= {max_hours:.2f}h) at E{epoch} C{chunk_num}; stopping cleanly.",
                        log_path,
                    )
                    stop_early = True

                if early_stop_patience > 0:
                    run_losses = [item["val_loss"] for item in history[early_stop_from:]]
                    stale_evals = len(run_losses) - 1 - run_losses.index(min(run_losses))
                    if stale_evals >= early_stop_patience:
                        _log_line(
                            f"  -> Early stop at E{epoch} C{chunk_num}: val_loss has not improved for "
                            f"{stale_evals} evaluations (best={min(run_losses):.4f}, now={val_loss:.4f})",
                            log_path,
                        )
                        stop_early = True

            if hit_max:
                stop_early = True
            if stop_early:
                break
        start_chunk = 0
        if stop_early:
            break

    if max_chunks is not None:
        return {"history": history, "best_val_cer": best_val_cer, "smoke_stopped": True}

    best_saved = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(best_saved["state_dict"])

    avg_paths = sorted(avg_dir.glob("e*_c*.pt")) if avg_last > 0 else []
    if len(avg_paths) > 1:
        model.load_state_dict(_average_state_dicts(avg_paths, device))
        if use_spans:
            avg_metrics, _ = evaluate_generation_with_spans(
                model, val_raw, src_vocab, tgt_vocab, device,
                src_word_vocab=src_word_vocab, batch_size=gen_batch_size,
                beam_size=1, no_repeat_ngram_size=18,
                extra_terms=passthrough_terms,
            )
        else:
            avg_metrics, _ = evaluate_generation(
                model, val_enc, tgt_vocab, "char", device, batch_size=gen_batch_size
            )
        single_cer = best_saved["metrics"]["cer"]
        if avg_metrics["cer"] < single_cer:
            best_saved = {
                **best_saved,
                "state_dict": model.state_dict(),
                "metrics": avg_metrics,
                "averaged_from": [path.name for path in avg_paths],
            }
            _atomic_torch_save(best_saved, checkpoint_path)
            _log_line(
                f"Averaged last {len(avg_paths)} checkpoints: val_CER={avg_metrics['cer']:.4f} beats the best "
                f"single checkpoint ({single_cer:.4f}); saved the averaged weights to {checkpoint_path}",
                log_path,
            )
        else:
            model.load_state_dict(best_saved["state_dict"])
            _log_line(
                f"Averaged last {len(avg_paths)} checkpoints: val_CER={avg_metrics['cer']:.4f} does not beat "
                f"the best single checkpoint ({single_cer:.4f}); keeping the single checkpoint",
                log_path,
            )
    final_report = {
        "checkpoint": str(checkpoint_path),
        "best_epoch": best_saved["epoch"],
        "best_chunk": best_saved["chunk"],
        "use_spans": use_spans,
        "normalize_franco": normalize_franco,
        "best_val_metrics": best_saved["metrics"],
    }

    from src.predict import predict_text

    if skip_test_eval:
        # Locked-test mode: evaluate strictly on validation data & stress tests only.
        if use_spans:
            val_2k_beam, val_2k_records = evaluate_generation_with_spans(
                model, val_raw, src_vocab, tgt_vocab, device,
                src_word_vocab=src_word_vocab, batch_size=gen_batch_size,
                beam_size=4, no_repeat_ngram_size=18,
                extra_terms=passthrough_terms,
            )
            final_report["val_2k_beam4"] = val_2k_beam
            final_report["val_2k_beam4_slices"] = evaluate_slices(val_2k_records)
            _log_line(f"FINAL Val 2K (Beam=4): {json.dumps(val_2k_beam)}", log_path)

            val_10k_raw = _sample_jsonl_split(val_path, 10000, seed=seed + 99)
            val_10k_greedy, val_10k_records = evaluate_generation_with_spans(
                model, val_10k_raw, src_vocab, tgt_vocab, device,
                src_word_vocab=src_word_vocab, batch_size=gen_batch_size,
                beam_size=1, no_repeat_ngram_size=18,
                extra_terms=passthrough_terms,
            )
            final_report["val_10k_greedy"] = val_10k_greedy
            final_report["val_10k_greedy_slices"] = evaluate_slices(val_10k_records)
            _log_line(f"FINAL Val 10K (Greedy): {json.dumps(val_10k_greedy)}", log_path)
            if dump_predictions:
                _dump_val_predictions(val_10k_records, final_report, train_path, checkpoint_path, log_path)
            del val_10k_raw, val_10k_records
            gc.collect()
        else:
            val_2k_beam, val_2k_records = evaluate_generation(
                model, val_enc, tgt_vocab, "char", device,
                batch_size=gen_batch_size, beam_size=4, no_repeat_ngram_size=18,
            )
            final_report["val_2k_beam4"] = val_2k_beam
            final_report["val_2k_beam4_slices"] = evaluate_slices(val_2k_records)
            _log_line(f"FINAL Val 2K (Beam=4): {json.dumps(val_2k_beam)}", log_path)

            val_10k_raw = _sample_jsonl_split(val_path, 10000, seed=seed + 99)
            val_10k_enc = encode_examples(
                val_10k_raw, src_vocab, tgt_vocab, "char",
                src_word_vocab=src_word_vocab,
                src_ngram_vocab=src_ngram_vocab,
                use_char_meta=use_char_meta,
                apply_smart_lowercase=apply_smart_lowercase,
            )
            val_10k_greedy, val_10k_records = evaluate_generation(
                model, val_10k_enc, tgt_vocab, "char", device,
                batch_size=gen_batch_size, beam_size=1, no_repeat_ngram_size=18,
            )
            final_report["val_10k_greedy"] = val_10k_greedy
            final_report["val_10k_greedy_slices"] = evaluate_slices(val_10k_records)
            _log_line(f"FINAL Val 10K (Greedy): {json.dumps(val_10k_greedy)}", log_path)
            if dump_predictions:
                _dump_val_predictions(val_10k_records, final_report, train_path, checkpoint_path, log_path)
            del val_10k_raw, val_10k_enc, val_10k_records
            gc.collect()
    else:
        if shared_test_path and Path(shared_test_path).exists():
            shared_raw = load_jsonl_split(shared_test_path)
            if use_spans:
                shared_metrics, shared_records = evaluate_generation_with_spans(
                    model, shared_raw, src_vocab, tgt_vocab, device,
                    src_word_vocab=src_word_vocab, batch_size=gen_batch_size,
                    beam_size=4, no_repeat_ngram_size=18,
                    extra_terms=passthrough_terms,
                )
            else:
                shared_enc = encode_examples(
                    shared_raw, src_vocab, tgt_vocab, "char",
                    src_word_vocab=src_word_vocab,
                    src_ngram_vocab=src_ngram_vocab,
                    use_char_meta=use_char_meta,
                    apply_smart_lowercase=apply_smart_lowercase,
                )
                shared_metrics, shared_records = evaluate_generation(
                    model, shared_enc, tgt_vocab, "char", device, batch_size=gen_batch_size
                )
                del shared_enc
            final_report["shared_2k_test"] = shared_metrics
            final_report["shared_2k_test_slices"] = evaluate_slices(shared_records)
            _log_line(f"FINAL Shared 2K Test: {json.dumps(shared_metrics)}", log_path)
            del shared_raw, shared_records
            gc.collect()

        if test_path and Path(test_path).exists() and not use_spans:
            full_test_metrics = evaluate_streaming_split(
                model, test_path, src_vocab, tgt_vocab, "char", device,
                src_word_vocab=src_word_vocab,
                src_ngram_vocab=src_ngram_vocab,
                use_char_meta=use_char_meta,
                apply_smart_lowercase=apply_smart_lowercase,
                batch_size=gen_batch_size,
            )
            final_report["full_test"] = full_test_metrics
            _log_line(f"FINAL Full Test: {json.dumps(full_test_metrics)}", log_path)

    pdf_preds = {}
    for sent in (
        "ana 3ayza aroo7 el gam3a",
        "enta 3amel eh?",
        "ana mesh fahma el mawdoo3",
        "momken tes3edny?",
    ):
        out = predict_text(
            sent, model, src_vocab, tgt_vocab, "char",
            src_word_vocab=src_word_vocab, src_ngram_vocab=src_ngram_vocab,
            use_char_meta=use_char_meta, use_spans=use_spans,
            extra_terms=passthrough_terms, beam_size=4, no_repeat_ngram_size=18,
            normalize_franco=normalize_franco,
            apply_smart_lowercase=apply_smart_lowercase,
        )
        pdf_preds[sent] = out
        _log_line(f"  PDF: {sent} -> {out['text']} (hit_limit={out['hit_decode_limit']})", log_path)
    final_report["pdf_predictions"] = pdf_preds

    test4_path = Path("test4.csv")
    if test4_path.exists():
        with test4_path.open("r", encoding="utf-8-sig", newline="") as stream:
            t4_rows = list(csv.DictReader(stream))
        if t4_rows:
            t4_pred = predict_text(
                t4_rows[0]["Franco"], model, src_vocab, tgt_vocab, "char",
                src_word_vocab=src_word_vocab, src_ngram_vocab=src_ngram_vocab,
                use_char_meta=use_char_meta, use_spans=use_spans,
                extra_terms=passthrough_terms, beam_size=4, no_repeat_ngram_size=18,
                normalize_franco=normalize_franco,
                apply_smart_lowercase=apply_smart_lowercase,
            )
            t4_metrics = evaluate_predictions(
                [normalize_text(t4_pred["text"])], [normalize_text(t4_rows[0]["Egyptian"])]
            )
            final_report["test4_csv"] = {**t4_metrics, "text": t4_pred["text"]}
            _log_line(f"FINAL test4.csv metrics: {json.dumps(t4_metrics)}", log_path)

    extra_path = Path("extra test.csv")
    if extra_path.exists():
        with extra_path.open("r", encoding="utf-8-sig", newline="") as stream:
            extra_rows = list(csv.DictReader(stream))
        extra_out = []
        seen_inputs = set()
        for r in extra_rows:
            fr = r.get("Franco", "")
            if not fr or fr in seen_inputs:
                continue
            seen_inputs.add(fr)
            p_default = predict_text(
                fr, model, src_vocab, tgt_vocab, "char",
                src_word_vocab=src_word_vocab, src_ngram_vocab=src_ngram_vocab,
                use_char_meta=use_char_meta, use_spans=use_spans,
                extra_terms=passthrough_terms, preserve_english=False,
                beam_size=4, no_repeat_ngram_size=18,
                normalize_franco=normalize_franco,
                apply_smart_lowercase=apply_smart_lowercase,
            )
            p_eng = predict_text(
                fr, model, src_vocab, tgt_vocab, "char",
                src_word_vocab=src_word_vocab, src_ngram_vocab=src_ngram_vocab,
                use_char_meta=use_char_meta, use_spans=use_spans,
                extra_terms=passthrough_terms, preserve_english=True,
                beam_size=4, no_repeat_ngram_size=18,
                normalize_franco=normalize_franco,
                apply_smart_lowercase=apply_smart_lowercase,
            )
            extra_out.append({
                "Franco": fr,
                "default_tier1": p_default,
                "preserve_english": p_eng,
            })
        final_report["extra_test_csv"] = extra_out

    report_prefix = "transformer" if is_transformer else "gru"
    report_name = f"{report_prefix}_v2_val_metrics.json" if skip_test_eval else f"{report_prefix}_full_metrics.json"
    metrics_path = train_path.parent / report_name if metrics_path is None else Path(metrics_path)
    metrics_path.write_text(json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8")
    _log_line(f"Saved evaluation report to {metrics_path}", log_path)
    return final_report


def main():
    parser = argparse.ArgumentParser(
        description="Prepare shared disjoint train/val/test splits and train streaming full-corpus GRU."
    )
    parser.add_argument("--prepare-splits", action="store_true", help="Build 100K/2K/2K data/splits/*.jsonl")
    parser.add_argument("--prepare-full-splits", action="store_true", help="Build full data/splits_full/*.jsonl")
    parser.add_argument("--train-full-gru", action="store_true", help="Train streaming Char+Word Hybrid model")
    parser.add_argument("--model", choices=["gru", "transformer"], default="gru",
                        help="Architecture trained by --train-full-gru (same streaming loop for both)")
    parser.add_argument("--nhead", type=int, default=4, help="Attention heads (transformer only)")
    parser.add_argument("--train-size", type=int, default=100000)
    parser.add_argument("--val-size", type=int, default=2000)
    parser.add_argument("--test-size", type=int, default=2000)
    parser.add_argument("--max-chars", type=int, default=300)
    parser.add_argument("--no-split-long-lines", action="store_true",
                        help="Disable sentence-splitting recovery for aligned lines longer than --max-chars")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--train-path", type=Path, default=Path("data/splits_full/train.jsonl"))
    parser.add_argument("--val-path", type=Path, default=Path("data/splits_full/val.jsonl"))
    parser.add_argument("--test-path", type=Path, default=Path("data/splits_full/test.jsonl"))
    parser.add_argument("--shared-test-path", type=Path, default=Path("data/splits/test.jsonl"))
    parser.add_argument("--checkpoint", type=Path, default=Path("saved_models/gru_full_hybrid.pt"))
    parser.add_argument("--latest", type=Path, default=Path("saved_models/gru_full_hybrid_latest.pt"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=20000)
    parser.add_argument("--eval-every-chunks", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--scheduler", type=str, choices=["plateau", "cosine"], default="plateau")
    parser.add_argument("--warmup-chunks", type=int, default=0)
    parser.add_argument("--min-lr", type=float, default=5e-5)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--word-max-size", type=int, default=80000)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--use-spans", action="store_true")
    parser.add_argument("--augment-arabizi", action="store_true")
    parser.add_argument("--aug-prob", type=float, default=0.12)
    parser.add_argument("--skip-test-eval", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init-from", type=Path, default=None,
                        help="Initialize model weights and vocabs from a checkpoint with a fresh optimizer/schedule")
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--log-file", type=Path, default=None)
    # Opt-in options. Left at their defaults, training behaves exactly as it did without them.
    parser.add_argument("--dec-layers", type=int, default=None,
                        help="Transformer only: decoder layers (default: same as --num-layers)")
    parser.add_argument("--word-emb-dim", type=int, default=None,
                        help="Transformer only: word-embedding width, projected up to --hidden-dim "
                             "(default: --hidden-dim, no projection)")
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--amp", action="store_true", help="Mixed-precision training (CUDA only)")
    parser.add_argument("--no-decay-embeddings", action="store_true",
                        help="Apply weight decay to weight matrices only, not embeddings, biases or norms")
    parser.add_argument("--avg-last", type=int, default=0,
                        help="Average the last N evaluation checkpoints at the end; kept only if val CER improves")
    parser.add_argument("--early-stop-patience", type=int, default=0,
                        help="Stop when val loss has not improved for N evaluations in a row (0 = never)")
    parser.add_argument("--dump-predictions", action="store_true",
                        help="With --skip-test-eval: save the val 10K predictions and length-bucket metrics")
    parser.add_argument("--metrics-file", type=Path, default=None,
                        help="Where to write the final report (default: the usual name next to the train split)")
    # V5 feature, architecture, and speed options (all opt-in, default off).
    parser.add_argument("--cell-type", choices=["gru", "lstm", "rnn"], default="gru")
    parser.add_argument("--use-char-ngrams", action="store_true", help="Enable centered char-3gram embedding channel")
    parser.add_argument("--ngram-max-size", type=int, default=12000)
    parser.add_argument("--ngram-emb-dim", type=int, default=64)
    parser.add_argument("--use-char-meta", action="store_true", help="Enable pre-lowercase case/boundary/class meta feature")
    parser.add_argument("--char-meta-dim", type=int, default=16)
    parser.add_argument("--conv-frontend", action="store_true", help="Enable multi-scale Conv1D (k=3,5) encoder front-end")
    parser.add_argument("--residual-layers", action="store_true", help="Enable residual skip + LayerNorm across RNN layers")
    parser.add_argument("--attn-heads", type=int, default=1, help="Number of Luong attention heads (1=classic, 4=multi-head)")
    parser.add_argument("--ema-decay", type=float, default=0.0, help="EMA weight decay (e.g. 0.999; 0 disables EMA)")
    parser.add_argument("--max-tokens-per-batch", type=int, default=None, help="Dynamic token-budget batching cap")
    parser.add_argument("--save-each-epoch", action="store_true",
                        help="Save a separate checkpoint in checkpoint dir after each epoch and flag higher CER")
    parser.add_argument("--max-hours", type=float, default=None,
                        help="Optional wall-clock training budget in hours; stops cleanly after current chunk")
    args = parser.parse_args()

    if args.prepare_splits:
        report = prepare_splits(
            output_dir=args.output_dir or Path("data/splits"),
            train_size=args.train_size,
            val_size=args.val_size,
            test_size=args.test_size,
            max_chars=args.max_chars,
            split_long_lines=not args.no_split_long_lines,
        )
        print(json.dumps(report, indent=2))
    elif args.prepare_full_splits:
        report = prepare_full_splits(
            output_dir=args.output_dir or Path("data/splits_full"),
            max_chars=args.max_chars,
            split_long_lines=not args.no_split_long_lines,
        )
        print(json.dumps(report, indent=2))
    elif args.train_full_gru:
        fit_streaming(
            train_path=args.train_path,
            val_path=args.val_path,
            test_path=None if args.skip_test_eval else args.test_path,
            shared_test_path=None if args.skip_test_eval else args.shared_test_path,
            checkpoint_path=args.checkpoint,
            latest_path=args.latest,
            epochs=args.epochs,
            chunk_size=args.chunk_size,
            eval_every_chunks=args.eval_every_chunks,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            scheduler_type=args.scheduler,
            warmup_chunks=args.warmup_chunks,
            min_lr=args.min_lr,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            word_max_size=args.word_max_size,
            dropout=args.dropout,
            use_spans=args.use_spans,
            augment_arabizi=args.augment_arabizi,
            aug_prob=args.aug_prob,
            skip_test_eval=args.skip_test_eval,
            resume=args.resume,
            init_from=args.init_from,
            max_chunks=args.max_chunks,
            log_path=args.log_file,
            model_type=args.model,
            nhead=args.nhead,
            label_smoothing=args.label_smoothing,
            num_decoder_layers=args.dec_layers,
            transformer_word_dim=args.word_emb_dim,
            use_amp=args.amp,
            no_decay_embeddings=args.no_decay_embeddings,
            avg_last=args.avg_last,
            early_stop_patience=args.early_stop_patience,
            dump_predictions=args.dump_predictions,
            metrics_path=args.metrics_file,
            cell_type=args.cell_type,
            use_char_ngrams=args.use_char_ngrams,
            ngram_max_size=args.ngram_max_size,
            ngram_embedding_dim=args.ngram_emb_dim,
            use_char_meta=args.use_char_meta,
            char_meta_dim=args.char_meta_dim,
            conv_frontend=args.conv_frontend,
            residual_layers=args.residual_layers,
            num_attn_heads=args.attn_heads,
            ema_decay=args.ema_decay,
            max_tokens_per_batch=args.max_tokens_per_batch,
            save_each_epoch=args.save_each_epoch,
            max_hours=args.max_hours,
            # The transformer run's command line was never recorded; log it for transformer runs.
            run_args=vars(args) if args.model == "transformer" else None,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
