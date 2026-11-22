"""Shared split management, batching, training, and evaluation helpers (RNN, GRU, LSTM, Transformer)."""

import argparse
import csv
import gc
import hashlib
import json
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

from src.evaluate import evaluate_predictions
from src.examples import iter_examples
from src.preprocessing import normalize_text
from src.tokenization import (
    BOS_ID,
    BOS_TOKEN,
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
)


def seed_everything(seed=42):
    """Set Python, NumPy, and PyTorch random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def align_char_word_ids(text, word_vocab, add_eos=True):
    """Map each character to its parent word ID in word_vocab (PAD_ID for spaces and <eos>)."""
    word_ids = [PAD_ID] * len(text)
    for match in re.finditer(r"\S+", text):
        raw_word = match.group(0)
        word_id = word_vocab.get(raw_word)
        if word_id is None:
            word_id = word_vocab.get(raw_word.lower(), UNK_ID)
        for pos in range(match.start(), match.end()):
            word_ids[pos] = word_id
    if add_eos:
        word_ids.append(PAD_ID)
    return word_ids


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
    return hashlib.sha256(normalize_text(text).encode("utf-8")).digest()[:16]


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


def prepare_splits(
    train_source="data/train.examples.jsonl.gz",
    dev_source="data/dev.examples.jsonl.gz",
    output_dir="data/splits",
    train_size=100000,
    val_size=2000,
    test_size=2000,
    val_parent_ratio=0.10,
    max_chars=250,
    min_chars=3,
    min_ratio=0.50,
    max_ratio=1.35,
    seed=42,
):
    """Build strictly disjoint train.jsonl, val.jsonl, and untouched test.jsonl files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sample untouched test examples strictly from the team's held-out dev file.
    test_rng = random.Random(seed + 2)
    test_pool, test_scanned, test_eligible = [], 0, 0
    for row in iter_examples(dev_source):
        test_scanned += 1
        franco = " ".join(row["source"][:-1])
        egyptian = " ".join(row["target"][1:-1])
        if min_chars <= len(franco) <= max_chars and min_chars <= len(egyptian) <= max_chars:
            test_eligible += 1
            item = {"ID": row["ID"], "part": row["part"], "Franco": franco, "Egyptian": egyptian}
            _reservoir_add(test_pool, test_eligible, item, test_size, test_rng)
    test_rng.shuffle(test_pool)
    test_sources = {normalize_text(row["Franco"]) for row in test_pool}

    # 2. Partition train.examples.jsonl.gz by parent ID hash into train vs val pools.
    train_rng = random.Random(seed)
    val_rng = random.Random(seed + 1)
    train_capacity = int(train_size * 1.15)
    train_pool, val_pool = [], []
    stats = {
        "train_source_scanned": 0,
        "skipped_test_overlap": 0,
        "skipped_length_bounds": 0,
        "train_skipped_ratio": 0,
        "train_eligible": 0,
        "val_eligible": 0,
        "dev_source_scanned": test_scanned,
        "test_eligible": test_eligible,
    }

    for row in iter_examples(train_source):
        stats["train_source_scanned"] += 1
        franco = " ".join(row["source"][:-1])
        egyptian = " ".join(row["target"][1:-1])
        if not (min_chars <= len(franco) <= max_chars and min_chars <= len(egyptian) <= max_chars):
            stats["skipped_length_bounds"] += 1
            continue
        if normalize_text(franco) in test_sources:
            stats["skipped_test_overlap"] += 1
            continue

        item = {"ID": row["ID"], "part": row["part"], "Franco": franco, "Egyptian": egyptian}
        if _is_val_parent(row["ID"], val_parent_ratio, seed):
            stats["val_eligible"] += 1
            _reservoir_add(val_pool, stats["val_eligible"], item, val_size, val_rng)
        else:
            ratio = len(egyptian) / max(len(franco), 1)
            if ratio < min_ratio or ratio > max_ratio:
                stats["train_skipped_ratio"] += 1
                continue
            stats["train_eligible"] += 1
            _reservoir_add(train_pool, stats["train_eligible"], item, train_capacity, train_rng)

    val_rng.shuffle(val_pool)
    train_rng.shuffle(train_pool)
    val_sources = {normalize_text(row["Franco"]) for row in val_pool}

    # Drop any sampled training sentence that shares exact normalized Franco text with val.
    filtered_train = [row for row in train_pool if normalize_text(row["Franco"]) not in val_sources]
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
    max_chars=250,
    min_chars=3,
    min_ratio=0.50,
    max_ratio=1.35,
    num_shuffle_buckets=32,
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
        "test_skipped_length_bounds": 0,
        "test_count": 0,
        "train_source_scanned": 0,
        "skipped_length_bounds": 0,
        "skipped_test_overlap": 0,
        "val_count": 0,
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
            franco = " ".join(row["source"][:-1])
            egyptian = " ".join(row["target"][1:-1])
            if not (min_chars <= len(franco) <= max_chars and min_chars <= len(egyptian) <= max_chars):
                stats["test_skipped_length_bounds"] += 1
                continue
            test_digests.add(_text_digest(franco))
            item = {"ID": row["ID"], "part": row["part"], "Franco": franco, "Egyptian": egyptian}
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
                    franco = " ".join(row["source"][:-1])
                    egyptian = " ".join(row["target"][1:-1])
                    if not (min_chars <= len(franco) <= max_chars and min_chars <= len(egyptian) <= max_chars):
                        stats["skipped_length_bounds"] += 1
                        continue
                    digest = _text_digest(franco)
                    if digest in test_digests:
                        stats["skipped_test_overlap"] += 1
                        continue

                    item = {"ID": row["ID"], "part": row["part"], "Franco": franco, "Egyptian": egyptian}
                    line_str = json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n"
                    if _is_val_parent(row["ID"], val_parent_ratio, seed):
                        val_digests.add(digest)
                        val_stream.write(line_str)
                        stats["val_count"] += 1
                    else:
                        ratio = len(egyptian) / max(len(franco), 1)
                        if ratio < min_ratio or ratio > max_ratio:
                            stats["train_skipped_ratio"] += 1
                            continue
                        b_digest = hashlib.sha256(
                            f"{seed}\0{row['ID']}\0{row['part']}".encode("utf-8")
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
        "train_ratio_filter": [min_ratio, max_ratio],
        "val_parent_ratio": val_parent_ratio,
        "num_shuffle_buckets": num_shuffle_buckets,
        "stats": stats,
        "verification": disjoint_report,
    }
    (output_dir / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def encode_examples(examples, src_vocab, tgt_vocab, tokenizer_name="char", src_word_vocab=None):
    """Encode Franco/Egyptian text pairs into token IDs (plus optional per-char parent word IDs)."""
    tokenizer = get_tokenizer(tokenizer_name)
    encoded = []
    for row in examples:
        src_ids = encode_text(row["Franco"], src_vocab, tokenizer, add_bos=False, add_eos=True)
        tgt_ids = encode_text(row["Egyptian"], tgt_vocab, tokenizer, add_bos=True, add_eos=True)
        item = {**row, "src_ids": src_ids, "tgt_ids": tgt_ids}
        if src_word_vocab is not None:
            if tokenizer_name != "char":
                raise ValueError("src_word_vocab hybrid alignment requires tokenizer_name='char'")
            item["src_word_ids"] = align_char_word_ids(row["Franco"], src_word_vocab, add_eos=True)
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
        return (
            index,
            torch.tensor(row["src_ids"], dtype=torch.long),
            torch.tensor(row["tgt_ids"], dtype=torch.long),
            word_ids,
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


def collate_batch(batch):
    """Pad variable-length source, target, and optional word-alignment tensors."""
    indices, sources, targets, word_sources = zip(*batch)
    source_lengths = torch.tensor([len(seq) for seq in sources], dtype=torch.long)
    source_ids = pad_sequence(sources, batch_first=True, padding_value=PAD_ID)
    target_ids = pad_sequence(targets, batch_first=True, padding_value=PAD_ID)
    source_word_ids = (
        pad_sequence(word_sources, batch_first=True, padding_value=PAD_ID)
        if word_sources[0] is not None else None
    )
    return list(indices), source_ids, source_lengths, target_ids, source_word_ids


def _make_loader(encoded_examples, batch_size, shuffle, seed):
    dataset = Seq2SeqDataset(encoded_examples)
    sampler = LengthSortedBatchSampler(dataset.lengths, batch_size, shuffle=shuffle, seed=seed)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_batch)


def train_epoch(model, loader, optimizer, device, clip_norm=1.0,
                teacher_forcing_ratio=1.0, label_smoothing=0.05):
    """Run one training epoch with teacher forcing, label smoothing, and gradient clipping."""
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    total_loss, total_target_tokens, total_tokens = 0.0, 0, 0

    for _, source_ids, source_lengths, target_ids, source_word_ids in loader:
        source_ids = source_ids.to(device)
        target_ids = target_ids.to(device)
        if source_word_ids is not None:
            source_word_ids = source_word_ids.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(
            source_ids,
            source_lengths,
            target_ids[:, :-1],
            source_word_ids=source_word_ids,
            teacher_forcing_ratio=teacher_forcing_ratio,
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

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        optimizer.step()

        target_count = int(expected.ne(PAD_ID).sum().item())
        total_loss += loss.item() * target_count
        total_target_tokens += target_count
        total_tokens += target_count + int(source_lengths.sum().item())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    return {
        "train_loss": total_loss / total_target_tokens,
        "train_seconds": seconds,
        "tokens_per_second": total_tokens / max(seconds, 1e-6),
    }


@torch.inference_mode()
def evaluate_loss(model, loader, device):
    """Compute teacher-forced cross-entropy loss on a validation loader."""
    model.eval()
    total_loss, total_target_tokens = 0.0, 0

    for _, source_ids, source_lengths, target_ids, source_word_ids in loader:
        source_ids = source_ids.to(device)
        target_ids = target_ids.to(device)
        if source_word_ids is not None:
            source_word_ids = source_word_ids.to(device)

        logits = model(
            source_ids,
            source_lengths,
            target_ids[:, :-1],
            source_word_ids=source_word_ids,
            teacher_forcing_ratio=1.0,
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
                        batch_size=64, max_steps=None):
    """Generate predictions freely and compute CER, WER, exact match, and EOS rate."""
    model.eval()
    join_with = "" if tokenizer_name == "char" else " "
    itos = invert_vocab(tgt_vocab)
    loader = _make_loader(encoded_examples, batch_size=batch_size, shuffle=False, seed=0)

    started = time.perf_counter()
    records_by_idx = {}
    for indices, source_ids, source_lengths, _, source_word_ids in loader:
        source_ids = source_ids.to(device)
        if source_word_ids is not None:
            source_word_ids = source_word_ids.to(device)

        generated, hit_limit = model.generate(
            source_ids, source_lengths, source_word_ids=source_word_ids, max_steps=max_steps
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
        max_decode_steps=None, label_smoothing=0.05, src_word_vocab=None):
    """Train a Seq2Seq model (RNN/GRU/LSTM/Transformer) on train_examples, select best checkpoint on val_examples, and restore best weights."""
    if not train_examples or not val_examples or epochs < 1:
        raise ValueError("Need non-empty train/val examples and at least 1 epoch")

    seed_everything(seed)
    model.to(device)
    train_loader = _make_loader(train_examples, batch_size=batch_size, shuffle=True, seed=seed)
    val_loader = _make_loader(val_examples, batch_size=batch_size, shuffle=False, seed=seed)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    history, best_records, best_metrics = [], [], None
    for epoch in range(1, epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        train_stats = train_epoch(
            model, train_loader, optimizer, device, label_smoothing=label_smoothing
        )
        val_loss = evaluate_loss(model, val_loader, device)
        scheduler.step(val_loss)
        metrics, records = evaluate_generation(
            model, val_examples, tgt_vocab, tokenizer_name, device,
            batch_size=max(batch_size, 64), max_steps=max_decode_steps,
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
            torch.save(payload, checkpoint_path)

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


def _vocab_from_counter(counts, min_freq=1, max_size=None):
    vocab = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID, BOS_TOKEN: BOS_ID, EOS_TOKEN: EOS_ID}
    candidates = [
        (token, count)
        for token, count in counts.items()
        if count >= min_freq and token not in vocab
    ]
    candidates.sort(key=lambda item: (-item[1], item[0]))
    if max_size is not None:
        candidates = candidates[: max_size - len(vocab)]
    for token, _ in candidates:
        vocab[token] = len(vocab)
    return vocab


def build_streaming_vocabs(train_path, char_min_freq=100, word_min_freq=5, word_max_size=25000):
    """Stream train.jsonl once to build Franco/Egyptian char vocabs and a capped Franco word vocab."""
    src_chars, tgt_chars, src_words = Counter(), Counter(), Counter()
    with Path(train_path).open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            src_chars.update(row["Franco"])
            tgt_chars.update(row["Egyptian"])
            src_words.update(row["Franco"].lower().split())

    src_vocab = _vocab_from_counter(src_chars, min_freq=char_min_freq)
    tgt_vocab = _vocab_from_counter(tgt_chars, min_freq=char_min_freq)
    src_word_vocab = _vocab_from_counter(src_words, min_freq=word_min_freq, max_size=word_max_size)
    del src_chars, tgt_chars, src_words
    gc.collect()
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
                             src_word_vocab=None, batch_size=256, chunk_size=4000, max_examples=None):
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
            raw_chunk, src_vocab, tgt_vocab, tokenizer_name, src_word_vocab=src_word_vocab
        )
        loader = _make_loader(enc_chunk, batch_size=batch_size, shuffle=False, seed=0)
        for indices, source_ids, source_lengths, _, source_word_ids in loader:
            source_ids = source_ids.to(device)
            if source_word_ids is not None:
                source_word_ids = source_word_ids.to(device)
            generated, hit_limit = model.generate(
                source_ids, source_lengths, source_word_ids=source_word_ids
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
    label_smoothing=0.05,
    hidden_dim=256,
    num_layers=1,
    embedding_dim=128,
    word_embedding_dim=64,
    char_min_freq=100,
    word_min_freq=5,
    word_max_size=25000,
    dropout=0.1,
    seed=42,
    resume=False,
    max_chunks=None,
    log_path=None,
):
    """Stream full-split training in bounded RAM chunks with periodic validation and resume support."""
    from src.models.rnn import Seq2Seq

    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_path, val_path = Path(train_path), Path(val_path)
    checkpoint_path, latest_path = Path(checkpoint_path), Path(latest_path)

    with train_path.open("r", encoding="utf-8") as stream:
        total_train_lines = sum(1 for _ in stream)
    total_chunks = (total_train_lines + chunk_size - 1) // chunk_size

    if resume:
        if not latest_path.exists():
            raise FileNotFoundError(f"No latest checkpoint to resume: {latest_path}")
        saved = torch.load(latest_path, map_location=device, weights_only=True)
        src_vocab = saved["src_vocab"]
        tgt_vocab = saved["tgt_vocab"]
        src_word_vocab = saved["src_word_vocab"]
        model = Seq2Seq(**saved["config"]).to(device)
        model.load_state_dict(saved["state_dict"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2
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
            f"(best_val_CER={best_val_cer}, RSS={_rss_mb():.0f}MB)",
            log_path,
        )
    else:
        t0 = time.perf_counter()
        src_vocab, tgt_vocab, src_word_vocab = build_streaming_vocabs(
            train_path, char_min_freq=char_min_freq, word_min_freq=word_min_freq, word_max_size=word_max_size
        )
        _log_line(
            f"Built vocabs in {time.perf_counter()-t0:.1f}s -> "
            f"Franco chars={len(src_vocab)}, Egyptian chars={len(tgt_vocab)}, "
            f"Franco words={len(src_word_vocab)} (RSS={_rss_mb():.0f}MB)",
            log_path,
        )
        model = Seq2Seq(
            src_vocab_size=len(src_vocab),
            tgt_vocab_size=len(tgt_vocab),
            cell_type="gru",
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            dropout=dropout,
            use_one_hot=False,
            word_vocab_size=len(src_word_vocab),
            word_embedding_dim=word_embedding_dim,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2
        )
        best_val_cer = None
        history = []
        examples_seen = 0
        start_epoch, start_chunk = 1, 0

    params = sum(p.numel() for p in model.parameters())
    _log_line(
        f"Streaming BiGRU Hybrid | params={params:,} | train_lines={total_train_lines:,} "
        f"({total_chunks} chunks/epoch) | epochs={epochs} | device={device}",
        log_path,
    )

    val_raw = _sample_jsonl_split(val_path, val_monitor_size, seed=seed)
    val_enc = encode_examples(val_raw, src_vocab, tgt_vocab, "char", src_word_vocab=src_word_vocab)
    val_loader = _make_loader(val_enc, batch_size=batch_size, shuffle=False, seed=seed)
    del val_raw
    gc.collect()

    processed_chunks = 0
    stop_early = False
    for epoch in range(start_epoch, epochs + 1):
        for chunk_num, raw_chunk in enumerate(iter_jsonl_chunks(train_path, chunk_size), start=1):
            if epoch == start_epoch and chunk_num <= start_chunk:
                continue

            chunk_len = len(raw_chunk)
            enc_chunk = encode_examples(
                raw_chunk, src_vocab, tgt_vocab, "char", src_word_vocab=src_word_vocab
            )
            del raw_chunk
            for item in enc_chunk:
                item.pop("Franco", None)
                item.pop("Egyptian", None)
            loader = _make_loader(
                enc_chunk, batch_size=batch_size, shuffle=True, seed=seed + epoch * 1000 + chunk_num
            )
            train_stats = train_epoch(
                model, loader, optimizer, device, label_smoothing=label_smoothing
            )
            examples_seen += chunk_len
            processed_chunks += 1
            del enc_chunk, loader
            gc.collect()

            _log_line(
                f"Epoch {epoch}/{epochs} | Chunk {chunk_num:2d}/{total_chunks} | "
                f"seen={examples_seen:,} | train_loss={train_stats['train_loss']:.4f} | "
                f"{train_stats['train_seconds']:.1f}s | RSS={_rss_mb():.0f}MB",
                log_path,
            )

            hit_max = max_chunks is not None and processed_chunks >= max_chunks
            if chunk_num % eval_every_chunks == 0 or chunk_num == total_chunks or hit_max:
                val_loss = evaluate_loss(model, val_loader, device)
                scheduler.step(val_loss)
                val_metrics, _ = evaluate_generation(
                    model, val_enc, tgt_vocab, "char", device, batch_size=batch_size
                )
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
                history.append(entry)
                _log_line(
                    f"  -> EVAL E{epoch} C{chunk_num}: val_loss={val_loss:.4f} | "
                    f"val_CER={val_metrics['cer']:.4f} | val_WER={val_metrics['wer']:.4f} | "
                    f"exact={val_metrics['exact_match']:.2%} | EOS={val_metrics['eos_rate']:.1%} | "
                    f"lr={entry['lr']:.6f}",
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
                    },
                    latest_path,
                )

                if best_val_cer is None or val_metrics["cer"] < best_val_cer:
                    best_val_cer = val_metrics["cer"]
                    _atomic_torch_save(
                        {
                            "config": model.config,
                            "state_dict": model.state_dict(),
                            "src_vocab": src_vocab,
                            "tgt_vocab": tgt_vocab,
                            "tokenizer_name": "char",
                            "src_word_vocab": src_word_vocab,
                            "epoch": epoch,
                            "chunk": chunk_num,
                            "metrics": val_metrics,
                            "history": history,
                            "seed": seed,
                        },
                        checkpoint_path,
                    )
                    _log_line(f"  -> Saved new best checkpoint ({checkpoint_path}) CER={best_val_cer:.4f}", log_path)

            if hit_max:
                stop_early = True
                break
        start_chunk = 0
        if stop_early:
            break

    if max_chunks is not None:
        return {"history": history, "best_val_cer": best_val_cer, "smoke_stopped": True}

    # Final evaluation on untouched test splits using best saved weights.
    best_saved = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(best_saved["state_dict"])
    final_report = {
        "checkpoint": str(checkpoint_path),
        "best_epoch": best_saved["epoch"],
        "best_chunk": best_saved["chunk"],
        "best_val_metrics": best_saved["metrics"],
    }

    if shared_test_path and Path(shared_test_path).exists():
        shared_raw = load_jsonl_split(shared_test_path)
        shared_enc = encode_examples(
            shared_raw, src_vocab, tgt_vocab, "char", src_word_vocab=src_word_vocab
        )
        shared_metrics, _ = evaluate_generation(
            model, shared_enc, tgt_vocab, "char", device, batch_size=batch_size
        )
        final_report["shared_2k_test"] = shared_metrics
        _log_line(f"FINAL Shared 2K Test: {json.dumps(shared_metrics)}", log_path)
        del shared_raw, shared_enc
        gc.collect()

    if test_path and Path(test_path).exists():
        full_test_metrics = evaluate_streaming_split(
            model, test_path, src_vocab, tgt_vocab, "char", device,
            src_word_vocab=src_word_vocab, batch_size=batch_size,
        )
        final_report["full_test"] = full_test_metrics
        _log_line(f"FINAL Full Test: {json.dumps(full_test_metrics)}", log_path)

    from src.predict import predict_text
    pdf_preds = {}
    for sent in (
        "ana 3ayza aroo7 el gam3a",
        "enta 3amel eh?",
        "ana mesh fahma el mawdoo3",
        "momken tes3edny?",
    ):
        out = predict_text(sent, model, src_vocab, tgt_vocab, "char", src_word_vocab=src_word_vocab)
        pdf_preds[sent] = out
        _log_line(f"  PDF: {sent} -> {out['text']} (hit_limit={out['hit_decode_limit']})", log_path)
    final_report["pdf_predictions"] = pdf_preds

    test4_path = Path("test4.csv")
    if test4_path.exists():
        with test4_path.open("r", encoding="utf-8-sig", newline="") as stream:
            t4_rows = list(csv.DictReader(stream))
        if t4_rows:
            t4_pred = predict_text(
                t4_rows[0]["Franco"], model, src_vocab, tgt_vocab, "char", src_word_vocab=src_word_vocab
            )
            t4_metrics = evaluate_predictions(
                [normalize_text(t4_pred["text"])], [normalize_text(t4_rows[0]["Egyptian"])]
            )
            final_report["test4_csv"] = {**t4_metrics, "text": t4_pred["text"]}
            _log_line(f"FINAL test4.csv metrics: {json.dumps(t4_metrics)}", log_path)

    metrics_path = train_path.parent / "gru_full_metrics.json"
    metrics_path.write_text(json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8")
    _log_line(f"Saved full evaluation report to {metrics_path}", log_path)
    return final_report


def main():
    parser = argparse.ArgumentParser(
        description="Prepare shared disjoint train/val/test splits and train streaming full-corpus GRU."
    )
    parser.add_argument("--prepare-splits", action="store_true", help="Build 100K/2K/2K data/splits/*.jsonl")
    parser.add_argument("--prepare-full-splits", action="store_true", help="Build full data/splits_full/*.jsonl")
    parser.add_argument("--train-full-gru", action="store_true", help="Train streaming Char+Word Hybrid BiGRU")
    parser.add_argument("--train-size", type=int, default=100000)
    parser.add_argument("--val-size", type=int, default=2000)
    parser.add_argument("--test-size", type=int, default=2000)
    parser.add_argument("--max-chars", type=int, default=250)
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
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--log-file", type=Path, default=None)
    args = parser.parse_args()

    if args.prepare_splits:
        report = prepare_splits(
            output_dir=args.output_dir or Path("data/splits"),
            train_size=args.train_size,
            val_size=args.val_size,
            test_size=args.test_size,
            max_chars=args.max_chars,
        )
        print(json.dumps(report, indent=2))
    elif args.prepare_full_splits:
        report = prepare_full_splits(
            output_dir=args.output_dir or Path("data/splits_full"),
            max_chars=args.max_chars,
        )
        print(json.dumps(report, indent=2))
    elif args.train_full_gru:
        fit_streaming(
            train_path=args.train_path,
            val_path=args.val_path,
            test_path=args.test_path,
            shared_test_path=args.shared_test_path,
            checkpoint_path=args.checkpoint,
            latest_path=args.latest,
            epochs=args.epochs,
            chunk_size=args.chunk_size,
            eval_every_chunks=args.eval_every_chunks,
            batch_size=args.batch_size,
            lr=args.lr,
            resume=args.resume,
            max_chunks=args.max_chunks,
            log_path=args.log_file,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
