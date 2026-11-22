"""Shared split management, batching, training, and evaluation helpers (RNN, GRU, LSTM, Transformer)."""

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Sampler

from src.evaluate import evaluate_predictions
from src.examples import iter_examples
from src.preprocessing import normalize_text
from src.tokenization import EOS_ID, PAD_ID, UNK_ID, decode_ids, encode_text, get_tokenizer, invert_vocab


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


def verify_splits_disjoint(train_path, val_path, test_path):
    """Load all three split files and assert zero parent-ID or source-text leakage."""
    splits = {
        "train": load_jsonl_split(train_path),
        "val": load_jsonl_split(val_path),
        "test": load_jsonl_split(test_path),
    }
    ids = {name: {row["ID"] for row in rows} for name, rows in splits.items()}
    sources = {name: {normalize_text(row["Franco"]) for row in rows} for name, rows in splits.items()}

    report = {"counts": {name: len(rows) for name, rows in splits.items()}, "overlaps": {}}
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


def main():
    parser = argparse.ArgumentParser(
        description="Prepare shared disjoint train/val/test splits for all models (RNN, GRU, LSTM, Transformer)."
    )
    parser.add_argument("--prepare-splits", action="store_true", help="Build data/splits/*.jsonl")
    parser.add_argument("--train-size", type=int, default=100000)
    parser.add_argument("--val-size", type=int, default=2000)
    parser.add_argument("--test-size", type=int, default=2000)
    parser.add_argument("--max-chars", type=int, default=250)
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    args = parser.parse_args()

    if args.prepare_splits:
        report = prepare_splits(
            output_dir=args.output_dir,
            train_size=args.train_size,
            val_size=args.val_size,
            test_size=args.test_size,
            max_chars=args.max_chars,
        )
        print(json.dumps(report, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
