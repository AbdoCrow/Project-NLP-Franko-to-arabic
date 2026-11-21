"""Disk-backed tokens for the full course corpus, without changing dataset.csv."""

import hashlib
import inspect
import json
from collections import Counter
from itertools import batched
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from src.data import DATASET, ROOT, SPLIT, file_hash, iter_pairs, load_split
from src.preprocessing import normalize_text
from src.tokenization import BOS, EOS

CACHE = ROOT / "data" / "full_tokens"


def prepare_cache(cache_dir=CACHE, dataset=DATASET, split_path=SPLIT,
                  tokenizer_path=ROOT / "data" / "bpe.json"):
    """Encode once in small chunks; source/target sequences remain complete."""
    cache_dir = Path(cache_dir)
    split = load_split(dataset, split_path)
    saved_tokenizer = json.loads(Path(tokenizer_path).read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_str(saved_tokenizer["tokenizer"])
    identity = {
        "dataset_sha256": split["dataset_sha256"],
        "split_sha256": file_hash(split_path),
        "tokenizer_sha256": hashlib.sha256(tokenizer.to_str().encode()).hexdigest(),
        "normalizer_sha256": hashlib.sha256(inspect.getsource(normalize_text).encode()).hexdigest(),
    }
    metadata_path = cache_dir / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["identity"] != identity:
            raise ValueError("Full token cache belongs to different data/tokenizer settings")
        return TokenCache(cache_dir)

    cache_dir.mkdir(parents=True, exist_ok=True)
    assignments = split["assignments"]
    counts = Counter(assignments.values())
    count = len(assignments)
    dtype = np.dtype("uint16" if tokenizer.get_vocab_size() <= 65536 else "uint32")
    source_offsets = np.lib.format.open_memmap(cache_dir / "source_offsets.npy", mode="w+", dtype="uint64", shape=(count + 1,))
    target_offsets = np.lib.format.open_memmap(cache_dir / "target_offsets.npy", mode="w+", dtype="uint64", shape=(count + 1,))
    ids = np.lib.format.open_memmap(cache_dir / "ids.npy", mode="w+", dtype="uint32", shape=(count,))
    train_indices = np.lib.format.open_memmap(cache_dir / "train_indices.npy", mode="w+", dtype="uint32", shape=(counts["train"],))
    dev_indices = np.lib.format.open_memmap(cache_dir / "dev_indices.npy", mode="w+", dtype="uint32", shape=(counts["dev"],))
    source_offsets[0] = target_offsets[0] = 0
    position, train_position, dev_position, previous_id = 0, 0, 0, 0
    max_source = max_target = 0
    with (cache_dir / "source.bin").open("wb") as source_file, (cache_dir / "target.bin").open("wb") as target_file:
        for rows in batched(iter_pairs(dataset), 128):
            rows = [row for row in rows if row["ID"] in assignments]
            texts = [normalize_text(row[column]) for row in rows for column in ("Franco", "Egyptian")]
            encoded = tokenizer.encode_batch(texts)
            for row, source, target in zip(rows, encoded[::2], encoded[1::2]):
                example_id = int(row["ID"])
                if str(example_id) != row["ID"] or example_id <= previous_id:
                    raise ValueError("Full cache expects the course file's increasing numeric IDs")
                previous_id = example_id
                source_ids = np.asarray(source.ids + [EOS], dtype=dtype)
                target_ids = np.asarray([BOS] + target.ids + [EOS], dtype=dtype)
                source_ids.tofile(source_file)
                target_ids.tofile(target_file)
                ids[position] = example_id
                source_offsets[position + 1] = source_offsets[position] + len(source_ids)
                target_offsets[position + 1] = target_offsets[position] + len(target_ids)
                max_source, max_target = max(max_source, len(source_ids)), max(max_target, len(target_ids))
                if assignments[row["ID"]] == "train":
                    train_indices[train_position] = position
                    train_position += 1
                else:
                    dev_indices[dev_position] = position
                    dev_position += 1
                position += 1
            if position and position % 10000 < 128:
                print(f"Cached {position:,}/{count:,} whole pairs", flush=True)
    if (position, train_position, dev_position) != (count, counts["train"], counts["dev"]):
        raise ValueError("Cache row counts do not match the saved split")
    metadata = {
        "identity": identity, "pairs": count, "train_pairs": train_position, "dev_pairs": dev_position,
        "dtype": dtype.str, "source_tokens": int(source_offsets[-1]), "target_tokens": int(target_offsets[-1]),
        "max_source_tokens": max_source, "max_target_tokens": max_target,
        "tokenizer": tokenizer.to_str(), "empty_ids": split["empty_ids"],
    }
    for array in (source_offsets, target_offsets, ids, train_indices, dev_indices):
        array.flush()
    temporary = metadata_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(metadata), encoding="utf-8")
    temporary.replace(metadata_path)
    return TokenCache(cache_dir)


class TokenCache:
    """Read-only memory maps: token data stays on disk instead of filling RAM."""

    def __init__(self, path=CACHE):
        self.path = Path(path)
        self.metadata = json.loads((self.path / "metadata.json").read_text(encoding="utf-8"))
        self.tokenizer = Tokenizer.from_str(self.metadata["tokenizer"])
        dtype = np.dtype(self.metadata["dtype"])
        for name in ("source", "target"):
            tokens = self.metadata[f"{name}_tokens"]
            if (self.path / f"{name}.bin").stat().st_size != tokens * dtype.itemsize:
                raise ValueError(f"Incomplete {name} token cache")
            setattr(self, name, np.memmap(self.path / f"{name}.bin", mode="r", dtype=dtype, shape=(tokens,)))
        for name in ("source_offsets", "target_offsets", "ids", "train_indices", "dev_indices"):
            setattr(self, name, np.load(self.path / f"{name}.npy", mmap_mode="r"))
        self.lengths = np.maximum(np.diff(self.source_offsets), np.diff(self.target_offsets) - 1).astype(np.uint32)

    def row(self, index):
        index = int(index)
        return {
            "ID": str(int(self.ids[index])),
            "source": self.source[int(self.source_offsets[index]):int(self.source_offsets[index + 1])],
            "target": self.target[int(self.target_offsets[index]):int(self.target_offsets[index + 1])],
        }

    def index_for_id(self, example_id):
        index = int(np.searchsorted(self.ids, int(example_id)))
        if index >= len(self.ids) or int(self.ids[index]) != int(example_id):
            raise ValueError(f"ID not found in cache: {example_id}")
        return index

    def training_batches(self, seed, sizes=(32, 16, 8, 4)):
        """Shuffle row indices by length; only each current batch is materialized."""
        if len(sizes) != 4 or min(sizes) < 1:
            raise ValueError("Need four positive batch sizes")
        rng, groups = np.random.default_rng(seed), []
        lengths = self.lengths[self.train_indices]
        for low, high, size in zip((0, 512, 1024, 2048), (512, 1024, 2048, np.inf), sizes):
            indices = np.asarray(self.train_indices[(lengths > low) & (lengths <= high)]).copy()
            rng.shuffle(indices)
            groups.extend(indices[start:start + size] for start in range(0, len(indices), size))
        order = rng.permutation(len(groups))
        return [groups[int(index)] for index in order]
