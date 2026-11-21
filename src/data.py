"""Read the course CSV and save split IDs without copying or changing its text."""

import csv
import hashlib
import json
import random
from pathlib import Path

from src.preprocessing import normalize_text

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset.csv"
SPLIT = ROOT / "data" / "split.json"


def file_hash(path=DATASET):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def iter_pairs(path=DATASET):
    """Yield unmodified fields; csv handles commas and quoted line breaks."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != ["ID", "Franco", "Egyptian"]:
            raise ValueError("Expected columns: ID, Franco, Egyptian")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Invalid CSV record near line {reader.line_num}")
            yield row


def get_pairs(ids, path=DATASET):
    """Look up complete records for inspection without shortened table displays."""
    ids = [str(value) for value in ids]
    if not ids:
        return []
    wanted = set(ids)
    found = {}
    for row in iter_pairs(path):
        if row["ID"] in wanted:
            found[row["ID"]] = row
            if len(found) == len(wanted):
                break
    if wanted - found.keys():
        raise ValueError(f"IDs not found: {sorted(wanted - found.keys())}")
    return [found[value] for value in ids]


def load_split(path=DATASET, split_path=SPLIT, seed=42, dev_ratio=0.1):
    """Create once, then reuse. Duplicate normalized inputs stay together."""
    path, split_path = Path(path), Path(split_path)
    if not 0 < dev_ratio < 1:
        raise ValueError("dev_ratio must be between zero and one")
    fingerprint = file_hash(path)
    if split_path.exists():
        saved = json.loads(split_path.read_text(encoding="utf-8"))
        if (saved["dataset_sha256"], saved["seed"], saved["dev_ratio"]) != (
            fingerprint, seed, dev_ratio
        ):
            raise ValueError("Saved split does not match this dataset/settings")
        return saved

    assignments, empty_ids, seen = {}, [], set()
    for row in iter_pairs(path):
        example_id = row["ID"]
        if not example_id or example_id in seen:
            raise ValueError(f"Missing or repeated ID: {example_id!r}")
        seen.add(example_id)
        source = normalize_text(row["Franco"])
        if not source or not normalize_text(row["Egyptian"]):
            empty_ids.append(example_id)
            continue
        # A stable hash gives an approximately 90/10 split without holding text.
        key = f"{seed}\0{source}".encode("utf-8")
        fraction = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64
        assignments[example_id] = "dev" if fraction < dev_ratio else "train"
    saved = {
        "dataset_sha256": fingerprint, "seed": seed, "dev_ratio": dev_ratio,
        "normalization": "NFC, literal newline escapes, whitespace",
        "empty_ids": empty_ids, "assignments": assignments,
    }
    split_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = split_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    temporary.replace(split_path)
    return saved


def sample_experiment(train_size=2000, dev_size=200, tokenizer_size=10000,
                      path=DATASET, split_path=SPLIT, seed=42):
    """Sample whole pairs across the file; apply no length/alignment filters."""
    if min(train_size, dev_size, tokenizer_size) < 1:
        raise ValueError("Sample sizes must be positive")
    split = load_split(path, split_path, seed)
    capacities = {"train": train_size, "dev": dev_size, "tokenizer": tokenizer_size}
    pools = {name: [] for name in capacities}
    counts = {name: 0 for name in capacities}
    generators = {name: random.Random(seed + i) for i, name in enumerate(capacities)}
    for row in iter_pairs(path):
        fold = split["assignments"].get(row["ID"])
        if fold is None:  # Only the recorded empty pairs are excluded.
            continue
        for name in (["train", "tokenizer"] if fold == "train" else ["dev"]):
            counts[name] += 1
            pool = pools[name]
            if len(pool) < capacities[name]:
                pool.append(row)
            else:
                index = generators[name].randrange(counts[name])
                if index < capacities[name]:
                    pool[index] = row
    for fold in pools:
        generators[fold].shuffle(pools[fold])
        if len(pools[fold]) < capacities[fold]:
            raise ValueError(f"Not enough {fold} examples for the requested sample")
    metadata = {key: value for key, value in split.items() if key != "assignments"}
    metadata["split_counts"] = {name: counts[name] for name in ("train", "dev")}
    return pools["train"], pools["dev"], pools["tokenizer"], metadata
