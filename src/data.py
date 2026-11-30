import argparse
import csv
import hashlib
import json
import random
import re
import string
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data_audit import ExampleAudit
from src.examples import (
    DEFAULT_MAX_LINE_CHARS,
    collect_record_examples,
    example_writer,
    source_digest,
    write_examples,
)
from src.preprocessing import normalize_text

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset.csv"
DATA_DIR = ROOT / "data"
SPLIT = DATA_DIR / "split.json"
COLUMNS = ("ID", "Franco", "Egyptian")
LEGACY_NORMALIZATION = "NFC, literal newline escapes, whitespace"
NORMALIZATION = (
    "NFC, compat forms, strip invisibles, Arabic lookalikes, "
    "literal newline escapes, whitespace, case-insensitive hash"
)
SEED = 42
DEV_RATIO = 0.1
PUNCTUATION = re.compile("[" + re.escape(string.punctuation + "،؛؟«»…") + "]")
UPPERCASE = re.compile(r"[A-Z]")
ARABIZI_DIGITS = re.compile(r"[2357]")


def file_hash(path=DATASET):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def iter_pairs(path=DATASET):
    """Yield unmodified fields; csv handles commas and quoted line breaks."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != list(COLUMNS):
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


def _source_hash(source, seed):
    return hashlib.sha256(f"{seed}\0{source.lower()}".encode("utf-8")).digest()


def _fold(source_hash, dev_ratio):
    fraction = int.from_bytes(source_hash[:8], "big") / 2**64
    return "dev" if fraction < dev_ratio else "train"


def load_split(path=DATASET, split_path=SPLIT, seed=SEED, dev_ratio=DEV_RATIO):
    """Create once, then reuse. Duplicate normalized inputs stay together."""
    path, split_path = Path(path), Path(split_path)
    if not 0 < dev_ratio < 1:
        raise ValueError("dev_ratio must be between zero and one")
    fingerprint = file_hash(path)
    if split_path.exists():
        saved = json.loads(split_path.read_text(encoding="utf-8"))
        base = (saved["dataset_sha256"], saved["seed"], saved["dev_ratio"])
        if base != (fingerprint, seed, dev_ratio) or saved["normalization"] not in (
            NORMALIZATION,
            LEGACY_NORMALIZATION,
        ):
            raise ValueError("Saved split does not match this dataset/settings")
        return saved

    assignments, empty_ids, seen = {}, [], set()
    for row in iter_pairs(path):
        example_id = row["ID"]
        if not example_id.isascii() or not example_id.isdecimal():
            raise ValueError(f"Expected a numeric ID, got {example_id!r}")
        numeric_id = example_id.lstrip("0") or "0"
        if numeric_id in seen:
            raise ValueError(f"Repeated numeric ID: {example_id!r}")
        seen.add(numeric_id)
        source = normalize_text(row["Franco"])
        if not source or not normalize_text(row["Egyptian"]):
            empty_ids.append(example_id)
            continue
        assignments[example_id] = _fold(_source_hash(source, seed), dev_ratio)
    saved = {
        "dataset_sha256": fingerprint, "seed": seed, "dev_ratio": dev_ratio,
        "normalization": NORMALIZATION,
        "empty_ids": empty_ids, "assignments": assignments,
    }
    split_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=split_path.parent) as staging:
        temporary = Path(staging) / split_path.name
        temporary.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        temporary.replace(split_path)
    return saved


def sample_experiment(train_size=2000, dev_size=200, tokenizer_size=10000,
                      path=DATASET, split_path=SPLIT, seed=SEED):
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


def _audit_text(stats, raw, cleaned):
    stats["blank_after_cleaning"] += not cleaned
    stats["changed_by_cleaning"] += raw != cleaned
    stats["with_line_breaks"] += "\n" in raw or "\r" in raw
    stats["with_literal_backslash_n"] += r"\n" in raw
    stats["with_common_punctuation"] += bool(PUNCTUATION.search(cleaned))
    stats["max_cleaned_characters"] = max(stats["max_cleaned_characters"], len(cleaned))


def _export_split(path, split, staging, example_unit, max_line_chars=DEFAULT_MAX_LINE_CHARS):
    assignments = split["assignments"]
    legacy = split["normalization"] == LEGACY_NORMALIZATION
    assigned_counts = Counter(train=0, dev=0)
    row_counts = Counter(train=0, dev=0)
    example_counts = Counter(train=0, dev=0)
    audit = ExampleAudit()
    dev_sources = set()
    overlapping_train_examples = 0
    cleaned_stats = {column: Counter() for column in COLUMNS[1:]}
    source_stats = Counter(with_uppercase_latin=0, with_arabizi_2357=0)
    first_targets, alternate_targets = {}, set()
    repeated_sources, duplicate_pairs = 0, 0
    empty_ids = []

    with (
        (staging / "train.csv").open("w", encoding="utf-8", newline="") as train,
        (staging / "dev.csv").open("w", encoding="utf-8", newline="") as dev,
        example_writer(staging / "train.examples.jsonl.gz") as train_examples,
        example_writer(staging / "dev.examples.jsonl.gz") as dev_examples,
    ):
        writers = {
            fold: csv.writer(stream, lineterminator="\n")
            for fold, stream in (("train", train), ("dev", dev))
        }
        for writer in writers.values():
            writer.writerow(COLUMNS)
        example_streams = {"train": train_examples, "dev": dev_examples}

        def export_row(row, fold):
            nonlocal overlapping_train_examples
            examples, skipped = collect_record_examples(
                row, example_unit, dev_sources, fold, audit, max_line_chars=max_line_chars,
            )
            overlapping_train_examples += skipped
            if not examples:
                return
            source = " ".join(" ".join(example["source"][:-1]) for example in examples)
            target = " ".join(" ".join(example["target"][1:-1]) for example in examples)
            # Cleaning can also make different complete records share the same source.
            row_key = source_digest(source)
            if fold == "dev":
                dev_sources.add(row_key)
            elif row_key in dev_sources:
                overlapping_train_examples += len(examples)
                return
            writers[fold].writerow((row["ID"], source, target))
            write_examples(example_streams[fold], examples)
            row_counts[fold] += 1
            example_counts[fold] += len(examples)

        for row in iter_pairs(path):
            example_id = row["ID"]
            source = normalize_text(row["Franco"])
            target = normalize_text(row["Egyptian"])
            _audit_text(cleaned_stats["Franco"], row["Franco"], source)
            _audit_text(cleaned_stats["Egyptian"], row["Egyptian"], target)
            source_stats["with_uppercase_latin"] += bool(UPPERCASE.search(source))
            source_stats["with_arabizi_2357"] += bool(ARABIZI_DIGITS.search(source))
            blank_pair = not (source and target)
            excluded_by_split = example_id not in assignments if legacy else blank_pair
            if excluded_by_split:
                empty_ids.append(example_id)
                continue

            source_hash = _source_hash(source, split["seed"])
            fold = assignments.get(example_id)
            if fold not in ("train", "dev") or (not legacy and fold != _fold(source_hash, split["dev_ratio"])):
                raise ValueError(f"Saved split has an unexpected assignment for ID {example_id}")
            assigned_counts[fold] += 1
            if fold == "dev":
                export_row(row, fold)

            target_hash = hashlib.sha256(target.encode("utf-8")).digest()
            first_target = first_targets.get(source_hash)
            if first_target is None:
                first_targets[source_hash] = target_hash
            else:
                repeated_sources += 1
                pair = (source_hash, target_hash)
                if target_hash == first_target or pair in alternate_targets:
                    duplicate_pairs += 1
                else:
                    alternate_targets.add(pair)

        if empty_ids != split["empty_ids"] or sum(assigned_counts.values()) != len(assignments):
            raise ValueError("Saved split does not account for all course records")
        # Finish indexing all dev examples before filtering training examples.
        for row in iter_pairs(path):
            if assignments.get(row["ID"]) == "train":
                export_row(row, "train")

    if not example_counts["train"] or not example_counts["dev"]:
        raise ValueError("Cleaning must leave examples in both training and development")
    retained = sum(row_counts.values())
    assigned = sum(assigned_counts.values())
    return {
        "dataset_sha256": split["dataset_sha256"],
        "seed": split["seed"],
        "target_dev_ratio": split["dev_ratio"],
        "actual_dev_ratio": row_counts["dev"] / retained,
        "normalization": split["normalization"],
        "raw_rows": assigned + len(empty_ids),
        "excluded_blank_pairs": len(empty_ids),
        "assigned_rows": dict(assigned_counts),
        "split_counts": dict(row_counts),
        "assigned_rows_without_exported_examples": assigned - retained,
        "example_unit": example_unit,
        "max_line_chars": max_line_chars,
        "example_counts": dict(example_counts),
        "train_examples_excluded_for_dev_source_overlap": overlapping_train_examples,
        "example_audit": audit.report(),
        "repeated_normalized_source_rows": repeated_sources,
        "duplicate_normalized_pair_rows": duplicate_pairs,
        "normalized_sources_with_multiple_targets": len({key for key, _ in alternate_targets}),
        "text_audit": {
            "Franco": dict(cleaned_stats["Franco"], **source_stats),
            "Egyptian": dict(cleaned_stats["Egyptian"]),
        },
    }


def prepare_data(path=DATASET, output_dir=DATA_DIR, *, example_unit="line", max_line_chars=DEFAULT_MAX_LINE_CHARS):
    """Write the whole-row splits, bounded training examples, and dataset audit."""
    if example_unit not in ("line", "row"):
        raise ValueError("example unit must be 'line' or 'row'")
    if max_line_chars is not None and max_line_chars < 0:
        raise ValueError("max_line_chars must be non-negative")
    path, output_dir = Path(path), Path(output_dir)
    split_path = output_dir / "split.json"
    outputs = ("train.csv", "dev.csv", "train.examples.jsonl.gz", "dev.examples.jsonl.gz",
               "preprocessing_report.json")
    if path.resolve() in {(output_dir / name).resolve() for name in (*outputs, split_path.name)}:
        raise ValueError("The source dataset must be separate from generated files")
    split = load_split(path, split_path)
    with TemporaryDirectory(dir=output_dir) as temp_dir:
        staging = Path(temp_dir)
        report = _export_split(path, split, staging, example_unit, max_line_chars=max_line_chars)
        (staging / outputs[-1]).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for name in outputs:
            (staging / name).replace(output_dir / name)
    return report


def main():
    parser = argparse.ArgumentParser(description="Prepare the shared split and Franco/Arabic training examples.")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--example-unit", choices=("line", "row"), default="line",
                        help="aligned lines with whole-row fallback (default), or whole CSV rows")
    parser.add_argument("--max-line-chars", type=int, default=DEFAULT_MAX_LINE_CHARS,
                        help="sentence-split aligned lines longer than this threshold (0 disables splitting)")
    args = parser.parse_args()
    try:
        report = prepare_data(
            args.dataset, args.output_dir,
            example_unit=args.example_unit, max_line_chars=args.max_line_chars,
        )
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Data preparation failed: {error}\n")
    print(json.dumps(report, indent=2))


def explode_lines(df: pd.DataFrame, limit: int = 0, seed: int = SEED, max_chars: int = 0):
    """Turn multi-line documents into aligned line pairs (Franco line i <-> Egyptian line i).

    Documents are visited in a seeded random order; a document is skipped if its Franco and
    Egyptian line counts differ (we can't align it). Stops once `limit` pairs are collected
    (0 = no limit). Pairs where either side is longer than `max_chars` characters are skipped
    (0 = keep all). New IDs look like "<docID>_<lineNo>", so train/dev stay disjoint by document.
    Returns (DataFrame, stats dict).
    """
    order = np.random.RandomState(seed).permutation(len(df))
    ids, fr, eg = df[ID].values, df[FRANCO].values, df[EGYPTIAN].values
    rows, seen, used, skipped = [], 0, 0, 0
    for k in order:
        seen += 1
        if pd.isna(fr[k]) or pd.isna(eg[k]):
            skipped += 1
            continue
        f_lines, e_lines = str(fr[k]).split("\n"), str(eg[k]).split("\n")
        if len(f_lines) != len(e_lines):
            skipped += 1
            continue
        added = False
        for n, (f, e) in enumerate(zip(f_lines, e_lines)):
            f, e = f.strip(), e.strip()
            if f and e and (not max_chars or (len(f) <= max_chars and len(e) <= max_chars)):
                rows.append((f"{ids[k]}_{n}", f, e))
                added = True
        used += added
        if limit and len(rows) >= limit:
            break
    if limit:
        rows = rows[:limit]
    stats = {"docs_seen": seen, "docs_used": used, "docs_skipped_line_mismatch": skipped, "pairs": len(rows)}
    return pd.DataFrame(rows, columns=[ID, FRANCO, EGYPTIAN]), stats


if __name__ == "__main__":
    main()
