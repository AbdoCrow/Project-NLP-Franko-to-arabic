"""Write a submission CSV (ID,Egyptian) for a Franco test CSV, in the sample submission's row order.

Run:      python -m src.submit --checkpoint saved_models/transformer_v4_hybrid.pt
Validate: python -m src.submit --checkpoint ... --score-jsonl data/splits_full/val.jsonl --score-rows 300
"""

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path

import torch

from src.evaluate import evaluate_predictions
from src.predict import _generate_chunks, load_model, split_into_chunks
from src.preprocessing import clean_dataset_pair, normalize_text
from src.tokenization import get_tokenizer


_LOOP = re.compile(r"(.{2,30}?)\1{4,}")  # the same text five or more times in a row


_FAQ_SYMBOLS = str.maketrans("%?,;0123456789", "٪؟،؛٠١٢٣٤٥٦٧٨٩")


def source_chunks(text, chunk_chars):
    """Apply the training-time source cleaning per line, then split to training-length chunks."""
    lines = []
    for line in text.replace("\\n", "\n").splitlines():
        cleaned = clean_dataset_pair(normalize_text(line), "")[0]
        if cleaned:
            lines.append(split_into_chunks(cleaned, max_chars=chunk_chars))
    return lines


def load_cache(path, checkpoint, beam_size=1):
    """Return {chunk: (prediction, hit_limit, early_eos)}; refuse a cache from another checkpoint or beam size."""
    stamp = {"checkpoint": str(checkpoint.resolve()), "mtime": checkpoint.stat().st_mtime}
    if beam_size > 1:
        stamp["beam_size"] = beam_size
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(stamp) + "\n", encoding="utf-8")
        return {}
    done = {}
    with path.open("r", encoding="utf-8") as stream:
        if json.loads(next(stream)) != stamp:
            raise ValueError(f"{path} belongs to another checkpoint or beam size; pass a different --cache")
        for line in stream:
            try:
                chunk, *result = json.loads(line)
            except json.JSONDecodeError:  # a killed run can leave one partial line
                continue
            done[chunk] = result
    return done


def decode_chunks(chunks, args, cache_path=None):
    """Decode unique chunks in length order, saving each batch so a killed run can resume.

    After a greedy run, chunks that hit the length limit or looped are decoded again with beam search and n-gram blocking.
    """
    done = load_cache(cache_path, args.checkpoint, args.beam_size) if cache_path else {}
    todo = sorted(set(chunks) - done.keys(), key=lambda c: (-len(c), c))
    print(f"{len(set(chunks))} unique chunks, {len(todo)} left to decode", flush=True)

    def failed():
        if args.beam_size > 1:  # already decoded with the retry settings
            return []
        return sorted(c for c in set(chunks) if c in done and (done[c][1] or _LOOP.search(done[c][0])))

    if not todo and not failed():
        return done
    model, src_vocab, tgt_vocab, tok_name, saved = load_model(args.checkpoint, args.device)
    word_vocab = saved.get("src_word_vocab")
    if saved.get("use_spans"):
        raise ValueError("src.submit supports checkpoints trained without spans only")
    del saved
    tokenizer = get_tokenizer(tok_name)
    stream = cache_path.open("a", encoding="utf-8") if cache_path else None
    if stream:
        stream.write("\n")  # isolate any partial line left by a killed run
    started = time.perf_counter()

    def decode(batch, beam_size, no_repeat_ngram_size):
        with torch.inference_mode():
            texts, hits, early, _ = _generate_chunks(
                batch, [[] for _ in batch], model, src_vocab, tgt_vocab, tokenizer, tok_name,
                word_vocab, max_steps=None, beam_size=beam_size, length_penalty=0.8,
                no_repeat_ngram_size=no_repeat_ngram_size, use_spans=False,
            )
        for chunk, *result in zip(batch, texts, hits, early):
            done[chunk] = result
            if stream:
                stream.write(json.dumps([chunk, *result], ensure_ascii=False) + "\n")
        if stream:
            stream.flush()

    try:
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start:start + args.batch_size]
            decode(batch, args.beam_size, no_repeat_ngram_size=18 if args.beam_size > 1 else 0)
            if (start // args.batch_size) % 20 == 0:
                count = start + len(batch)
                print(f"{count}/{len(todo)} chunks, {time.perf_counter() - started:.0f}s", flush=True)
        retry = failed()
        print(f"Retrying {len(retry)} looping chunks with beam search", flush=True)
        for start in range(0, len(retry), 64):
            decode(retry[start:start + 64], beam_size=4, no_repeat_ngram_size=18)
    finally:
        if stream:
            stream.close()
    return done


def join_row(lines, done):
    text = "\n".join(normalize_text(" ".join(done[c][0] for c in chunks)) for chunks in lines)
    return text.translate(_FAQ_SYMBOLS)


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        return reader.fieldnames, list(reader)


def score(args):
    """Rebuild whole paragraphs from held-out aligned lines and score the submission path on them."""
    parents = {}
    with args.score_jsonl.open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["ID"] not in parents and len(parents) >= args.score_rows:
                break
            parents.setdefault(row["ID"], []).append(row)
    rows = [source_chunks(" ".join(r["Franco"] for r in group), args.chunk_chars) for group in parents.values()]
    refs = [" ".join(r["Egyptian"] for r in group) for group in parents.values()]
    done = decode_chunks([c for row in rows for line in row for c in line], args)
    print(json.dumps(evaluate_predictions([join_row(row, done) for row in rows], refs), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test", type=Path, default=Path("test.csv"))
    parser.add_argument("--sample", type=Path, default=Path("sample_submission.csv"))
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--cache", type=Path, default=Path("data/submission_cache.jsonl"))
    parser.add_argument("--chunk-chars", type=int, default=180)
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--score-jsonl", type=Path, help="Score held-out rows instead of writing a submission")
    parser.add_argument("--score-rows", type=int, default=300)
    args = parser.parse_args()

    if args.score_jsonl:
        score(args)
        return

    columns, sample = read_csv(args.sample)
    _, test = read_csv(args.test)
    if columns != ["ID", "Egyptian"]:
        raise ValueError(f"Unexpected sample submission columns: {columns}")
    rows = {row["ID"]: source_chunks(row["Franco"], args.chunk_chars) for row in test}
    ids = [row["ID"] for row in sample]
    if len(rows) != len(test) or len(set(ids)) != len(ids) or set(ids) != set(rows):
        raise ValueError("Test and sample submission IDs must be unique and identical")

    chunks = [c for row in rows.values() for line in row for c in line]
    done = decode_chunks(chunks, args, args.cache)
    predictions = {row_id: join_row(row, done) for row_id, row in rows.items()}
    blank = [row_id for row_id, text in predictions.items() if not text.strip()]
    if blank:
        print(f"Warning: {len(blank)} blank predictions, IDs {blank[:10]}")
    print(f"Chunks at decode limit: {sum(done[c][1] for c in chunks)}, early EOS: {sum(done[c][2] for c in chunks)}")

    staged = args.output.with_name(args.output.name + ".tmp")
    with staged.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows((row_id, predictions[row_id]) for row_id in ids)
    os.replace(staged, args.output)
    print(f"Wrote {len(ids)} rows to {args.output}")


if __name__ == "__main__":
    main()
