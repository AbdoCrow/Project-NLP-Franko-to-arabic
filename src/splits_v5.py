"""Clean v5 split builder:
- Document-level deduplication before splitting
- Strictly disjoint Document-ID splits: ~99% train, ~10K val, 1,000 whole-document dev (+ segment dev)
- Drops all fallback=True misaligned docs and Q1-Q9/Q13 rejected segments
- Packs consecutive clean lines/sentences within each document with spaces up to pack_max_chars (260)
  so training includes inline-joined dialogues (" - ") and paragraph-length contexts
- Computes 0.5th-99.5th percentile length-ratio bounds strictly on training segments only
- Preserves raw Franco casing (pre-smart-lowercase) for Step 4 case/boundary meta features
- Preserves exact \\n and blank-line structure on whole-document dev_docs.jsonl
"""

import argparse
import csv
import gc
import hashlib
import json
import os
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from src.examples import split_aligned_sentences
from src.preprocessing import (
    clean_dataset_pair,
    compute_length_ratio_bounds,
    normalize_text,
)


def _length_distribution(lengths):
    """Return summary percentiles and mean for a list of character lengths."""
    if not lengths:
        return None
    vals = sorted(int(x) for x in lengths)
    n = len(vals)

    def _pct(p):
        if n == 1:
            return vals[0]
        pos = (p / 100.0) * (n - 1)
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        return round(vals[lo] + (pos - lo) * (vals[hi] - vals[lo]), 1)

    return {
        "count": n,
        "min": vals[0],
        "p25": _pct(25),
        "median": _pct(50),
        "p75": _pct(75),
        "p90": _pct(90),
        "max": vals[-1],
        "mean": round(sum(vals) / n, 1),
    }


def _clean_whole_doc_lines(fr_lines, eg_lines, had_any_rejection):
    """Preserve exact blank lines when no segments were dropped; otherwise tidy orphaned blank runs."""
    if not had_any_rejection:
        return fr_lines, eg_lines
    cleaned_fr, cleaned_eg = [], []
    for fl, el in zip(fr_lines, eg_lines):
        if not fl and not el:
            if cleaned_fr and cleaned_fr[-1] != "":
                cleaned_fr.append("")
                cleaned_eg.append("")
        else:
            cleaned_fr.append(fl)
            cleaned_eg.append(el)
    while cleaned_fr and cleaned_fr[-1] == "":
        cleaned_fr.pop()
        cleaned_eg.pop()
    return cleaned_fr, cleaned_eg


def _doc_sort_key(doc_id, seed=42):
    return hashlib.sha256(f"{seed}\0doc\0{doc_id}".encode("utf-8")).digest()


def _text_digest(text):
    return hashlib.sha256(normalize_text(text).lower().encode("utf-8")).digest()[:16]


def _align_document_lines(fr_raw, eg_raw):
    """Align raw document lines preserving exact blank-line positions when nonblank line counts match.

    Returns (aligned_slots, is_fallback) where each slot is either ("", "") for a preserved blank line
    or (norm_fr, norm_eg) for a nonblank aligned line pair.
    """
    fr_lines = fr_raw.replace(r"\n", "\n").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    eg_lines = eg_raw.replace(r"\n", "\n").replace("\r\n", "\n").replace("\r", "\n").split("\n")

    fr_nonblank = [(i, normalize_text(l)) for i, l in enumerate(fr_lines) if normalize_text(l)]
    eg_nonblank = [(i, normalize_text(l)) for i, l in enumerate(eg_lines) if normalize_text(l)]
    if not fr_nonblank or len(fr_nonblank) != len(eg_nonblank):
        return [], True

    # If raw line counts match and blank line slots match too, preserve exact blank lines verbatim!
    if len(fr_lines) == len(eg_lines):
        fr_blanks = [i for i, l in enumerate(fr_lines) if not normalize_text(l)]
        eg_blanks = [i for i, l in enumerate(eg_lines) if not normalize_text(l)]
        if fr_blanks == eg_blanks:
            slots = []
            for fl, el in zip(fr_lines, eg_lines):
                nf, ne = normalize_text(fl), normalize_text(el)
                slots.append((nf, ne) if (nf and ne) else ("", ""))
            return slots, False

    # Otherwise align nonblank lines 1-to-1 (dropping mismatched blank lines).
    return [(nf, ne) for (_, nf), (_, ne) in zip(fr_nonblank, eg_nonblank)], False


def _pack_clean_segments(seg_stream, pack_max_chars=260, min_chars=2):
    """Pack consecutive clean segments from the same document with single spaces up to pack_max_chars.

    None entries act as hard barriers (never pack across rejected segments).
    """
    packed = []
    cur_fr, cur_eg = "", ""
    for item in seg_stream:
        if item is None:
            if cur_fr:
                if len(cur_fr) >= min_chars and len(cur_eg) >= min_chars:
                    packed.append((cur_fr, cur_eg))
                cur_fr, cur_eg = "", ""
            continue
        fr, eg = item
        if len(fr) > pack_max_chars or len(eg) > pack_max_chars:
            # Flush current buffer, keep oversized clean sentence only if within hard cap (300)
            if cur_fr:
                if len(cur_fr) >= min_chars and len(cur_eg) >= min_chars:
                    packed.append((cur_fr, cur_eg))
                cur_fr, cur_eg = "", ""
            if len(fr) <= 300 and len(eg) <= 300 and len(fr) >= min_chars and len(eg) >= min_chars:
                packed.append((fr, eg))
            continue
        if not cur_fr:
            cur_fr, cur_eg = fr, eg
        elif len(cur_fr) + 1 + len(fr) <= pack_max_chars and len(cur_eg) + 1 + len(eg) <= pack_max_chars:
            cur_fr = f"{cur_fr} {fr}"
            cur_eg = f"{cur_eg} {eg}"
        else:
            if len(cur_fr) >= min_chars and len(cur_eg) >= min_chars:
                packed.append((cur_fr, cur_eg))
            cur_fr, cur_eg = fr, eg
    if cur_fr and len(cur_fr) >= min_chars and len(cur_eg) >= min_chars:
        packed.append((cur_fr, cur_eg))
    return packed


def _process_doc_batch(args):
    """Worker: clean & pack a batch of raw documents into segments + whole-doc metadata."""
    rows, pack_max_chars, min_chars = args
    results = []
    stats = Counter()

    for rid, orig_fold, fr_raw, eg_raw in rows:
        slots, is_fb = _align_document_lines(fr_raw, eg_raw)
        if is_fb:
            stats["fallback_docs_dropped"] += 1
            continue

        seg_stream = []
        whole_doc_fr_lines = []
        whole_doc_eg_lines = []
        had_any_rejection = False
        unpacked_count = 0

        for s_line, t_line in slots:
            if not s_line and not t_line:
                whole_doc_fr_lines.append("")
                whole_doc_eg_lines.append("")
                continue

            sub_pairs = split_aligned_sentences(s_line, t_line, max_chars=pack_max_chars)
            cleaned_line_fr = []
            cleaned_line_eg = []
            for s, t in sub_pairs:
                c_src, c_tgt, _, rej = clean_dataset_pair(s, t, apply_smart_lowercase=False)
                if rej:
                    had_any_rejection = True
                    stats["rejected_segments"] += 1
                    seg_stream.append(None)
                else:
                    unpacked_count += 1
                    seg_stream.append((c_src, c_tgt))
                    cleaned_line_fr.append(c_src)
                    cleaned_line_eg.append(c_tgt)
            if cleaned_line_fr:
                whole_doc_fr_lines.append(" ".join(cleaned_line_fr))
                whole_doc_eg_lines.append(" ".join(cleaned_line_eg))

        packed = _pack_clean_segments(seg_stream, pack_max_chars=pack_max_chars, min_chars=min_chars)
        if not packed:
            stats["empty_after_clean_docs"] += 1
            continue

        stats["clean_docs"] += 1
        stats["unpacked_segments"] += unpacked_count
        stats["packed_segments"] += len(packed)

        whole_doc = None
        if any(whole_doc_fr_lines):
            wd_fr_lines, wd_eg_lines = _clean_whole_doc_lines(
                whole_doc_fr_lines, whole_doc_eg_lines, had_any_rejection
            )
            fr_doc = "\n".join(wd_fr_lines)
            eg_doc = "\n".join(wd_eg_lines)
            if fr_doc.strip() and eg_doc.strip():
                whole_doc = {
                    "ID": rid,
                    "Franco": fr_doc,
                    "Egyptian": eg_doc,
                    "Franco_single_line": " ".join(l for l in wd_fr_lines if l),
                    "Egyptian_single_line": " ".join(l for l in wd_eg_lines if l),
                    "num_lines": len(wd_fr_lines),
                    "has_newlines": "\n" in fr_doc,
                    "had_rejection": had_any_rejection,
                }

        results.append((rid, orig_fold, packed, whole_doc, had_any_rejection))

    return results, stats


def prepare_v5_splits(
    dataset_path="dataset.csv",
    split_json_path="data/split.json",
    output_dir="data/splits_v5",
    dev_doc_count=1000,
    val_target_segments=10000,
    pack_max_chars=260,
    min_chars=2,
    low_pct=0.5,
    high_pct=99.5,
    num_shuffle_buckets=32,
    seed=42,
    workers=None,
    test_csv_path="test.csv",
):
    """Build strictly disjoint document-ID v5 splits with dedup, packing, and train-only percentile bounds."""
    t0 = time.perf_counter()
    dataset_path = Path(dataset_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load original split assignments if present so dev_docs & val come from the original untouched dev fold.
    orig_assignments = {}
    if split_json_path is not None and Path(split_json_path).exists():
        orig_assignments = json.loads(Path(split_json_path).read_text(encoding="utf-8")).get("assignments", {})

    # Pass 1: Document-level dedup + deterministic selection of dev_docs & val_docs candidates (strictly by doc ID).
    seen_doc_digests = set()
    dup_docs = 0
    blank_docs = 0
    raw_docs_count = 0
    dev_fold_ids = []

    with dataset_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            raw_docs_count += 1
            rid = row["ID"]
            fr_norm = normalize_text(row["Franco"] or "")
            eg_norm = normalize_text(row["Egyptian"] or "")
            if not fr_norm or not eg_norm:
                blank_docs += 1
                continue
            d_key = hashlib.blake2b(fr_norm.lower().encode("utf-8"), digest_size=12).digest()
            if d_key in seen_doc_digests:
                dup_docs += 1
                continue
            seen_doc_digests.add(d_key)
            fold = orig_assignments.get(rid)
            if fold == "dev" or (not orig_assignments and (_doc_sort_key(rid, seed)[0] < 26)):
                dev_fold_ids.append(rid)

    # Deterministic order of dev-fold doc IDs:
    # Reserve first slice as dev_doc candidates, next slice as val candidates; remainder join ~99% train!
    dev_fold_ids.sort(key=lambda rid: _doc_sort_key(rid, seed))
    dev_candidate_set = set(dev_fold_ids[: max(dev_doc_count * 4, 200)])
    val_candidate_rank = {rid: idx for idx, rid in enumerate(dev_fold_ids)}

    if workers is None:
        workers = min(8, max(1, (os.cpu_count() or 4) - 2))

    # Pass 2: Stream & clean all non-duplicate docs in parallel; stage train candidates to 32 buckets.
    stats = Counter()
    stats["raw_docs"] = raw_docs_count
    stats["blank_docs_dropped"] = blank_docs
    stats["duplicate_docs_dropped"] = dup_docs

    dev_pool_docs = []  # (rank, rid, packed, whole_doc, had_rejection)
    val_pool_docs = []  # (rank, rid, packed, had_rejection)
    train_ratios_gt25 = []
    train_ratios_le25 = []

    def _doc_batch_iter(batch_size=2000):
        seen_pass2 = set()
        buf = []
        with dataset_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                rid = row["ID"]
                fr_raw = row["Franco"] or ""
                eg_raw = row["Egyptian"] or ""
                fr_norm = normalize_text(fr_raw)
                eg_norm = normalize_text(eg_raw)
                if not fr_norm or not eg_norm:
                    continue
                d_key = hashlib.blake2b(fr_norm.lower().encode("utf-8"), digest_size=12).digest()
                if d_key in seen_pass2:
                    continue
                seen_pass2.add(d_key)
                if rid in dev_candidate_set:
                    tag = "dev_cand"
                elif rid in val_candidate_rank and val_candidate_rank[rid] < max(dev_doc_count * 4, 200) + max(val_target_segments, 4000):
                    tag = "val_cand"
                else:
                    tag = "train"
                buf.append((rid, tag, fr_raw, eg_raw))
                if len(buf) >= batch_size:
                    yield (buf, pack_max_chars, min_chars)
                    buf = []
        if buf:
            yield (buf, pack_max_chars, min_chars)

    with TemporaryDirectory(dir=output_dir) as staging_dir:
        staging = Path(staging_dir)
        bucket_paths = [staging / f"bucket_{i}.jsonl" for i in range(num_shuffle_buckets)]
        bucket_streams = [p.open("w", encoding="utf-8", newline="\n") for p in bucket_paths]
        train_doc_ids = set()

        def _write_train_doc(rid, packed_segs):
            train_doc_ids.add(rid)
            for part_idx, (fr, eg) in enumerate(packed_segs, 1):
                r = len(eg) / max(1, len(fr))
                if len(fr) > 25:
                    train_ratios_gt25.append(r)
                else:
                    train_ratios_le25.append(r)
                b_dig = hashlib.sha256(f"{seed}\0{rid}\0{part_idx}".encode("utf-8")).digest()
                b_idx = int.from_bytes(b_dig[:4], "big") % num_shuffle_buckets
                rec = {"ID": rid, "part": part_idx, "Franco": fr, "Egyptian": eg}
                bucket_streams[b_idx].write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                stats["train_pre_filter_segments"] += 1

        try:
            if workers > 1 and raw_docs_count > 500:
                with ProcessPoolExecutor(max_workers=workers) as ex:
                    done_b = 0
                    for batch_res, b_stats in ex.map(_process_doc_batch, _doc_batch_iter(2000), chunksize=1):
                        stats.update(b_stats)
                        for rid, tag, packed, whole_doc, had_rej in batch_res:
                            if tag == "dev_cand":
                                dev_pool_docs.append((val_candidate_rank[rid], rid, packed, whole_doc, had_rej))
                            elif tag == "val_cand":
                                val_pool_docs.append((val_candidate_rank[rid], rid, packed, had_rej))
                            else:
                                _write_train_doc(rid, packed)
                        done_b += 1
                        if done_b % 50 == 0:
                            print(f"  cleaned ~{done_b*2000:,} docs in {time.perf_counter()-t0:.1f}s...", flush=True)
            else:
                for batch_args in _doc_batch_iter(2000):
                    batch_res, b_stats = _process_doc_batch(batch_args)
                    stats.update(b_stats)
                    for rid, tag, packed, whole_doc, had_rej in batch_res:
                        if tag == "dev_cand":
                            dev_pool_docs.append((val_candidate_rank[rid], rid, packed, whole_doc, had_rej))
                        elif tag == "val_cand":
                            val_pool_docs.append((val_candidate_rank[rid], rid, packed, had_rej))
                        else:
                            _write_train_doc(rid, packed)

            # Finalize strictly disjoint doc sets:
            # 1) Dev docs = first `dev_doc_count` valid whole docs from dev_pool_docs (allowing docs
            #    that had rejected segments dropped cleanly from both sides).
            dev_pool_docs.sort(key=lambda x: x[0])
            chosen_dev_docs = []
            chosen_dev_segs = []
            dev_doc_ids = set()
            dev_docs_with_rejections = 0
            last_dev_rank = -1
            post_dev_for_val = []

            for rank, rid, packed, whole_doc, had_rej in dev_pool_docs:
                if len(chosen_dev_docs) < dev_doc_count:
                    if whole_doc is not None:
                        chosen_dev_docs.append(whole_doc)
                        dev_doc_ids.add(rid)
                        if had_rej:
                            dev_docs_with_rejections += 1
                        last_dev_rank = rank
                        for part_idx, (fr, eg) in enumerate(packed, 1):
                            chosen_dev_segs.append({"ID": rid, "part": part_idx, "Franco": fr, "Egyptian": eg})
                    else:
                        # Skipped prior to finishing dev selection: send to train so val stays unbiased.
                        _write_train_doc(rid, packed)
                else:
                    # Strictly ranked after dev selection (rank > last_dev_rank): unbiased for val.
                    post_dev_for_val.append((rank, rid, packed, had_rej))

            # 2) Val docs = sample uniformly from dev-fold docs ranked strictly after dev selection,
            #    whether or not they had rejections; remaining docs go to ~99% train!
            val_candidates_all = sorted(post_dev_for_val + val_pool_docs, key=lambda x: x[0])
            chosen_val_segs = []
            val_doc_ids = set()
            val_docs_with_rejections = 0
            for rank, rid, packed, had_rej in val_candidates_all:
                if len(chosen_val_segs) < val_target_segments:
                    val_doc_ids.add(rid)
                    if had_rej:
                        val_docs_with_rejections += 1
                    for part_idx, (fr, eg) in enumerate(packed, 1):
                        chosen_val_segs.append({"ID": rid, "part": part_idx, "Franco": fr, "Egyptian": eg})
                else:
                    _write_train_doc(rid, packed)
        finally:
            for s in bucket_streams:
                s.close()

        # Verify zero doc-ID overlap across train, val, dev!
        assert not (train_doc_ids & val_doc_ids), "Doc ID leakage between train and val!"
        assert not (train_doc_ids & dev_doc_ids), "Doc ID leakage between train and dev!"
        assert not (val_doc_ids & dev_doc_ids), "Doc ID leakage between val and dev!"

        # Compute 0.5th-99.5th percentile length-ratio bounds STRICTLY from training segments only!
        min_r_gt25, max_r_gt25 = compute_length_ratio_bounds(train_ratios_gt25, low_pct=low_pct, high_pct=high_pct)
        min_r_le25, max_r_le25 = (
            compute_length_ratio_bounds(train_ratios_le25, low_pct=low_pct, high_pct=high_pct)
            if train_ratios_le25
            else (0.40, 2.00)
        )
        del train_ratios_gt25, train_ratios_le25
        gc.collect()

        # Write dev_docs.jsonl, dev_segments.jsonl, and val.jsonl (no confusing test.jsonl alias).
        dev_docs_path = output_dir / "dev_docs.jsonl"
        dev_segs_path = output_dir / "dev_segments.jsonl"
        stale_test_alias = output_dir / "test.jsonl"
        if stale_test_alias.exists():
            stale_test_alias.unlink()
        val_path = output_dir / "val.jsonl"
        train_path = output_dir / "train.jsonl"

        heldout_digests = set()
        with dev_docs_path.open("w", encoding="utf-8", newline="\n") as f:
            for doc in chosen_dev_docs:
                heldout_digests.add(_text_digest(doc["Franco"]))
                heldout_digests.add(_text_digest(doc["Franco_single_line"]))
                f.write(json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n")

        dev_seg_digests = set()
        with dev_segs_path.open("w", encoding="utf-8", newline="\n") as f_dev:
            for rec in chosen_dev_segs:
                d = _text_digest(rec["Franco"])
                heldout_digests.add(d)
                dev_seg_digests.add(d)
                f_dev.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")

        # Ensure val has zero text overlap with dev_segments too
        val_kept = []
        val_digests = set()
        for rec in chosen_val_segs:
            d = _text_digest(rec["Franco"])
            if d in dev_seg_digests:
                stats["val_dropped_dev_text_overlap"] += 1
                continue
            val_digests.add(d)
            heldout_digests.add(d)
            val_kept.append(rec)

        with val_path.open("w", encoding="utf-8", newline="\n") as f:
            for rec in val_kept:
                f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")

        # Pass 3: Filter train buckets by train-computed percentile ratio bounds + zero heldout text overlap, then shuffle!
        train_tmp = output_dir / "train.tmp"
        train_final_count = 0
        train_inline_dash = 0
        train_len_sum = 0
        with train_tmp.open("w", encoding="utf-8", newline="\n") as out_f:
            for b_idx, b_path in enumerate(bucket_paths):
                kept = []
                with b_path.open("r", encoding="utf-8") as bf:
                    for line in bf:
                        rec = json.loads(line)
                        fr, eg = rec["Franco"], rec["Egyptian"]
                        ratio = len(eg) / max(1, len(fr))
                        if len(fr) > 25:
                            if not (min_r_gt25 <= ratio <= max_r_gt25):
                                stats["train_dropped_percentile_ratio_gt25"] += 1
                                continue
                        else:
                            if not (min_r_le25 <= ratio <= max_r_le25):
                                stats["train_dropped_percentile_ratio_le25"] += 1
                                continue
                        if _text_digest(fr) in heldout_digests:
                            stats["train_dropped_heldout_text_overlap"] += 1
                            continue
                        kept.append(line)
                        train_len_sum += len(fr)
                        if " - " in fr:
                            train_inline_dash += 1
                random.Random(seed + 100 + b_idx).shuffle(kept)
                out_f.writelines(kept)
                train_final_count += len(kept)
                del kept
                b_path.unlink()
        train_tmp.replace(train_path)

    # Final strict disjoint verification across train, val, dev_segments
    from src.train import verify_splits_disjoint
    disjoint = verify_splits_disjoint(train_path, val_path, dev_segs_path)

    # Optional format-only length distribution comparison against test.csv (never reads content into splits)
    dev_doc_length_stats = _length_distribution([len(d["Franco"]) for d in chosen_dev_docs])
    test_csv_length_stats = None
    if test_csv_path is not None and Path(test_csv_path).exists():
        test_lengths = []
        with Path(test_csv_path).open("r", encoding="utf-8-sig", newline="") as tf:
            for row in csv.DictReader(tf):
                test_lengths.append(len(row.get("Franco", "") or ""))
        test_csv_length_stats = _length_distribution(test_lengths)

    report = {
        "seed": seed,
        "pack_max_chars": pack_max_chars,
        "min_chars": min_chars,
        "preserve_raw_case_in_franco": True,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "percentile_bounds_train_only": {
            "low_pct": low_pct,
            "high_pct": high_pct,
            "gt25": [min_r_gt25, max_r_gt25],
            "le25": [min_r_le25, max_r_le25],
        },
        "doc_counts": {
            "train_docs": len(train_doc_ids),
            "val_docs": len(val_doc_ids),
            "val_docs_with_rejections": val_docs_with_rejections,
            "val_docs_with_rejections_pct": round(100.0 * val_docs_with_rejections / max(1, len(val_doc_ids)), 2),
            "dev_docs": len(dev_doc_ids),
            "dev_docs_with_rejections": dev_docs_with_rejections,
            "dev_docs_with_rejections_pct": round(100.0 * dev_docs_with_rejections / max(1, len(dev_doc_ids)), 2),
            "train_doc_pct": round(100.0 * len(train_doc_ids) / max(1, len(train_doc_ids) + len(val_doc_ids) + len(dev_doc_ids)), 2),
        },
        "length_comparison_chars": {
            "dev_docs": dev_doc_length_stats,
            "test_csv": test_csv_length_stats,
        },
        "segment_counts": {
            "train": train_final_count,
            "val": len(val_kept),
            "dev_segments": len(chosen_dev_segs),
            "dev_whole_docs": len(chosen_dev_docs),
            "train_mean_chars": round(train_len_sum / max(1, train_final_count), 1),
            "train_inline_dash_count": train_inline_dash,
            "train_inline_dash_pct": round(100.0 * train_inline_dash / max(1, train_final_count), 2),
        },
        "stats": dict(stats),
        "verification": disjoint,
    }
    (output_dir / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Build clean document-ID v5 splits with packing and percentile ratio bounds.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset.csv"))
    parser.add_argument("--split-json", type=Path, default=Path("data/split.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits_v5"))
    parser.add_argument("--dev-docs", type=int, default=1000)
    parser.add_argument("--val-segments", type=int, default=10000)
    parser.add_argument("--pack-max-chars", type=int, default=260)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--test-csv", type=Path, default=Path("test.csv"))
    args = parser.parse_args()
    report = prepare_v5_splits(
        dataset_path=args.dataset,
        split_json_path=args.split_json,
        output_dir=args.output_dir,
        dev_doc_count=args.dev_docs,
        val_target_segments=args.val_segments,
        pack_max_chars=args.pack_max_chars,
        seed=args.seed,
        workers=args.workers,
        test_csv_path=args.test_csv,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

