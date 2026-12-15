"""Load a saved recurrent checkpoint and transliterate Franco text into Arabic script."""

import argparse
import csv
import re
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from src.evaluate import evaluate_predictions
from src.models import model_from_config
from src.preprocessing import (
    normalize_arabic_target,
    normalize_franco_source,
    normalize_text,
    smart_lowercase_franco,
    strip_emojis,
)
from src.spans import SPAN_CHAR, load_keep_terms, mask_source_spans, restore_spans
from src.tokenization import PAD_ID, decode_ids, encode_text, get_tokenizer, invert_vocab
from src.train import align_char_ngram_ids, align_char_word_ids, extract_char_meta_ids


def _split_long_span(text, sep_pattern, max_chars):
    parts = [p for p in re.split(sep_pattern, text) if p]
    grouped, current = [], ""
    for part in parts:
        if len(part) > max_chars:
            if current:
                grouped.append(current)
                current = ""
            grouped.append(part)
        elif not current:
            current = part
        elif len(current) + 1 + len(part) <= max_chars:
            current = f"{current} {part}"
        else:
            grouped.append(current)
            current = part
    if current:
        grouped.append(current)
    return grouped


def split_into_chunks(line, max_chars=260):
    """Split long paragraphs on sentence/dialogue-turn (' - '), clause, then word boundaries."""
    line = normalize_text(line)
    if not line:
        return []
    if len(line) <= max_chars:
        return [line]

    chunks = []
    # Split on sentence-ending punctuation OR inline dialogue turn boundaries (" - ") while keeping "- " attached.
    for sent_group in _split_long_span(line, r"(?<=[.!?؟])\s+|\s+(?=-\s)", max_chars):
        if len(sent_group) <= max_chars:
            chunks.append(sent_group)
            continue
        for clause_group in _split_long_span(sent_group, r"(?<=[,،;؛])\s+", max_chars):
            if len(clause_group) <= max_chars:
                chunks.append(clause_group)
                continue
            span = ""
            for word in clause_group.split():
                if len(word) > max_chars:
                    if span:
                        chunks.append(span)
                        span = ""
                    for i in range(0, len(word), max_chars):
                        chunks.append(word[i:i + max_chars])
                elif not span:
                    span = word
                elif len(span) + 1 + len(word) <= max_chars:
                    span = f"{span} {word}"
                else:
                    chunks.append(span)
                    span = word
            if span:
                chunks.append(span)
    return chunks


def _model_label(config):
    """Short architecture name for the interactive banner (RNN configs have no model_type, transformers no cell_type)."""
    return str(config.get("cell_type") or config.get("model_type") or "model").upper()


def load_model(path, device="cpu"):
    """Load a Seq2Seq checkpoint together with its source/target vocabularies."""
    saved = torch.load(path, map_location=device, weights_only=True)
    model = model_from_config(saved["config"]).to(device)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved["src_vocab"], saved["tgt_vocab"], saved["tokenizer_name"], saved


def _encode_chunk_tensors(chunks, src_vocab, tokenizer, tokenizer_name, src_word_vocab,
                          src_ngram_vocab=None, raw_cased_chunks=None, use_char_meta=False):
    sources = []
    word_sources = [] if src_word_vocab is not None else None
    ngram_sources = [] if src_ngram_vocab is not None else None
    meta_sources = [] if use_char_meta else None
    for idx, chunk in enumerate(chunks):
        ids = encode_text(chunk, src_vocab, tokenizer, add_bos=False, add_eos=True)
        sources.append(torch.tensor(ids, dtype=torch.long))
        if word_sources is not None:
            if tokenizer_name != "char":
                raise ValueError("src_word_vocab hybrid inference requires tokenizer_name='char'")
            word_ids = align_char_word_ids(chunk, src_word_vocab, add_eos=True)
            word_sources.append(torch.tensor(word_ids, dtype=torch.long))
        if ngram_sources is not None:
            if tokenizer_name != "char":
                raise ValueError("src_ngram_vocab inference requires tokenizer_name='char'")
            ngram_sources.append(torch.tensor(align_char_ngram_ids(chunk, src_ngram_vocab, add_eos=True), dtype=torch.long))
        if meta_sources is not None:
            if tokenizer_name != "char":
                raise ValueError("use_char_meta inference requires tokenizer_name='char'")
            raw_ch = raw_cased_chunks[idx] if (raw_cased_chunks is not None and len(raw_cased_chunks[idx]) == len(chunk)) else chunk
            meta_sources.append(torch.tensor(extract_char_meta_ids(raw_ch, add_eos=True), dtype=torch.long))
    lengths = torch.tensor([len(seq) for seq in sources], dtype=torch.long)
    source_ids = pad_sequence(sources, batch_first=True, padding_value=PAD_ID)
    source_word_ids = (
        pad_sequence(word_sources, batch_first=True, padding_value=PAD_ID)
        if word_sources is not None else None
    )
    source_ngram_ids = (
        pad_sequence(ngram_sources, batch_first=True, padding_value=PAD_ID)
        if ngram_sources is not None else None
    )
    source_meta_ids = (
        pad_sequence(meta_sources, batch_first=True, padding_value=PAD_ID)
        if meta_sources is not None else None
    )
    return source_ids, lengths, source_word_ids, source_ngram_ids, source_meta_ids


def _is_early_eos(masked_chunk, raw_decoded, hit_cap, min_chars=20, min_ratio=0.45):
    """Detect chunks that emit <eos> abnormally early relative to non-span source length."""
    if hit_cap:
        return False
    src_len = len(masked_chunk.replace(SPAN_CHAR, "").strip())
    if src_len == 0:
        return False
    dec_len = len(raw_decoded.replace(SPAN_CHAR, "").strip())
    if dec_len == 0:
        return True
    return src_len >= min_chars and (dec_len / src_len) < min_ratio


def postprocess_arabic_prediction(text, apply_q5_q6=True):
    """Apply Q5/Q6 target rules and collapse duplicate spaces while preserving newlines (Q4/Q9)."""
    if not text:
        return ""
    if apply_q5_q6:
        return normalize_arabic_target(text, preserve_newlines=True)
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "\n".join(re.sub(r"[ \t]{2,}", " ", line).strip() for line in lines)


def _decode_chunk_output(token_ids, masked_chunk, spans, itos, join_with, use_spans, hit_cap,
                         postprocess_q5_q6=True):
    raw_decoded = decode_ids(token_ids, itos, join_with=join_with)
    early_eos = _is_early_eos(masked_chunk, raw_decoded, hit_cap)
    # Apply Q5/Q6 rules BEFORE restoring protected spans so interactive English/code spans stay untouched.
    cleaned_decoded = postprocess_arabic_prediction(raw_decoded, apply_q5_q6=postprocess_q5_q6)
    if use_spans:
        restored, exact_count = restore_spans(cleaned_decoded, spans)
        span_mismatch = not exact_count
        restored = postprocess_arabic_prediction(restored, apply_q5_q6=False)
    else:
        restored, span_mismatch = cleaned_decoded, False
    raw_len = len(raw_decoded.replace(SPAN_CHAR, "").strip())
    return restored, early_eos, span_mismatch, raw_len


def _chunk_failure_rank(hit_cap, early_eos, span_mismatch, raw_len):
    errors = int(hit_cap) + int(early_eos) + int(span_mismatch)
    return (errors, int(hit_cap), int(early_eos), -raw_len)


def _generate_chunks(chunks, chunk_spans, model, src_vocab, tgt_vocab, tokenizer,
                     tokenizer_name, src_word_vocab, max_steps, beam_size,
                     length_penalty, no_repeat_ngram_size, use_spans,
                     postprocess_q5_q6=True, src_ngram_vocab=None,
                     raw_cased_chunks=None, use_char_meta=False):
    join_with = "" if tokenizer_name == "char" else " "
    itos = invert_vocab(tgt_vocab)
    device = next(model.parameters()).device

    source_ids, lengths, source_word_ids, source_ngram_ids, source_meta_ids = _encode_chunk_tensors(
        chunks, src_vocab, tokenizer, tokenizer_name, src_word_vocab,
        src_ngram_vocab=src_ngram_vocab, raw_cased_chunks=raw_cased_chunks, use_char_meta=use_char_meta,
    )
    source_ids = source_ids.to(device)
    if source_word_ids is not None:
        source_word_ids = source_word_ids.to(device)
    extra_kw = {}
    if source_ngram_ids is not None:
        extra_kw["source_ngram_ids"] = source_ngram_ids.to(device)
    if source_meta_ids is not None:
        extra_kw["source_meta_ids"] = source_meta_ids.to(device)

    generated, capped = model.generate(
        source_ids,
        lengths,
        source_word_ids=source_word_ids,
        max_steps=max_steps,
        beam_size=beam_size,
        length_penalty=length_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
        **extra_kw,
    )

    decoded_chunks = []
    hit_flags = [bool(flag) for flag in capped.cpu().tolist()]
    early_eos_flags = []
    span_mismatch_flags = []
    raw_lens = []
    for seq, chunk, sp, is_capped in zip(generated.cpu().tolist(), chunks, chunk_spans, hit_flags):
        text, early_eos, span_mismatch, raw_len = _decode_chunk_output(
            seq, chunk, sp, itos, join_with, use_spans, is_capped,
            postprocess_q5_q6=postprocess_q5_q6,
        )
        decoded_chunks.append(text)
        early_eos_flags.append(early_eos)
        span_mismatch_flags.append(span_mismatch)
        raw_lens.append(raw_len)

    # Retry only chunks where beam search hit early-EOS or dropped/duplicated a span.
    retry_indices = [
        idx for idx in range(len(chunks))
        if early_eos_flags[idx] or span_mismatch_flags[idx]
    ]
    if beam_size > 1 and retry_indices:
        fb_chunks = [chunks[idx] for idx in retry_indices]
        fb_raw_chunks = [raw_cased_chunks[idx] for idx in retry_indices] if raw_cased_chunks is not None else None
        fb_src, fb_len, fb_word, fb_ngram, fb_meta = _encode_chunk_tensors(
            fb_chunks, src_vocab, tokenizer, tokenizer_name, src_word_vocab,
            src_ngram_vocab=src_ngram_vocab, raw_cased_chunks=fb_raw_chunks, use_char_meta=use_char_meta,
        )
        fb_src = fb_src.to(device)
        if fb_word is not None:
            fb_word = fb_word.to(device)
        fb_extra = {}
        if fb_ngram is not None:
            fb_extra["source_ngram_ids"] = fb_ngram.to(device)
        if fb_meta is not None:
            fb_extra["source_meta_ids"] = fb_meta.to(device)
        fb_gen, fb_cap = model.generate(
            fb_src,
            fb_len,
            source_word_ids=fb_word,
            max_steps=max_steps,
            beam_size=1,
            no_repeat_ngram_size=no_repeat_ngram_size,
            **fb_extra,
        )
        for idx, seq, is_capped in zip(retry_indices, fb_gen.cpu().tolist(), fb_cap.cpu().tolist()):
            fb_cap_flag = bool(is_capped)
            fb_text, fb_eos, fb_span, fb_raw_len = _decode_chunk_output(
                seq, chunks[idx], chunk_spans[idx], itos, join_with, use_spans, fb_cap_flag,
                postprocess_q5_q6=postprocess_q5_q6,
            )
            orig_rank = _chunk_failure_rank(
                hit_flags[idx], early_eos_flags[idx], span_mismatch_flags[idx], raw_lens[idx]
            )
            fb_rank = _chunk_failure_rank(fb_cap_flag, fb_eos, fb_span, fb_raw_len)
            if fb_rank < orig_rank:
                decoded_chunks[idx] = fb_text
                hit_flags[idx] = fb_cap_flag
                early_eos_flags[idx] = fb_eos
                span_mismatch_flags[idx] = fb_span
                raw_lens[idx] = fb_raw_len

    return decoded_chunks, hit_flags, early_eos_flags, span_mismatch_flags


def _prepare_inference_line(line, normalize_franco=False, preserve_raw_case=False):
    cleaned = normalize_text(line)
    if not cleaned:
        return ""
    if normalize_franco:
        cleaned = normalize_franco_source(
            strip_emojis(cleaned), apply_smart_lowercase=not preserve_raw_case
        )
    return cleaned


def predict_text(text, model, src_vocab, tgt_vocab, tokenizer_name="char",
                 src_word_vocab=None, src_ngram_vocab=None, use_char_meta=False,
                 max_steps=None, chunk_chars=260,
                 use_spans=False, preserve_english=False, preserve_english_words=False,
                 extra_terms=None, beam_size=1, length_penalty=0.8,
                 no_repeat_ngram_size=18, normalize_franco=False,
                 apply_smart_lowercase=None, postprocess_q5_q6=True):
    """Transliterate a single- or multi-line Franco string while preserving exact newline structure (Q4/Q9)."""
    normalized_breaks = text.replace(r"\n", "\n").replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = [normalize_text(line) for line in normalized_breaks.split("\n")]
    if not any(raw_lines):
        raise ValueError("Enter non-empty Franco text")

    do_smart_lower = bool(normalize_franco) if apply_smart_lowercase is None else bool(apply_smart_lowercase)
    # Preserve raw casing pre-smart-lowercase when use_char_meta=True (1-to-1 length invariant).
    raw_cased_lines = [
        _prepare_inference_line(line, normalize_franco=normalize_franco, preserve_raw_case=True)
        for line in raw_lines
    ]
    prepared_lines = [
        smart_lowercase_franco(line) if do_smart_lower else line
        for line in raw_cased_lines
    ]
    if not any(prepared_lines):
        return {
            "text": "",
            "hit_decode_limit": False,
            "early_eos_detected": False,
            "span_mismatch": False,
        }

    line_chunk_specs = []
    for raw_cased_line, line in zip(raw_cased_lines, prepared_lines):
        if not line:
            line_chunk_specs.append(([], [], []))
            continue
        if use_spans:
            masked_line, line_spans = mask_source_spans(
                line,
                preserve_english=preserve_english,
                extra_terms=extra_terms,
                preserve_english_words=preserve_english_words,
            )
            masked_raw = masked_line
        else:
            masked_line, line_spans = line, []
            masked_raw = raw_cased_line

        chunks = split_into_chunks(masked_line, max_chars=chunk_chars)
        raw_chunks = split_into_chunks(masked_raw, max_chars=chunk_chars) if use_char_meta else chunks
        if len(raw_chunks) != len(chunks):
            raw_chunks = chunks
        chunk_spans = []
        span_offset = 0
        for chunk in chunks:
            n_spans = chunk.count(SPAN_CHAR) if use_spans else 0
            chunk_spans.append(line_spans[span_offset:span_offset + n_spans])
            span_offset += n_spans
        line_chunk_specs.append((chunks, raw_chunks, chunk_spans))

    tokenizer = get_tokenizer(tokenizer_name)
    flat_chunks = [c for chunks, _, _ in line_chunk_specs for c in chunks]
    flat_raw_chunks = [rc for _, rchunks, _ in line_chunk_specs for rc in rchunks] if use_char_meta else None
    flat_spans = [sp for _, _, spans_list in line_chunk_specs for sp in spans_list]
    decoded_chunks, hit_flags, early_eos_flags, span_mismatch_flags = _generate_chunks(
        flat_chunks,
        flat_spans,
        model,
        src_vocab,
        tgt_vocab,
        tokenizer,
        tokenizer_name,
        src_word_vocab,
        max_steps=max_steps,
        beam_size=beam_size,
        length_penalty=length_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
        use_spans=use_spans,
        postprocess_q5_q6=postprocess_q5_q6,
        src_ngram_vocab=src_ngram_vocab,
        raw_cased_chunks=flat_raw_chunks,
        use_char_meta=use_char_meta,
    )

    lines_out = []
    offset = 0
    for chunks, _, _ in line_chunk_specs:
        count = len(chunks)
        if count:
            joined = " ".join(c for c in decoded_chunks[offset:offset + count] if c)
            lines_out.append(re.sub(r"[ \t]{2,}", " ", joined).strip())
        else:
            lines_out.append("")
        offset += count

    return {
        "text": "\n".join(lines_out),
        "hit_decode_limit": any(hit_flags),
        "early_eos_detected": any(early_eos_flags),
        "span_mismatch": any(span_mismatch_flags),
    }


def predict_batch(texts, model, src_vocab, tgt_vocab, tokenizer_name="char",
                  src_word_vocab=None, src_ngram_vocab=None, use_char_meta=False,
                  max_steps=None, batch_size=64, chunk_chars=260,
                  use_spans=False, preserve_english=False, preserve_english_words=False,
                  extra_terms=None, beam_size=1, length_penalty=0.8,
                  no_repeat_ngram_size=18, normalize_franco=False,
                  apply_smart_lowercase=None, postprocess_q5_q6=True):
    """Transliterate a list of Franco strings efficiently."""
    if not texts:
        return []
    do_smart_lower = bool(normalize_franco) if apply_smart_lowercase is None else bool(apply_smart_lowercase)
    prepared_all = None
    raw_cased_all = None
    if not use_spans:
        raw_cased_all = [
            _prepare_inference_line(t, normalize_franco=normalize_franco, preserve_raw_case=True)
            for t in texts
        ]
        prepared_all = [
            smart_lowercase_franco(t) if do_smart_lower else t
            for t in raw_cased_all
        ]
    if use_spans or any(
        "\n" in raw or "\r" in raw or r"\n" in raw or not prep or len(prep) > chunk_chars
        for raw, prep in zip(texts, prepared_all)
    ):
        return [
            predict_text(
                t, model, src_vocab, tgt_vocab, tokenizer_name,
                src_word_vocab=src_word_vocab, src_ngram_vocab=src_ngram_vocab,
                use_char_meta=use_char_meta, max_steps=max_steps, chunk_chars=chunk_chars,
                use_spans=use_spans, preserve_english=preserve_english,
                preserve_english_words=preserve_english_words, extra_terms=extra_terms,
                beam_size=beam_size, length_penalty=length_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                normalize_franco=normalize_franco,
                apply_smart_lowercase=apply_smart_lowercase,
                postprocess_q5_q6=postprocess_q5_q6,
            )
            for t in texts
        ]

    tokenizer = get_tokenizer(tokenizer_name)
    results = []
    for start in range(0, len(prepared_all), batch_size):
        cleaned = prepared_all[start:start + batch_size]
        raw_slice = raw_cased_all[start:start + batch_size] if use_char_meta else None
        empty_spans = [[] for _ in cleaned]
        decoded_chunks, hit_flags, early_eos_flags, span_mismatch_flags = _generate_chunks(
            cleaned,
            empty_spans,
            model,
            src_vocab,
            tgt_vocab,
            tokenizer,
            tokenizer_name,
            src_word_vocab,
            max_steps=max_steps,
            beam_size=beam_size,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            use_spans=False,
            postprocess_q5_q6=postprocess_q5_q6,
            src_ngram_vocab=src_ngram_vocab,
            raw_cased_chunks=raw_slice,
            use_char_meta=use_char_meta,
        )
        for text, is_capped, early_eos, span_mismatch in zip(
            decoded_chunks, hit_flags, early_eos_flags, span_mismatch_flags
        ):
            results.append({
                "text": text,
                "hit_decode_limit": is_capped,
                "early_eos_detected": early_eos,
                "span_mismatch": span_mismatch,
            })
    return results


def append_prediction_csv(output_path, franco, predicted, hit_limit, checkpoint):
    """Append a single Franco-to-Arabic prediction row to a CSV file (adding BOM/header if new)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not output_path.exists() or output_path.stat().st_size == 0
    mode = "w" if is_new else "a"
    encoding = "utf-8-sig" if is_new else "utf-8"
    fieldnames = ["Franco", "Predicted_Egyptian", "Hit_Limit", "Checkpoint"]
    with output_path.open(mode, encoding=encoding, newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        if is_new:
            writer.writeheader()
        writer.writerow({
            "Franco": franco,
            "Predicted_Egyptian": predicted,
            "Hit_Limit": hit_limit,
            "Checkpoint": str(checkpoint),
        })


def main():
    parser = argparse.ArgumentParser(description="Test a saved Franco-to-Arabic model checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to saved .pt checkpoint")
    parser.add_argument("--text", type=str, help="Single Franco sentence to transliterate")
    parser.add_argument("--csv", type=Path, help="CSV file with ID, Franco (and optional Egyptian) columns")
    parser.add_argument("--output", type=Path, help="Optional CSV path to write or append predictions")
    parser.add_argument("--chunk-chars", type=int, default=260)
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument("--length-penalty", type=float, default=0.8)
    parser.add_argument("--no-repeat-ngram", type=int, default=18)
    parser.add_argument("--preserve-english", action="store_true",
                        help="Interactive demo mode: also protect CLI flags, snake_case, kebab-case packages, ALL-CAPS, and CamelCase terms")
    parser.add_argument("--preserve-english-words", action="store_true",
                        help="Interactive demo mode: also protect code-switched English words and phrases using the collision-filtered lexicon")
    parser.add_argument("--keep-terms", type=str, default=None,
                        help="Optional comma-separated terms to keep exact (e.g. 'Java,Python,Docker')")
    parser.add_argument("--keep-terms-file", type=Path, default=None,
                        help="Optional newline-separated wordlist to keep exact (Franco collisions filtered)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, src_vocab, tgt_vocab, tok_name, saved = load_model(args.checkpoint, args.device)
    src_word_vocab = saved.get("src_word_vocab")
    src_ngram_vocab = saved.get("src_ngram_vocab")
    use_char_meta = saved.get("use_char_meta", False)
    use_spans = saved.get("use_spans", False)
    normalize_franco = saved.get("normalize_franco", False)
    apply_smart_lowercase = saved.get("apply_smart_lowercase", normalize_franco)
    extra_terms = load_keep_terms(
        keep_terms=args.keep_terms,
        keep_terms_file=args.keep_terms_file,
        base_terms=saved.get("passthrough_terms") if use_spans else None,
    )

    if args.text is not None:
        result = predict_text(
            args.text, model, src_vocab, tgt_vocab, tok_name,
            src_word_vocab=src_word_vocab, src_ngram_vocab=src_ngram_vocab,
            use_char_meta=use_char_meta, chunk_chars=args.chunk_chars,
            use_spans=use_spans, preserve_english=args.preserve_english,
            preserve_english_words=args.preserve_english_words,
            extra_terms=extra_terms, beam_size=args.beam_size,
            length_penalty=args.length_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram,
            normalize_franco=normalize_franco,
            apply_smart_lowercase=apply_smart_lowercase,
        )
        print("Franco :", args.text)
        print("Arabic :", result["text"])
        print("Hit cap:", result["hit_decode_limit"])
        if result["early_eos_detected"] or result["span_mismatch"]:
            print(
                f"Warning: early_eos={result['early_eos_detected']}, "
                f"span_mismatch={result['span_mismatch']}"
            )
        if args.output is not None:
            append_prediction_csv(
                args.output, args.text, result["text"], result["hit_decode_limit"], args.checkpoint
            )
            print("Saved  :", args.output)
        return

    if args.csv is not None:
        with args.csv.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        preds = predict_batch(
            [row["Franco"] for row in rows], model, src_vocab, tgt_vocab, tok_name,
            src_word_vocab=src_word_vocab, src_ngram_vocab=src_ngram_vocab,
            use_char_meta=use_char_meta, chunk_chars=args.chunk_chars,
            use_spans=use_spans, preserve_english=args.preserve_english,
            preserve_english_words=args.preserve_english_words,
            extra_terms=extra_terms, beam_size=args.beam_size,
            length_penalty=args.length_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram,
            normalize_franco=normalize_franco,
            apply_smart_lowercase=apply_smart_lowercase,
        )
        for row, pred in zip(rows, preds):
            print(
                f"=== ID {row.get('ID', '?')} (hit_limit={pred['hit_decode_limit']}, "
                f"early_eos={pred['early_eos_detected']}, span_mismatch={pred['span_mismatch']}) ==="
            )
            print("Predicted Egyptian:\n", pred["text"])
            if row.get("Egyptian"):
                ref = normalize_text(row["Egyptian"])
                metrics = evaluate_predictions([normalize_text(pred["text"])], [ref])
                print(f"Row metrics -> CER={metrics['cer']:.4f}, WER={metrics['wer']:.4f}")

        if args.output is not None and rows:
            fieldnames = list(rows[0].keys()) + ["Predicted_Egyptian"]
            with args.output.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                for row, pred in zip(rows, preds):
                    writer.writerow({**row, "Predicted_Egyptian": pred["text"]})
            print(f"Saved predictions to {args.output}")
        return

    print(
        f"Loaded {args.checkpoint} ({_model_label(saved['config'])}, tok={tok_name}, "
        f"spans={use_spans}, norm_franco={normalize_franco}, beam={args.beam_size}, "
        f"lp={args.length_penalty}) on {args.device}."
    )
    if args.output is not None:
        print(f"Appending each prediction to {args.output}.")
    print("Enter Franco text (or 'quit' / 'exit' to stop):")
    while True:
        try:
            line = input("Franco> ").strip()
        except EOFError:
            break
        if not line or line.lower() in ("quit", "exit"):
            if line.lower() in ("quit", "exit"):
                break
            continue
        result = predict_text(
            line, model, src_vocab, tgt_vocab, tok_name,
            src_word_vocab=src_word_vocab, src_ngram_vocab=src_ngram_vocab,
            use_char_meta=use_char_meta, chunk_chars=args.chunk_chars,
            use_spans=use_spans, preserve_english=args.preserve_english,
            preserve_english_words=args.preserve_english_words,
            extra_terms=extra_terms, beam_size=args.beam_size,
            length_penalty=args.length_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram,
            normalize_franco=normalize_franco,
            apply_smart_lowercase=apply_smart_lowercase,
        )
        print("Arabic>", result["text"])
        if result["early_eos_detected"] or result["span_mismatch"]:
            print(
                f"Warning> early_eos={result['early_eos_detected']}, "
                f"span_mismatch={result['span_mismatch']}"
            )
        if args.output is not None:
            append_prediction_csv(
                args.output, line, result["text"], result["hit_decode_limit"], args.checkpoint
            )


if __name__ == "__main__":
    main()
