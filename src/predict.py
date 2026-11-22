"""Load a saved recurrent checkpoint and transliterate Franco text into Arabic script."""

import argparse
import csv
import re
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from src.evaluate import evaluate_predictions
from src.models.rnn import Seq2Seq
from src.preprocessing import normalize_text
from src.tokenization import PAD_ID, decode_ids, encode_text, get_tokenizer, invert_vocab
from src.train import align_char_word_ids


def split_into_chunks(line, max_chars=220):
    """Split long paragraphs on sentence boundaries (or word boundaries) to match training lengths."""
    line = normalize_text(line)
    if not line:
        return []
    if len(line) <= max_chars:
        return [line]

    chunks = []
    current = ""
    for sentence in re.split(r"(?<=[.!?؟])\s+", line):
        if not sentence:
            continue
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            # Fall back to word boundaries if a single sentence exceeds max_chars.
            span = ""
            for word in sentence.split():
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
        elif not current:
            current = sentence
        elif len(current) + 1 + len(sentence) <= max_chars:
            current = f"{current} {sentence}"
        else:
            chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)
    return chunks


def load_model(path, device="cpu"):
    """Load a Seq2Seq checkpoint together with its source/target vocabularies."""
    saved = torch.load(path, map_location=device, weights_only=True)
    model = Seq2Seq(**saved["config"]).to(device)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved["src_vocab"], saved["tgt_vocab"], saved["tokenizer_name"], saved


def _encode_chunk_tensors(chunks, src_vocab, tokenizer, tokenizer_name, src_word_vocab):
    sources = []
    word_sources = [] if src_word_vocab is not None else None
    for chunk in chunks:
        ids = encode_text(chunk, src_vocab, tokenizer, add_bos=False, add_eos=True)
        sources.append(torch.tensor(ids, dtype=torch.long))
        if word_sources is not None:
            if tokenizer_name != "char":
                raise ValueError("src_word_vocab hybrid inference requires tokenizer_name='char'")
            word_ids = align_char_word_ids(chunk, src_word_vocab, add_eos=True)
            word_sources.append(torch.tensor(word_ids, dtype=torch.long))
    lengths = torch.tensor([len(seq) for seq in sources], dtype=torch.long)
    source_ids = pad_sequence(sources, batch_first=True, padding_value=PAD_ID)
    source_word_ids = (
        pad_sequence(word_sources, batch_first=True, padding_value=PAD_ID)
        if word_sources is not None else None
    )
    return source_ids, lengths, source_word_ids


def predict_text(text, model, src_vocab, tgt_vocab, tokenizer_name="char",
                 src_word_vocab=None, max_steps=None, chunk_chars=220):
    """Transliterate a single- or multi-line Franco string using Franco input only."""
    raw_lines = text.replace(r"\n", "\n").splitlines()
    line_chunks = [split_into_chunks(line, max_chars=chunk_chars) for line in raw_lines]
    line_chunks = [chunks for chunks in line_chunks if chunks]
    if not line_chunks:
        raise ValueError("Enter non-empty Franco text")

    tokenizer = get_tokenizer(tokenizer_name)
    join_with = "" if tokenizer_name == "char" else " "
    itos = invert_vocab(tgt_vocab)
    device = next(model.parameters()).device

    flat_chunks = [chunk for chunks in line_chunks for chunk in chunks]
    source_ids, lengths, source_word_ids = _encode_chunk_tensors(
        flat_chunks, src_vocab, tokenizer, tokenizer_name, src_word_vocab
    )
    source_ids = source_ids.to(device)
    if source_word_ids is not None:
        source_word_ids = source_word_ids.to(device)

    generated, capped = model.generate(
        source_ids, lengths, source_word_ids=source_word_ids, max_steps=max_steps
    )
    decoded_chunks = [
        decode_ids(seq, itos, join_with=join_with)
        for seq in generated.cpu().tolist()
    ]
    hit_flags = capped.cpu().tolist()

    lines_out = []
    offset = 0
    for chunks in line_chunks:
        count = len(chunks)
        lines_out.append(" ".join(decoded_chunks[offset:offset + count]))
        offset += count

    return {"text": "\n".join(lines_out), "hit_decode_limit": any(hit_flags)}


def predict_batch(texts, model, src_vocab, tgt_vocab, tokenizer_name="char",
                  src_word_vocab=None, max_steps=None, batch_size=64, chunk_chars=220):
    """Transliterate a list of Franco strings efficiently."""
    if not texts:
        return []
    if any("\n" in t or r"\n" in t or len(normalize_text(t)) > chunk_chars for t in texts):
        return [
            predict_text(
                t, model, src_vocab, tgt_vocab, tokenizer_name,
                src_word_vocab=src_word_vocab, max_steps=max_steps, chunk_chars=chunk_chars,
            )
            for t in texts
        ]

    tokenizer = get_tokenizer(tokenizer_name)
    join_with = "" if tokenizer_name == "char" else " "
    itos = invert_vocab(tgt_vocab)
    device = next(model.parameters()).device

    results = []
    for start in range(0, len(texts), batch_size):
        cleaned = [normalize_text(t) for t in texts[start:start + batch_size]]
        if any(not t for t in cleaned):
            raise ValueError("All inputs to predict_batch must be non-empty")
        source_ids, lengths, source_word_ids = _encode_chunk_tensors(
            cleaned, src_vocab, tokenizer, tokenizer_name, src_word_vocab
        )
        source_ids = source_ids.to(device)
        if source_word_ids is not None:
            source_word_ids = source_word_ids.to(device)
        generated, capped = model.generate(
            source_ids, lengths, source_word_ids=source_word_ids, max_steps=max_steps
        )
        for token_ids, is_capped in zip(generated.cpu().tolist(), capped.cpu().tolist()):
            results.append({
                "text": decode_ids(token_ids, itos, join_with=join_with),
                "hit_decode_limit": bool(is_capped),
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
    parser.add_argument("--chunk-chars", type=int, default=220)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, src_vocab, tgt_vocab, tok_name, saved = load_model(args.checkpoint, args.device)
    src_word_vocab = saved.get("src_word_vocab")

    if args.text is not None:
        result = predict_text(
            args.text, model, src_vocab, tgt_vocab, tok_name,
            src_word_vocab=src_word_vocab, chunk_chars=args.chunk_chars,
        )
        print("Franco :", args.text)
        print("Arabic :", result["text"])
        print("Hit cap:", result["hit_decode_limit"])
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
            src_word_vocab=src_word_vocab, chunk_chars=args.chunk_chars,
        )
        for row, pred in zip(rows, preds):
            print(f"=== ID {row.get('ID', '?')} (hit_limit={pred['hit_decode_limit']}) ===")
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

    print(f"Loaded {args.checkpoint} ({saved['config']['cell_type'].upper()}, tok={tok_name}) on {args.device}.")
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
            src_word_vocab=src_word_vocab, chunk_chars=args.chunk_chars,
        )
        print("Arabic>", result["text"])
        if args.output is not None:
            append_prediction_csv(
                args.output, line, result["text"], result["hit_decode_limit"], args.checkpoint
            )


if __name__ == "__main__":
    main()
