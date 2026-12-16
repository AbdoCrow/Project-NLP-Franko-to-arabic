"""Demo: type an Egyptian Arabizi (Franco) sentence and see its Egyptian Arabic-script output.

Examples (from the project root):
    python demo.py --text "ana 3ayza aroo7 el gam3a"
    python demo.py                        # interactive: type sentences, 'quit' to exit
    python demo.py --checkpoint saved_models/transformer_v4_hybrid.pt --beam-size 4
"""

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import _generate_chunks, load_model  # noqa: E402
from src.submit import join_row, source_chunks  # noqa: E402
from src.tokenization import get_tokenizer  # noqa: E402

_CANDIDATES = (
    ROOT / "saved_models" / "transformer_v4_hybrid.pt",
    ROOT.parent / "final_model" / "transformer_v4_hybrid.pt",  # layout of the deliverables folder
)
DEFAULT_CHECKPOINT = next((p for p in _CANDIDATES if p.exists()), _CANDIDATES[0])
EXAMPLES = (
    "ana 3ayza aroo7 el gam3a",
    "enta 3amel eh?",
    "ana mesh fahma el mawdoo3",
    "momken tes3edny?",
)


class Transliterator:
    def __init__(self, checkpoint, device, beam_size=1, chunk_chars=180):
        self.model, self.src_vocab, self.tgt_vocab, self.tok_name, saved = load_model(checkpoint, device)
        if saved.get("use_spans"):
            raise ValueError("This demo supports checkpoints trained without spans only")
        self.word_vocab = saved.get("src_word_vocab")
        self.tokenizer = get_tokenizer(self.tok_name)
        self.beam_size = beam_size
        self.chunk_chars = chunk_chars

    def __call__(self, text):
        lines = source_chunks(text, self.chunk_chars)
        chunks = list(dict.fromkeys(c for line in lines for c in line))
        if not chunks:
            return ""
        with torch.inference_mode():
            outputs, _, _, _ = _generate_chunks(
                chunks, [[] for _ in chunks], self.model, self.src_vocab, self.tgt_vocab,
                self.tokenizer, self.tok_name, self.word_vocab, max_steps=None,
                beam_size=self.beam_size, length_penalty=0.8,
                no_repeat_ngram_size=18 if self.beam_size > 1 else 0, use_spans=False,
            )
        done = {chunk: (out,) for chunk, out in zip(chunks, outputs)}
        return join_row(lines, done)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--text", help="Franco sentence to transliterate (omit for interactive mode)")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--beam-size", type=int, default=1, help="1 = greedy (as in the submission)")
    parser.add_argument("--chunk-chars", type=int, default=180)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if not args.checkpoint.exists():
        sys.exit(f"Checkpoint not found: {args.checkpoint}\nDownload the final model and pass --checkpoint.")
    started = time.perf_counter()
    model = Transliterator(args.checkpoint, args.device, args.beam_size, args.chunk_chars)
    print(f"Loaded {args.checkpoint.name} on {args.device} in {time.perf_counter() - started:.1f}s\n")

    if args.text is not None:
        print("Franco :", args.text)
        print("Arabic :", model(args.text))
        return

    print("Type an Arabizi sentence (empty line for examples, 'quit' to exit).")
    while True:
        try:
            text = input("\nFranco> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in {"quit", "exit", "q"}:
            break
        for sentence in (text,) if text else EXAMPLES:
            if not text:
                print(f"Franco : {sentence}")
            print("Arabic :", model(sentence))


if __name__ == "__main__":
    main()
