"""Tokenization and vocabulary handling shared by the model experiments."""

import unicodedata
from collections import Counter

from src.features import integer_encode

PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN = "<pad>", "<unk>", "<bos>", "<eos>"
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3
SPECIAL_TOKENS = (PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN)

# Core printable ASCII, 36 standard Arabic letters + Egyptian/borrowed letters,
# Arabic-Indic digits, Arabic punctuation, Tatweel, and core Tashkeel.
CORE_CHAR_SEEDS = tuple(dict.fromkeys(
    [chr(cp) for cp in range(0x20, 0x7F)]
    + list("ابتثجحخدذرزسشصضطظعغفقكلمنهويءأإآؤئىة")
    + list("ڤچپگ")
    + list("٠١٢٣٤٥٦٧٨٩")
    + list("٪،؛؟«»…ـ\u064B\u064C\u064D\u064E\u064F\u0650\u0651\u0652")
))


def is_valid_vocab_char(ch):
    """Reject control, format, surrogate, private-use, and unassigned codepoints."""
    return len(ch) == 1 and unicodedata.category(ch)[0] != "C"


def char_tokenize(text):
    """Split text into characters, including spaces and newlines."""
    return list(text)


def word_tokenize(text):
    """Split text into words at whitespace."""
    return text.split()


def ngram_tokenize(text, n):
    """Return overlapping groups of n characters within each word."""
    if n < 1:
        raise ValueError("n must be at least 1")

    tokens = []
    for word in word_tokenize(text):
        for start in range(len(word) - n + 1):
            tokens.append(word[start:start + n])
    return tokens


def build_vocab(text, tokenizer, min_freq=1, max_size=None):
    """Build a token-to-ID dictionary from a string or an iterable of training strings."""
    if isinstance(text, str):
        text = [text]
    if min_freq < 1:
        raise ValueError("min_freq must be at least 1")
    if max_size is not None and max_size < len(SPECIAL_TOKENS):
        raise ValueError(f"max_size must be at least {len(SPECIAL_TOKENS)}")

    # Reserve IDs for padding, unknown tokens, and sequence boundaries.
    vocab = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID, BOS_TOKEN: BOS_ID, EOS_TOKEN: EOS_ID}

    if min_freq == 1 and max_size is None:
        # Give each new token the next available ID.
        for example in text:
            for token in tokenizer(example):
                if token not in vocab:
                    vocab[token] = len(vocab)
        return vocab

    counts = Counter()
    for example in text:
        counts.update(tokenizer(example))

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


def get_tokenizer(name):
    """Return the tokenization function matching a saved experiment name."""
    tokenizers = {"char": char_tokenize, "word": word_tokenize}
    if name not in tokenizers:
        raise ValueError(f"Unsupported tokenizer name: {name!r}")
    return tokenizers[name]


def encode_text(text, vocab, tokenizer, add_bos=False, add_eos=False):
    """Tokenize text, convert tokens to IDs, and optionally add boundary tokens."""
    if isinstance(tokenizer, str):
        tokenizer = get_tokenizer(tokenizer)
    ids = integer_encode(tokenizer(text), vocab)
    if add_bos:
        ids = [BOS_ID, *ids]
    if add_eos:
        ids = [*ids, EOS_ID]
    return ids


def invert_vocab(vocab):
    """Return an ID-to-token lookup dictionary."""
    return {idx: token for token, idx in vocab.items()}


def decode_ids(ids, vocab_or_itos, join_with=""):
    """Decode token IDs back into text, stopping at <eos> and skipping padding/<bos>."""
    itos = vocab_or_itos if 0 in vocab_or_itos else invert_vocab(vocab_or_itos)
    tokens = []
    for raw_id in ids:
        idx = int(raw_id)
        if idx == EOS_ID:
            break
        if idx in (PAD_ID, BOS_ID):
            continue
        tokens.append(itos.get(idx, UNK_TOKEN))
    return join_with.join(tokens)
