"""Tokenization and vocabulary handling shared by the model experiments."""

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


def build_vocab(text, tokenizer):
    """Build a token-to-ID dictionary from a string or an iterable of training strings."""
    if isinstance(text, str):
        text = [text]

    # Reserve IDs for padding, unknown tokens, and sequence boundaries.
    vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}

    # Give each new token the next available ID.
    for example in text:
        for token in tokenizer(example):
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab


# Compare character-level and word-level tokenization with features.py.
# Build separate Franco/Egyptian vocabularies from training data only.
# Add padding, unknown, start, and end tokens; encode/decode token IDs.
# Handle sequence lengths and padding; save vocabularies with the model.
