"""Feature representations to compare using the shared development split."""

def integer_encode(tokens, vocab):
    """Return one vocabulary ID per token, using <unk> for unseen tokens."""
    return [vocab[token] if token in vocab else vocab["<unk>"] for token in tokens]


def one_hot_encode(tokens, vocab):
    """Return one vector per token, with a 1 at the token's vocabulary ID."""
    vectors = []
    for token_id in integer_encode(tokens, vocab):
        vector = [0] * len(vocab)
        vector[token_id] = 1
        vectors.append(vector)
    return vectors


def ngram_features(ngrams, ngram_vocab):
    """Return one vector marking which known n-grams occur in a word."""
    vector = [0] * len(ngram_vocab)
    for ngram in ngrams:
        if ngram in ngram_vocab:
            vector[ngram_vocab[ngram]] = 1
    return vector


# TODO: Try at least three representations, for example:
#   1. Character one-hot vectors.
#   2. Trainable character embeddings.
#   3. Trainable word embeddings.
# Fit representations on training data only; record comparisons in experiments/.
