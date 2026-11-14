# Egyptian FRANKO to Egyptian Arabic

Our course project converts Egyptian Franco text into Egyptian Arabic script while preserving the dialect. This is a skeleton only; the Python files contain TODOs.

```text
dataset.csv              # Course data: ID, Franco, Egyptian (provided separately)
data/                    # Shared train.csv and dev.csv, created later
src/
    data.py              # Load data and create the shared split
    preprocessing.py     # Clean paired text
    tokenization.py      # Vocabulary, encoding, and decoding
    features.py          # Feature representations to compare
    models/
        rnn.py           # RNN encoder-decoder
        transformer.py   # Transformer encoder-decoder
    train.py             # Training for both models
    evaluate.py          # CER, WER, and exact-match accuracy
    predict.py           # Sentence and batch prediction
demo.py                  # Simple sentence-in, sentence-out demo
experiments/             # Run settings, scores, and error analysis
saved_models/            # Weights and matching vocabularies/settings
```
