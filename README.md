# Egyptian Franco-to-Arabic Transliteration

Course project converting Egyptian Arabizi (Franco-Arabic) text into Egyptian Arabic script without external datasets or pretrained models.

```text
dataset.csv                              # Course data: ID, Franco, Egyptian (provided separately)
data/
    split.json                           # Deterministic 90/10 parent-row split
    train.csv, dev.csv                   # Normalized full-row splits
    train.examples.jsonl.gz              # Team line-aligned training segments
    dev.examples.jsonl.gz                # Team line-aligned held-out segments
    preprocessing_report.json            # Corpus & cleaning statistics
    splits/                              # Disjoint 100K/2K/2K splits + split_report.json
    splits_full/                         # Full-dataset disjoint splits (~1.95M/220K/246K)
src/
    data.py                              # Load dataset and export shared splits/examples
    examples.py                          # Line-aligned pair extraction & JSONL streaming
    preprocessing.py                     # Minimal NFC + whitespace normalization (preserves numerals/case)
    tokenization.py                      # Char, word, n-gram tokenizers, vocab builder, encode/decode
    features.py                          # Integer encoding, one-hot vectors, n-gram features
    models/
        rnn.py                           # Bi-RNN/GRU/LSTM encoder + Luong input-feeding attention decoder
        transformer.py                   # Transformer encoder-decoder (TODO)
    train.py                             # Shared split builders (100K & full), streaming & batch training
    evaluate.py                          # CER, WER, exact-match accuracy, length-bucket breakdown
    predict.py                           # Sentence/chunked transliteration & interactive/CSV CLI
demo.py                                  # Interactive demo wrapper (TODO)
experiments/
    rnn_models_comparison.ipynb          # Vanilla RNN vs. GRU vs. LSTM (char-level)
    feature_representations.ipynb        # Char one-hot vs. char emb vs. word emb vs. char+word hybrid
saved_models/                            # Trained checkpoints (.pt) with vocabularies & model config
```

## Setup

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Pipeline Commands

1. **Prepare team splits and line-aligned examples** (reads `dataset.csv`):

```powershell
.\.venv\Scripts\python.exe -m src.data
```

2. **Materialize shared disjoint `train.jsonl` / `val.jsonl` / `test.jsonl` files** (100% deterministic for RNN, GRU, LSTM, and Transformer):

```powershell
# Fast 100K / 2K / 2K splits under data/splits/:
.\.venv\Scripts\python.exe -m src.train --prepare-splits

# Full-dataset splits (~1.95M / 220K / 246K) under data/splits_full/:
.\.venv\Scripts\python.exe -m src.train --prepare-full-splits
```

3. **Run the experiments** in `.venv` (Jupyter or `nbclient`):
   - `experiments/rnn_models_comparison.ipynb` — compares Vanilla RNN, GRU, and LSTM (`saved_models/rnn_char.pt`, `gru_char.pt`, `lstm_char.pt`).
   - `experiments/feature_representations.ipynb` — compares Character One-Hot, Character Embeddings, Word Embeddings, and Character+Word Hybrid (`saved_models/gru_*.pt`).
   - Full streaming Char+Word Hybrid BiGRU training (resumable across interruptions):

```powershell
.\.venv\Scripts\python.exe -u -m src.train --train-full-gru --epochs 3 --log-file data/splits_full/gru_full_train.log
# Resume if interrupted:
.\.venv\Scripts\python.exe -u -m src.train --train-full-gru --epochs 3 --resume --log-file data/splits_full/gru_full_train.log
```

## Try a Trained Model

Set UTF-8 output encoding first in PowerShell so Arabic script renders cleanly:

```powershell
$env:PYTHONIOENCODING = "utf-8"

# 1. Interactive prompt (type Franco sentences; type 'quit' to exit)
.\.venv\Scripts\python.exe -m src.predict --checkpoint saved_models/gru_char.pt

# 2. Single sentence
.\.venv\Scripts\python.exe -m src.predict --checkpoint saved_models/gru_char.pt --text "ana 3ayza aroo7 el gam3a"

# 3. CSV file (computes CER/WER if an 'Egyptian' reference column is present)
.\.venv\Scripts\python.exe -m src.predict --checkpoint saved_models/gru_char.pt --csv test4.csv
```
