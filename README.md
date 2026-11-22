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
    splits/                              # Disjoint train.jsonl, val.jsonl, test.jsonl + split_report.json
src/
    data.py                              # Load dataset and export shared splits/examples
    examples.py                          # Line-aligned pair extraction & JSONL streaming
    preprocessing.py                     # Minimal NFC + whitespace normalization (preserves numerals/case)
    tokenization.py                      # Char, word, n-gram tokenizers, vocab builder, encode/decode
    features.py                          # Integer encoding, one-hot vectors, n-gram features
    models/
        rnn.py                           # Bi-RNN/GRU/LSTM encoder + Luong input-feeding attention decoder
        transformer.py                   # Transformer encoder-decoder (TODO)
    train.py                             # Shared 3-way split builder, batching, training & evaluation (RNN & Transformer)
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

2. **Materialize shared disjoint `train.jsonl` / `val.jsonl` / `test.jsonl` files** under `data/splits/` (used identically by RNN, GRU, LSTM, and Transformer models for fair comparison):

```powershell
.\.venv\Scripts\python.exe -m src.train --prepare-splits
```

3. **Run the experiments** in `.venv` (Jupyter or `nbclient`):
   - `experiments/rnn_models_comparison.ipynb` — compares Vanilla RNN, GRU, and LSTM (`saved_models/rnn_char.pt`, `gru_char.pt`, `lstm_char.pt`).
   - `experiments/feature_representations.ipynb` — compares Character One-Hot, Character Embeddings, Word Embeddings, and Character+Word Hybrid (`saved_models/gru_*.pt`).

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
