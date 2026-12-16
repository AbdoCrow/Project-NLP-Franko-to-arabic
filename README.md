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
    spans.py                             # Protected span masking/restoration, training pair filtering, and Arabizi augmentation
    models/
        rnn.py                           # Bi-RNN/GRU/LSTM encoder + Luong attention decoder + Beam Search
        transformer.py                   # Transformer encoder-decoder (char+word hybrid) + cached greedy/Beam Search
    train.py                             # Shared split builders (100K & full), streaming/span-protected training
    evaluate.py                          # CER, WER, exact-match accuracy, length-bucket breakdown
    predict.py                           # Chunked transliteration with span/English preservation & Beam Search CLI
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

The data export cleans both sides of each aligned example before writing either
the CSVs or the JSONL files. It removes emoji, converts Western digits to Arabic-Indic
digits in Egyptian targets, and drops a bilingual example if Franco contains Arabic
letters or Egyptian contains Latin letters. Other aligned lines in the record can
still be used. If the line counts differ, cleaning treats the whole record as one
example. The report includes counts, percentages, and sample snippets for each
flagged case, plus counts of co-occurring cases and dropped examples.

Regenerate the team exports and the model splits below when switching from
exports made before these cleaning rules.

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

   - Full streaming v2 2-layer `H=384` span-protected BiGRU Hybrid training (locked test set via `--skip-test-eval`):

```powershell
.\.venv\Scripts\python.exe -u -m src.train --train-full-gru --train-path data/splits_full/train.jsonl --val-path data/splits_full/val.jsonl --checkpoint saved_models/gru_v2_hybrid_384.pt --latest saved_models/gru_v2_hybrid_384_latest.pt --epochs 3 --chunk-size 20000 --eval-every-chunks 10 --batch-size 80 --lr 7.5e-4 --weight-decay 1e-3 --scheduler cosine --warmup-chunks 3 --min-lr 5e-5 --hidden-dim 384 --num-layers 2 --dropout 0.15 --use-spans --augment-arabizi --skip-test-eval --log-file data/splits_full/gru_v2_train.log
# Resume if interrupted:
.\.venv\Scripts\python.exe -u -m src.train --train-full-gru --train-path data/splits_full/train.jsonl --val-path data/splits_full/val.jsonl --checkpoint saved_models/gru_v2_hybrid_384.pt --latest saved_models/gru_v2_hybrid_384_latest.pt --epochs 3 --chunk-size 20000 --eval-every-chunks 10 --batch-size 80 --lr 7.5e-4 --weight-decay 1e-3 --scheduler cosine --warmup-chunks 3 --min-lr 5e-5 --hidden-dim 384 --num-layers 2 --dropout 0.15 --use-spans --augment-arabizi --skip-test-eval --resume --log-file data/splits_full/gru_v2_train.log
```

   - Full streaming Transformer Hybrid v3 (6 encoder / 3 decoder layers, `d_model=384`, span-protected, augmented). The options explained under the command are opt-in and off by default; none of them changes an existing default, so the GRU commands above behave as before:

```powershell
.\.venv\Scripts\python.exe -u -m src.train --train-full-gru --model transformer --hidden-dim 384 --nhead 6 --num-layers 6 --dec-layers 3 --word-emb-dim 128 --batch-size 128 --lr 5e-4 --weight-decay 1e-3 --scheduler cosine --warmup-chunks 6 --min-lr 5e-5 --dropout 0.1 --amp --no-decay-embeddings --avg-last 8 --early-stop-patience 8 --dump-predictions --use-spans --augment-arabizi --aug-prob 0.2 --epochs 3 --skip-test-eval --checkpoint saved_models/transformer_v3_hybrid.pt --latest saved_models/transformer_v3_hybrid_latest.pt --metrics-file data/splits_full/transformer_v3_val_metrics.json --log-file data/splits_full/transformer_v3_train.log
# Resume if interrupted: the same command plus --resume
```

     `--amp` mixed precision; `--no-decay-embeddings` weight decay on weight matrices only; `--avg-last N` average the last N evaluation checkpoints and keep the average only if validation CER improves; `--early-stop-patience N` stop when validation loss has not improved for N evaluations; `--dump-predictions` save the val 10K predictions for error analysis; `--dec-layers` / `--word-emb-dim` transformer decoder depth and word-embedding width; `--metrics-file` where the final report is written.

## Try a Trained Model

Set UTF-8 output encoding first in PowerShell so Arabic script renders cleanly:

```powershell
$env:PYTHONIOENCODING = "utf-8"

# 1. Interactive prompt (type Franco sentences; type 'quit' to exit)
.\.venv\Scripts\python.exe -m src.predict --checkpoint saved_models/gru_char.pt

# 2. Single sentence
.\.venv\Scripts\python.exe -m src.predict --checkpoint saved_models/gru_char.pt --text "ana 3ayza aroo7 el gam3a"

# 3. Span-protected v2 model with Beam Search + English/term preservation
.\.venv\Scripts\python.exe -m src.predict --checkpoint saved_models/gru_v2_hybrid_384.pt --text "el server raga3 HTTP 500 w Java timeout 3500ms" --beam-size 4 --preserve-english --keep-terms "Java,Python,Docker"

# 4. CSV file (computes CER/WER if an 'Egyptian' reference column is present)
.\.venv\Scripts\python.exe -m src.predict --checkpoint saved_models/gru_char.pt --csv test4.csv

# 5. Transformer checkpoint (pass a longer chunk size explicitly; training lines go up to 300 characters)
.\.venv\Scripts\python.exe -m src.predict --checkpoint saved_models/transformer_full_hybrid.pt --csv test4.csv --chunk-chars 280 --beam-size 4
```
