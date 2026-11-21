# Egyptian FRANKO to Egyptian Arabic

Our course project converts Egyptian Franco text into Egyptian Arabic script. RNN, LSTM, and GRU encoder-decoders are implemented; the Transformer and demo are still TODOs.

```text
dataset.csv              # Course data: ID, Franco, Egyptian (provided separately)
data/                    # Shared split, tokenizer, token cache, and local run logs
src/
    data.py              # Load data and create the shared split
    preprocessing.py     # Clean paired text
    tokenization.py      # Vocabulary, encoding, and decoding
    features.py          # Feature representations to compare
    models/
        rnn.py           # RNN, LSTM, or GRU encoder-decoder with attention
        transformer.py   # Transformer encoder-decoder
    train.py             # Shared recurrent-model training
    full_data.py         # Disk-backed complete pairs for the full corpus
    train_full_lstm.py   # Resumable full-data LSTM training
    evaluate.py          # CER, WER, and exact-match accuracy
    predict.py           # Sentence and batch prediction
demo.py                  # Simple sentence-in, sentence-out demo
experiments/             # Separate model notebooks, 10K runs, and full-data LSTM
saved_models/            # Weights and matching vocabularies/settings
```

Start from the project folder:

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Select `.venv` as the notebook Python environment. It can reuse scientific packages already installed on your machine; CUDA-enabled PyTorch is installed locally in `.venv`. The code also runs on CPU.

Use `experiments/preprocessing/data_and_tokenization.ipynb` for optional local analysis. Preprocessing/tokenization experiments live together in that ignored folder. The tracked RNN and LSTM notebooks also prepare/reuse the shared split and tokenizer themselves. Output folders are created when needed.

The original `rnn.ipynb` and `lstm.ipynb` preserve the three-epoch 2,000-pair baselines. The `rnn_10k.ipynb`, `lstm_10k.ipynb`, and `gru_10k.ipynb` runs use 10,000 training pairs, including the original 2,000, with the exact same 200 development IDs, seed 42, saved approximately 90/10 split, and shared 8K BPE tokenizer fitted on training data only. The analysis notebook records the reported repetition/input-conditioning problems and preflight checks. Long pairs are kept whole, with compact token arrays and batches grouped by length. Only empty pairs are excluded. No external datasets or pretrained models/tokenizers are used.

`dataset.csv` is opened read-only. Quoted multiline records are read with Python's CSV parser. The analysis notebook can print complete records by ID. In-memory normalization uses NFC and collapses whitespace while preserving spelling, punctuation, case, and Arabizi numerals. Notebook scores use those normalized references; `evaluate_predictions` itself scores the exact strings supplied. Report CER, WER, exact-match accuracy, decoding-limit hits, EOS rate, and prediction lengths together. Sample scores are not full-development-set results.

The selected checkpoint in `saved_models/` includes weights, tokenizer, settings, and sampled IDs. Notebook cells explain each step and show predictions, error rates by length, training speed, and peak GPU memory. The shared code is kept in `src/`; the other project areas are left for the team.

`experiments/lstm_full.ipynb` explains the 100-epoch CUDA run: all 488,594 training pairs, with 54,341 development pairs held out. It starts from the selected 10K LSTM weights with a new Adam optimizer and reuses the same training-only tokenizer. Complete token sequences are cached on disk to save RAM. Each epoch checks the same 200 development examples; after training, the checkpoint with the lowest monitoring CER is evaluated on the entire development set. These are development scores, not test-set results. No early stopping is applied.

Start once from the project folder, or add `--resume` after an interruption:

```powershell
.\.venv\Scripts\python.exe -u -m src.train_full_lstm --epochs 100
# Resume the saved run, including its optimizer and position within the epoch:
.\.venv\Scripts\python.exe -u -m src.train_full_lstm --epochs 100 --resume
```

`saved_models/lstm_full/latest.pt` saves progress every 500 batches; `best.pt` is selected by the 200-example monitoring CER. The current background run writes `data/lstm_full/training.log`, `status.json`, and `history.json`. To stop safely after the current batch, create `data/lstm_full/STOP`; `--resume` removes that flag. Keep the computer awake and plugged in for this multi-day run. The cache, logs, and checkpoints are already ignored by Git.
