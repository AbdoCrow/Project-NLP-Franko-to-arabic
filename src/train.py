"""Training entry point for the RNN and Transformer experiments."""

<<<<<<< HEAD
# TODO: Load the existing data/train.csv and data/dev.csv; do not resplit.
# TODO: Select a representation/model and train using training examples only.
# TODO: Evaluate with evaluate.py and select checkpoints by lowest dev CER.
# TODO: Save weights plus vocabulary/settings under saved_models/.
# TODO: Record the split seed, settings, all three scores, and errors in experiments/.
=======
Transformer:  python train.py --model transformer --level char --epochs 40 --run_name tf_char_small
RNN (GRU):    python train.py --model rnn --cell gru --level char --epochs 40 --run_name gru_char
Sanity:       python train.py --subset 50 --epochs 300 --dropout 0 --label_smoothing 0 --eval_every 25
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import data
from evaluate import evaluate_all
from predict import translate
from preprocessing import clean_egyptian, clean_franco
from tokenization import Tokenizer
from models import build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PairDataset(Dataset):
    def __init__(self, src_texts, tgt_texts, src_tok, tgt_tok, max_len):
        self.items = []
        for s, t in zip(src_texts, tgt_texts):
            a = src_tok.encode(s, eos=True)
            b = tgt_tok.encode(t, sos=True, eos=True)
            if len(a) <= max_len and len(b) <= max_len:
                self.items.append((a, b))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", default=None)
    p.add_argument("--model", default="transformer", choices=["transformer", "rnn"])
    p.add_argument("--level", default="char", choices=["char", "word"])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=400)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--layers", type=int, default=None, help="default: 3 transformer, 2 rnn")
    p.add_argument("--cell", default="gru", choices=["rnn", "gru", "lstm"], help="rnn model only")
    p.add_argument("--hidden", type=int, default=256, help="rnn model only")
    p.add_argument("--emb_dim", type=int, default=256, help="rnn model only")
    p.add_argument("--dim_ff", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--min_freq", type=int, default=1, help="drop tokens rarer than this from the vocabulary (use 3+ for word level)")
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--patience", type=int, default=10, help="epochs without dev CER gain; 0 = off")
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--subset", type=int, default=0, help="overfit test: train AND eval on first N train rows")
    p.add_argument("--lines", action="store_true",
                   help="split each multi-line document into aligned line pairs (needed for this dataset)")
    p.add_argument("--max_train", type=int, default=0, help="cap on training examples (0 = all)")
    p.add_argument("--max_dev", type=int, default=1000, help="cap on dev examples used for scoring (0 = all)")
    p.add_argument("--log_every", type=int, default=100, help="print progress every N steps (0 = off)")
    p.add_argument("--seed", type=int, default=data.SEED, help="training seed (split seed is fixed in data.py)")
    p.add_argument("--save_dir", default="saved_models")
    p.add_argument("--exp_dir", default="experiments")
    return p


def run(args, train_df=None, dev_df=None):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else "  <- CPU only, training will be slow"))
    if train_df is None:
        train_df, dev_df = data.load_split()
    if args.lines:
        # char level: 1 char = 1 token (+1 for <sos>/<eos>), so drop lines that can't fit max_len
        max_chars = args.max_len - 1 if args.level == "char" else 0
        train_df, st = data.explode_lines(train_df, args.max_train, args.seed, max_chars)
        dev_df, sd = data.explode_lines(dev_df, args.max_dev, args.seed, max_chars)
        print(f"line pairs  train: {st}\n            dev:   {sd}")
    else:
        if args.max_train and len(train_df) > args.max_train:
            train_df = train_df.sample(args.max_train, random_state=args.seed)
        if args.max_dev and len(dev_df) > args.max_dev:
            dev_df = dev_df.sample(args.max_dev, random_state=args.seed)
    if args.subset:
        train_df = train_df.head(args.subset)
        dev_df = train_df
    run_name = args.run_name or f"{args.model}_{args.level}_{int(time.time())}"

    tr_src = [clean_franco(x) for x in train_df[data.FRANCO]]
    tr_tgt = [clean_egyptian(x) for x in train_df[data.EGYPTIAN]]
    dv_src = [clean_franco(x) for x in dev_df[data.FRANCO]]
    dv_tgt = [clean_egyptian(x) for x in dev_df[data.EGYPTIAN]]

    src_tok = Tokenizer(args.level).fit(tr_src, args.min_freq)   # training text only
    tgt_tok = Tokenizer(args.level).fit(tr_tgt, args.min_freq)

    ds = PairDataset(tr_src, tr_tgt, src_tok, tgt_tok, args.max_len)

    print(f"train examples kept: {len(ds)} of {len(tr_src)} (max_len={args.max_len}); dev: {len(dv_src)}")
    if len(ds) == 0:
        raise SystemExit("No training examples left: use --lines, or raise --max_len.")

    def collate(batch):
        src = src_tok.pad_batch([a for a, _ in batch])
        tgt = tgt_tok.pad_batch([b for _, b in batch])
        return src, tgt[:, :-1], tgt[:, 1:]       # src, decoder input (<sos>+y), labels (y+<eos>)

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)

    args.layers = args.layers or (3 if args.model == "transformer" else 2)
    if args.model == "transformer":
        model_args = dict(src_vocab=len(src_tok), tgt_vocab=len(tgt_tok), d_model=args.d_model,
                          nhead=args.nhead, num_encoder_layers=args.layers,
                          num_decoder_layers=args.layers, dim_ff=args.dim_ff,
                          dropout=args.dropout, pad_id=Tokenizer.pad_id,
                          max_len=max(512, args.max_len + 2))
    else:
        model_args = dict(src_vocab=len(src_tok), tgt_vocab=len(tgt_tok), emb_dim=args.emb_dim,
                          hidden=args.hidden, num_layers=args.layers, dropout=args.dropout,
                          cell=args.cell, pad_id=Tokenizer.pad_id)
    model = build_model(args.model, **model_args).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / args.warmup, (args.warmup / (s + 1)) ** 0.5))
    loss_fn = nn.CrossEntropyLoss(ignore_index=Tokenizer.pad_id, label_smoothing=args.label_smoothing)

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.exp_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, f"{run_name}.pt")
    best, best_epoch, best_preds, history = None, 0, [], []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total, n, t0 = 0.0, 0, time.time()
        for src, tin, tout in loader:
            src, tin, tout = src.to(device), tin.to(device), tout.to(device)
            logits = model(src, tin)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tout.reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            sched.step()
            total, n = total + loss.item(), n + 1
            if args.log_every and n % args.log_every == 0:
                print(f"  epoch {epoch} step {n}/{len(loader)} loss {total / n:.3f} ({time.time() - t0:.0f}s)", flush=True)

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            preds = translate(model, src_tok, tgt_tok, dv_src, device, max_len=args.max_len)
            m = evaluate_all(dv_tgt, preds)
            history.append({"epoch": epoch, "train_loss": total / max(1, n), **m})
            print(f"epoch {epoch:3d} loss {total / max(1, n):.3f} ({time.time() - t0:.0f}s) "
                  f"CER {m['cer']:.4f} WER {m['wer']:.4f} EM {m['exact_match']:.4f}")
            if best is None or m["cer"] < best["cer"]:      # select by lowest dev CER
                best, best_epoch, best_preds = m, epoch, preds
                torch.save({"model_type": args.model, "model_state": model.state_dict(), "model_args": model_args,
                            "src_tok": src_tok.to_dict(), "tgt_tok": tgt_tok.to_dict(),
                            "args": vars(args), "dev": m, "epoch": epoch}, ckpt_path)
            elif args.patience and (epoch - best_epoch) >= args.patience * args.eval_every:
                print("early stop")
                break

    ids = dev_df[data.ID].tolist()
    errors = [{"ID": i, "franco": s, "reference": r, "prediction": p}
              for i, s, r, p in zip(ids, dv_src, dv_tgt, best_preds) if r != p][:20]
    record = {"run_name": run_name, "split_seed": data.SEED, "settings": vars(args),
              "best_epoch": best_epoch, "dev_scores": best, "history": history, "errors": errors}
    with open(os.path.join(args.exp_dir, f"{run_name}.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    print(f"best epoch {best_epoch}: {best}\ncheckpoint: {ckpt_path}")
    return best


if __name__ == "__main__":
    run(get_parser().parse_args())
>>>>>>> 7958f19 (roll in)
