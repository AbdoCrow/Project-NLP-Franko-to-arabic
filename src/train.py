"""Small training helpers shared by the RNN, LSTM, and GRU notebooks."""

import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.evaluate import evaluate_predictions
from src.tokenization import EOS, PAD


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def batches(examples, seed=42, shuffle=True, inference=False):
    """Use small batches for long pairs, without truncation or dropping rows."""
    groups = {512: [], 1024: [], 2048: [], float("inf"): []}
    sizes = ({512: 64, 1024: 32, 2048: 16, float("inf"): 8} if inference else
             {512: 16, 1024: 8, 2048: 2, float("inf"): 1})
    for row in examples:
        length = max(len(row["source"]), len(row["target"]) - 1)
        limit = next(limit for limit in groups if length <= limit)
        groups[limit].append(row)
    rng, result = random.Random(seed), []
    for limit, group in groups.items():
        if shuffle:
            rng.shuffle(group)
        result.extend(group[i:i + sizes[limit]] for i in range(0, len(group), sizes[limit]))
    if shuffle:
        rng.shuffle(result)
    return result


def pad_batch(rows, device):
    sources = [torch.tensor(row["source"], dtype=torch.long) for row in rows]
    targets = [torch.tensor(row["target"], dtype=torch.long) for row in rows]
    lengths = torch.tensor([len(source) for source in sources], dtype=torch.long)
    source = pad_sequence(sources, batch_first=True, padding_value=PAD).to(device)
    target = pad_sequence(targets, batch_first=True, padding_value=PAD).to(device)
    return source, lengths, target


def train_batch(model, rows, optimizer, device):
    """One update, shared by sampled runs and the disk-backed full-data runner."""
    source, lengths, target = pad_batch(rows, device)
    optimizer.zero_grad(set_to_none=True)
    logits = model(source, lengths, target[:, :-1])
    expected = target[:, 1:]
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), expected.reshape(-1), ignore_index=PAD)
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    count = int(expected.ne(PAD).sum().item())
    return loss.item(), count, count + int(lengths.sum().item())


def train_epoch(model, examples, optimizer, device, seed=42):
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started, total_loss, target_tokens, all_tokens = time.perf_counter(), 0.0, 0, 0
    training_batches = batches(examples, seed)
    for batch_number, rows in enumerate(training_batches, start=1):
        loss, count, processed = train_batch(model, rows, optimizer, device)
        target_tokens += count
        all_tokens += processed
        total_loss += loss * count
        if batch_number % 200 == 0 or batch_number == len(training_batches):
            print(f"  Batch {batch_number}/{len(training_batches)}: "
                  f"train loss={total_loss / target_tokens:.4f}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    return {"train_loss": total_loss / target_tokens, "train_seconds": seconds,
            "tokens_per_second": all_tokens / seconds}


@torch.inference_mode()
def evaluate_model(model, examples, tokenizer, device, max_steps=4096):
    model.eval()
    started, records = time.perf_counter(), []
    for rows in batches(examples, shuffle=False, inference=True):
        source, lengths, _ = pad_batch(rows, device)
        generated, capped = model.generate(source, lengths, max_steps)
        token_ids = generated.cpu().tolist()
        predictions = tokenizer.decode_batch(token_ids)
        for row, prediction, hit_limit, ids in zip(rows, predictions, capped.cpu().tolist(), token_ids):
            records.append({
                "ID": row["ID"], "Franco": row["Franco"], "Egyptian": row["Egyptian"],
                "prediction": prediction, "hit_decode_limit": hit_limit,
                "source_tokens": len(row["source"]) - 1,
                "target_tokens": len(row["target"]) - 2,
                "prediction_tokens": sum(value not in (PAD, EOS) for value in ids),
                "prediction_characters": len(prediction),
            })
    by_id = {row["ID"]: row for row in records}
    if len(by_id) != len(examples):
        raise ValueError("Evaluation requires unique IDs")
    records = [by_id[row["ID"]] for row in examples]
    metrics = evaluate_predictions([row["prediction"] for row in records],
                                   [row["Egyptian"] for row in records])
    metrics["decode_limit_hits"] = sum(row["hit_decode_limit"] for row in records)
    metrics["eos_rate"] = 1 - metrics["decode_limit_hits"] / len(records)
    metrics["mean_prediction_tokens"] = sum(row["prediction_tokens"] for row in records) / len(records)
    metrics["mean_reference_tokens"] = sum(row["target_tokens"] for row in records) / len(records)
    metrics["mean_prediction_reference_char_ratio"] = sum(
        len(row["prediction"]) / len(row["Egyptian"]) for row in records) / len(records)
    metrics["decode_seconds"] = time.perf_counter() - started
    return metrics, records


def fit(model, train_pairs, dev_pairs, tokenizer, device, checkpoint_path,
        metadata=None, epochs=3, seed=42, max_steps=4096):
    """Compare generated dev text; save and restore the checkpoint with lowest CER."""
    if not train_pairs or not dev_pairs or epochs < 1:
        raise ValueError("Need training/development pairs and at least one epoch")
    seed_everything(seed)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history, best_records, best_metrics = [], [], None
    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}/{epochs}: training on {len(train_pairs):,} pairs", flush=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        training = train_epoch(model, train_pairs, optimizer, device, seed + epoch)
        metrics, records = evaluate_model(model, dev_pairs, tokenizer, device, max_steps)
        peak_mb = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0
        result = {"epoch": epoch, **training, **metrics, "peak_vram_mb": peak_mb}
        history.append(result)
        print(f"Epoch {epoch}: loss={training['train_loss']:.4f}, "
              f"CER={metrics['cer']:.4f}, WER={metrics['wer']:.4f}, "
              f"exact={metrics['exact_match']:.2%}, "
              f"decode caps={metrics['decode_limit_hits']}, "
              f"train={training['train_seconds']:.1f}s, decode={metrics['decode_seconds']:.1f}s",
              flush=True)
        if best_metrics is None or metrics["cer"] < best_metrics["cer"]:
            best_records, best_metrics = records, metrics
            torch.save({
                "config": model.config, "state_dict": model.state_dict(),
                "tokenizer": tokenizer.to_str(), "epoch": epoch, "seed": seed,
                "metrics": metrics, "metadata": metadata or {},
                "train_ids": [row["ID"] for row in train_pairs],
                "dev_ids": [row["ID"] for row in dev_pairs],
                "run_settings": {"epochs": epochs, "max_decode_steps": max_steps,
                                 "learning_rate": optimizer.param_groups[0]["lr"],
                                 "torch_version": str(torch.__version__)},
            }, checkpoint_path)
    saved = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(saved["state_dict"])
    return history, best_records, best_metrics
