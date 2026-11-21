"""Resumable full-training-partition LSTM run; use python -m src.train_full_lstm."""

import argparse
import json
import os
import time
from datetime import datetime, timezone
from itertools import batched
from pathlib import Path

import numpy as np
import psutil
import torch
from rapidfuzz.distance import Levenshtein

from src.data import ROOT, get_pairs, iter_pairs
from src.full_data import CACHE, TokenCache, prepare_cache
from src.models.rnn import Seq2Seq
from src.predict import load_model
from src.preprocessing import normalize_text
from src.tokenization import encode_pairs
from src.train import evaluate_model, seed_everything, train_batch

RUN = ROOT / "data" / "lstm_full"
CHECKPOINTS = ROOT / "saved_models" / "lstm_full"


class WorkerAlreadyRunning(RuntimeError):
    pass


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def status(run_dir, phase, **values):
    write_json(run_dir / "status.json", {
        "state": phase, "pid": os.getpid(), "process_started": psutil.Process().create_time(),
        "updated_utc": datetime.now(timezone.utc).isoformat(), **values,
    })


def check_running(run_dir):
    path = run_dir / "status.json"
    if not path.exists():
        return
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["state"] not in ("preparing_cache", "benchmarking", "training", "validating", "full_development_evaluation"):
        return
    try:
        process = psutil.Process(saved["pid"])
        active = abs(process.create_time() - saved["process_started"]) < 0.1
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        active = False
    if active and process.pid != os.getpid():
        raise WorkerAlreadyRunning(f"Another full-data worker is already running: PID {process.pid}")


def initialize(cache, device, initial_path=None):
    if initial_path:
        model, tokenizer, saved = load_model(initial_path, device)
        if model.config["cell_type"] != "lstm" or tokenizer.to_str() != cache.tokenizer.to_str():
            raise ValueError("Initial checkpoint must be LSTM with the exact cached tokenizer")
        if saved["metadata"]["dataset_sha256"] != cache.metadata["identity"]["dataset_sha256"]:
            raise ValueError("Initial checkpoint belongs to another dataset")
        return model
    return Seq2Seq(cache.tokenizer.get_vocab_size(), "lstm", 64, 128).to(device)


def benchmark(cache, device, initial_path, sizes, run_dir):
    """Measure representative long/short batches; benchmark weights are discarded."""
    seed_everything(42)
    model = initialize(cache, device, initial_path)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    groups = cache.training_batches(43, sizes)
    measurements = []
    estimated = 0.0
    for low, high, size in zip((0, 512, 1024, 2048), (512, 1024, 2048, np.inf), sizes):
        indices = np.asarray(cache.train_indices[(cache.lengths[cache.train_indices] > low)
                                                 & (cache.lengths[cache.train_indices] <= high)])
        if not len(indices):
            continue
        # Large targets exercise the vocabulary projection's memory use.
        target_lengths = cache.target_offsets[indices + 1] - cache.target_offsets[indices]
        chosen = indices[np.argsort(target_lengths)[-size:]]
        rows = [cache.row(index) for index in chosen]
        train_batch(model, rows, optimizer, device)  # CUDA/cuDNN warm-up.
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        for _ in range(3):
            train_batch(model, rows, optimizer, device)
        torch.cuda.synchronize(device)
        seconds = (time.perf_counter() - started) / 3
        count = (len(indices) + size - 1) // size
        estimated += seconds * count
        item = {"length_low": low, "length_high": None if high == np.inf else high,
                "batch_size": size, "batches_per_epoch": count, "seconds_per_batch": seconds,
                "peak_allocated_mb": torch.cuda.max_memory_allocated(device) / 2**20}
        measurements.append(item)
        print("BENCHMARK", json.dumps(item), flush=True)
    result = {"train_pairs": cache.metadata["train_pairs"], "batches_per_epoch": len(groups),
              "estimated_training_hours_per_epoch": estimated / 3600,
              "estimated_training_days_for_100_epochs": estimated * 100 / 86400,
              "note": "Estimate from large representative batches; excludes validation and interruptions.",
              "buckets": measurements}
    write_json(run_dir / "benchmark.json", result)
    print("ESTIMATE", json.dumps(result), flush=True)
    return result


def full_development_evaluation(model, cache, device, run_dir, epoch):
    """Stream all held-out references and predictions instead of storing them in RAM."""
    dev_ids = {str(int(value)) for value in cache.ids[cache.dev_indices]}
    selected = (row for row in iter_pairs() if row["ID"] in dev_ids)
    totals = dict(pairs=0, character_errors=0, reference_characters=0,
                  word_errors=0, reference_words=0, exact_matches=0, decode_limit_hits=0)
    started = time.perf_counter()
    output_path = run_dir / "final_dev_predictions.jsonl"
    with output_path.open("w", encoding="utf-8") as output:
        for raw_rows in batched(selected, 32):
            rows = []
            for raw in raw_rows:
                row = cache.row(cache.index_for_id(raw["ID"]))
                row.update(Franco=normalize_text(raw["Franco"]), Egyptian=normalize_text(raw["Egyptian"]))
                rows.append(row)
            _, records = evaluate_model(model, rows, cache.tokenizer, device)
            for row in records:
                ref, pred = row["Egyptian"], row["prediction"]
                totals["pairs"] += 1
                totals["character_errors"] += Levenshtein.distance(ref, pred)
                totals["reference_characters"] += len(ref)
                totals["word_errors"] += Levenshtein.distance(ref.split(), pred.split())
                totals["reference_words"] += len(ref.split())
                totals["exact_matches"] += int(ref == pred)
                totals["decode_limit_hits"] += int(row["hit_decode_limit"])
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
            status(run_dir, "full_development_evaluation", best_epoch=epoch,
                   evaluated_pairs=totals["pairs"], total_pairs=len(dev_ids))
            if (run_dir / "STOP").exists():
                print("Full-development evaluation stopped; trained checkpoints are preserved.", flush=True)
                return None
    if totals["pairs"] != len(dev_ids):
        raise ValueError("Full-development count does not match the saved split")
    result = {**totals, "cer": totals["character_errors"] / totals["reference_characters"],
              "wer": totals["word_errors"] / totals["reference_words"],
              "exact_match": totals["exact_matches"] / totals["pairs"],
              "eos_rate": 1 - totals["decode_limit_hits"] / totals["pairs"],
              "best_epoch": epoch, "seconds": time.perf_counter() - started,
              "cache_identity": cache.metadata["identity"]}
    write_json(run_dir / "full_dev_metrics.json", result)
    return result


def run(args):
    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    check_running(args.run_dir)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this full-data job; select the project .venv")
    device = torch.device("cuda")
    torch.set_num_threads(4)
    seed_everything(42)
    status(args.run_dir, "preparing_cache", epochs=args.epochs)
    cache = prepare_cache(args.cache_dir)
    sizes = tuple(args.batch_sizes or (32, 16, 8, 4))
    initial_path = None if args.fresh else args.init_checkpoint
    if args.benchmark:
        status(args.run_dir, "benchmarking", train_pairs=cache.metadata["train_pairs"])
        benchmark(cache, device, initial_path, sizes, args.run_dir)
        status(args.run_dir, "benchmark_complete", epochs=args.epochs)
        return

    latest_path, best_path = args.checkpoint_dir / "latest.pt", args.checkpoint_dir / "best.pt"
    if (args.run_dir / "STOP").exists():
        if args.resume:
            (args.run_dir / "STOP").unlink()
        else:
            status(args.run_dir, "stopped", reason="STOP file is present")
            return
    saved = None
    if args.resume and not latest_path.exists():
        raise FileNotFoundError(f"No checkpoint to resume: {latest_path}")
    if latest_path.exists():
        if not args.resume:
            raise ValueError("A full-run checkpoint exists; use --resume to preserve its progress")
        saved = torch.load(latest_path, map_location=device, weights_only=True)
        if saved["metadata"]["cache_identity"] != cache.metadata["identity"]:
            raise ValueError("Resume checkpoint/cache identities differ")
        if args.batch_sizes and list(args.batch_sizes) != saved["run_settings"]["batch_sizes"]:
            if saved["training_state"]["next_batch"] != 0:
                raise ValueError("Batch sizes can change only at an epoch boundary")
        sizes = tuple(args.batch_sizes or saved["run_settings"]["batch_sizes"])
        model = Seq2Seq(**saved["config"]).to(device)
        model.load_state_dict(saved["state_dict"])
        monitor_ids = saved["run_settings"]["monitor_ids"]
    else:
        model = initialize(cache, device, initial_path)
        monitor_source = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        monitor_ids = monitor_source["dev_ids"][:200]
    monitor = encode_pairs(get_pairs(monitor_ids), cache.tokenizer)
    dev_ids = set(str(int(value)) for value in cache.ids[cache.dev_indices])
    if not set(monitor_ids).issubset(dev_ids):
        raise ValueError("Monitoring examples must belong to the held-out development partition")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    state = {"epoch": 1, "next_batch": 0, "epochs_completed": 0, "global_step": 0,
             "loss_sum": 0.0, "target_tokens": 0, "all_tokens": 0, "epoch_seconds": 0.0,
             "best_cer": None, "history": []}
    settings = {"batch_sizes": list(sizes), "seed": 42, "learning_rate": 0.001,
                "monitor_ids": monitor_ids, "target_epochs": args.epochs,
                "initial_checkpoint": str(initial_path) if initial_path else None,
                "initialization": "fresh" if args.fresh else "10K weights with a new optimizer"}
    if saved:
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        state = saved["training_state"]
        settings = {**saved["run_settings"], "target_epochs": args.epochs, "batch_sizes": list(sizes)}
        torch.set_rng_state(saved["torch_rng_state"].cpu())
        torch.cuda.set_rng_state_all([value.cpu() for value in saved["cuda_rng_state"]])

    def snapshot():
        save_checkpoint(latest_path, {
            "config": model.config, "state_dict": model.state_dict(), "tokenizer": cache.tokenizer.to_str(),
            "optimizer_state_dict": optimizer.state_dict(), "training_state": state,
            "run_settings": settings, "epoch": state["epochs_completed"],
            "metadata": {"cache_identity": cache.metadata["identity"],
                         "dataset_sha256": cache.metadata["identity"]["dataset_sha256"],
                         "train_pairs": cache.metadata["train_pairs"], "dev_pairs": cache.metadata["dev_pairs"]},
            "torch_rng_state": torch.get_rng_state(), "cuda_rng_state": torch.cuda.get_rng_state_all(),
        })

    print(f"Full training: {cache.metadata['train_pairs']:,} pairs; held out: {cache.metadata['dev_pairs']:,}; "
          f"target: {args.epochs} epochs; batch sizes: {sizes}", flush=True)
    snapshot()  # Save the initialization before this multi-day run starts.
    while state["epoch"] <= args.epochs:
        epoch = state["epoch"]
        groups = cache.training_batches(42 + epoch, sizes)
        completed_seconds = state["epoch_seconds"]
        segment_start = time.perf_counter()
        model.train()
        print(f"Epoch {epoch}/{args.epochs}: resuming at batch {state['next_batch']}/{len(groups)}", flush=True)
        for batch_index in range(state["next_batch"], len(groups)):
            rows = [cache.row(index) for index in groups[batch_index]]
            loss, target_tokens, all_tokens = train_batch(model, rows, optimizer, device)
            state["loss_sum"] += loss * target_tokens
            state["target_tokens"] += target_tokens
            state["all_tokens"] += all_tokens
            state["next_batch"] = batch_index + 1
            state["global_step"] += 1
            state["epoch_seconds"] = completed_seconds + time.perf_counter() - segment_start
            if state["next_batch"] % 50 == 0:
                status(args.run_dir, "training", epoch=epoch, epochs=args.epochs,
                       batch=state["next_batch"], batches=len(groups), epochs_completed=state["epochs_completed"],
                       train_pairs=cache.metadata["train_pairs"],
                       train_loss=state["loss_sum"] / state["target_tokens"],
                       epoch_seconds=state["epoch_seconds"], global_step=state["global_step"])
            if state["next_batch"] % 500 == 0 or state["next_batch"] == len(groups) or (args.run_dir / "STOP").exists():
                snapshot()
                print(f"Epoch {epoch} batch {state['next_batch']}/{len(groups)}: "
                      f"loss={state['loss_sum']/state['target_tokens']:.4f}, "
                      f"elapsed={state['epoch_seconds']/3600:.2f}h", flush=True)
            if (args.run_dir / "STOP").exists():
                status(args.run_dir, "stopped", epoch=epoch, batch=state["next_batch"], epochs_completed=state["epochs_completed"])
                return
        status(args.run_dir, "validating", epoch=epoch, epochs=args.epochs, monitor_pairs=len(monitor))
        metrics, _ = evaluate_model(model, monitor, cache.tokenizer, device)
        result = {"epoch": epoch, "train_loss": state["loss_sum"] / state["target_tokens"],
                  "train_seconds": state["epoch_seconds"], "tokens_per_second": state["all_tokens"] / state["epoch_seconds"],
                  **metrics}
        state["history"].append(result)
        if state["best_cer"] is None or metrics["cer"] < state["best_cer"]:
            state["best_cer"] = metrics["cer"]
            save_checkpoint(best_path, {"config": model.config, "state_dict": model.state_dict(),
                "tokenizer": cache.tokenizer.to_str(), "epoch": epoch, "metrics": metrics,
                "run_settings": settings, "metadata": {"cache_identity": cache.metadata["identity"],
                    "dataset_sha256": cache.metadata["identity"]["dataset_sha256"]}})
        print("EPOCH RESULT", json.dumps(result), flush=True)
        state.update(epoch=epoch + 1, next_batch=0, epochs_completed=epoch, loss_sum=0.0,
                     target_tokens=0, all_tokens=0, epoch_seconds=0.0)
        snapshot()
        write_json(args.run_dir / "history.json", state["history"])
        if (args.run_dir / "STOP").exists():
            status(args.run_dir, "stopped", epochs_completed=state["epochs_completed"])
            return

    if not args.skip_final_dev:
        best = torch.load(best_path, map_location=device, weights_only=True)
        model.load_state_dict(best["state_dict"])
        result_path = args.run_dir / "full_dev_metrics.json"
        previous = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
        if not previous or previous["best_epoch"] != best["epoch"] or previous["cache_identity"] != cache.metadata["identity"]:
            result = full_development_evaluation(model, cache, device, args.run_dir, best["epoch"])
            if result is None:
                status(args.run_dir, "stopped", epochs_completed=state["epochs_completed"])
                return
    status(args.run_dir, "completed", epochs_completed=state["epochs_completed"],
           best_monitor_cer=state["best_cer"], full_dev_evaluated=not args.skip_final_dev)
    print("Completed full-data training target.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--batch-sizes", nargs=4, type=int)
    parser.add_argument("--skip-final-dev", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINTS)
    parser.add_argument("--init-checkpoint", type=Path, default=ROOT / "saved_models" / "lstm_10k.pt")
    args = parser.parse_args()
    if args.epochs < 1 or (args.batch_sizes and min(args.batch_sizes) < 1):
        parser.error("Epochs and batch sizes must be positive")
    try:
        run(args)
    except KeyboardInterrupt:
        print("Interrupted. Resume from the last atomic latest.pt; use STOP for a graceful batch-boundary stop.", flush=True)
    except WorkerAlreadyRunning:
        raise  # Preserve the live worker's status file.
    except Exception as error:
        status(args.run_dir, "error", message=str(error))
        raise


if __name__ == "__main__":
    main()
