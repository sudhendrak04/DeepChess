"""Run a small CPU training experiment on a local PGN file."""

import argparse
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import file_digest
import json
import math
from pathlib import Path
import platform
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from deepchess.batches import PgnPositionDataset
from deepchess.checkpoints import save_checkpoint
from deepchess.model import PolicyValueNetwork
from deepchess.training import EpochMetrics, run_epoch


def print_metrics(epoch: int, split: str, metrics: EpochMetrics) -> None:
    print(
        f"{epoch:<6}{split:<12}{metrics.positions:>10}"
        f"{metrics.total_loss:>10.4f}{metrics.policy_loss:>10.4f}"
        f"{metrics.value_loss:>10.4f}{metrics.move_accuracy:>10.2%}",
        flush=True,
    )


def write_report(run_dir: Path, report: dict) -> None:
    temporary = run_dir / "metrics.json.tmp"
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(run_dir / "metrics.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pgn", type=Path)
    parser.add_argument("--limit", type=int, default=100, help="Maximum PGN records to read")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training passes")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for PyTorch")
    parser.add_argument("--output-dir", type=Path, help="New directory for metrics and checkpoints")
    args = parser.parse_args()
    if min(args.limit, args.epochs, args.batch_size, args.threads) < 1:
        parser.error("Limit, epochs, batch size, and threads must be positive.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be positive and finite.")

    run_dir = args.output_dir
    report = {}
    if run_dir is not None:
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error("--output-dir must be a new directory.")
        with args.pgn.open("rb") as source:
            dataset_hash = file_digest(source, "sha256").hexdigest()
        config = vars(args).copy()
        config["pgn"] = str(args.pgn)
        config["output_dir"] = str(run_dir)
        report = {
            "started_utc": datetime.now(UTC).isoformat(),
            "config": config,
            "pgn_sha256": dataset_hash,
            "pytorch": torch.__version__,
            "cpu": platform.processor(),
            "best_checkpoint": None,
            "epochs": [],
        }

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    train = PgnPositionDataset(args.pgn, split="train", limit=args.limit, seed=args.seed)
    validation = PgnPositionDataset(args.pgn, split="validation", limit=args.limit, seed=args.seed)
    train_batches = DataLoader(train, batch_size=args.batch_size)
    validation_batches = DataLoader(validation, batch_size=args.batch_size)
    model = PolicyValueNetwork()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    print(f"CPU run | PGN limit {args.limit} | Seed {args.seed} | Batch size {args.batch_size}")
    print(f"{'Epoch':<6}{'Split':<12}{'Positions':>10}{'Total':>10}{'Policy':>10}{'Value':>10}{'Move acc.':>10}")
    baseline = run_epoch(model, validation_batches)
    print_metrics(0, "validation", baseline)
    if run_dir is not None:
        report["epochs"].append({"epoch": 0, "validation": asdict(baseline)})
        write_report(run_dir, report)
    best_loss = math.inf
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        train_metrics = run_epoch(model, train_batches, optimizer=optimizer)
        validation_metrics = run_epoch(model, validation_batches)
        elapsed = perf_counter() - started
        print_metrics(epoch, "train", train_metrics)
        print_metrics(epoch, "validation", validation_metrics)
        print(f"Epoch {epoch} completed in {elapsed:.1f}s", flush=True)

        if run_dir is not None:
            if validation_metrics.total_loss < best_loss:
                best_loss = validation_metrics.total_loss
                filename = f"epoch-{epoch:03d}.pt"
                save_checkpoint(run_dir / filename, model)
                report["best_checkpoint"] = filename
            report["epochs"].append({
                "epoch": epoch,
                "seconds": elapsed,
                "train": asdict(train_metrics),
                "validation": asdict(validation_metrics),
            })
            write_report(run_dir, report)

    if run_dir is not None:
        print(f"Best checkpoint: {run_dir / report['best_checkpoint']}", flush=True)


if __name__ == "__main__":
    main()
