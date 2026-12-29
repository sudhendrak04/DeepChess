"""Evaluate the selected checkpoint and its untrained baseline on reserved games."""

import argparse
from dataclasses import asdict
from hashlib import file_digest
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from deepchess.batches import PgnPositionDataset
from deepchess.checkpoints import load_checkpoint
from deepchess.model import PolicyValueNetwork
from deepchess.training import run_epoch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Directory containing metrics.json")
    parser.add_argument("--pgn", type=Path, help="Path to the original PGN if it was moved")
    args = parser.parse_args()
    report = json.loads((args.run_dir / "metrics.json").read_text(encoding="utf-8"))
    checkpoint = report["best_checkpoint"]
    if not isinstance(checkpoint, str) or Path(checkpoint).name != checkpoint:
        parser.error("The run report must name a checkpoint in its own directory.")

    config = report["config"]
    pgn = args.pgn or Path(config["pgn"])
    with pgn.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != report["pgn_sha256"]:
            parser.error("The PGN contents do not match the training run.")

    torch.set_num_threads(config["threads"])
    torch.manual_seed(config["seed"])
    baseline = PolicyValueNetwork()
    selected = load_checkpoint(args.run_dir / checkpoint)
    test = PgnPositionDataset(pgn, split="test", limit=config["limit"], seed=config["seed"])
    batches = DataLoader(test, batch_size=config["batch_size"])

    baseline_metrics = run_epoch(baseline, batches)
    selected_metrics = run_epoch(selected, batches)
    results = {
        "split": "test",
        "checkpoint": checkpoint,
        "pgn_sha256": report["pgn_sha256"],
        "untrained": asdict(baseline_metrics),
        "trained": asdict(selected_metrics),
    }
    temporary = args.run_dir / "test-metrics.json.tmp"
    temporary.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.run_dir / "test-metrics.json")

    print(f"Reserved test split: {selected_metrics.positions} positions")
    print(f"{'Model':<14}{'Total':>10}{'Policy':>10}{'Value':>10}{'Move acc.':>10}")
    for label, metrics in (("Untrained", baseline_metrics), ("Checkpoint", selected_metrics)):
        print(
            f"{label:<14}{metrics.total_loss:>10.4f}{metrics.policy_loss:>10.4f}"
            f"{metrics.value_loss:>10.4f}{metrics.move_accuracy:>10.2%}"
        )


if __name__ == "__main__":
    main()
