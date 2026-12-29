"""Stream supervised PGN examples into PyTorch batches."""

from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor
from torch.utils.data import IterableDataset, get_worker_info

from deepchess.training_data import GameSplit, examples_from_games, read_pgn_games


class TrainingTensors(NamedTuple):
    positions: Tensor
    legal_masks: Tensor
    move_targets: Tensor
    value_targets: Tensor


class PgnPositionDataset(IterableDataset[TrainingTensors]):
    """Read positions for one split in PGN order on each pass."""

    def __init__(
        self, path: str | Path, *, split: GameSplit, limit: int = 500, seed: int = 7
    ) -> None:
        super().__init__()
        self.path = Path(path)
        self.split = split
        self.limit = limit
        self.seed = seed

    def __iter__(self) -> Iterator[TrainingTensors]:
        if get_worker_info() is not None:
            raise RuntimeError("PgnPositionDataset requires DataLoader(num_workers=0).")

        with self.path.open(encoding="utf-8-sig") as source:
            games = read_pgn_games(source, limit=self.limit)
            for example in examples_from_games(games, split=self.split, seed=self.seed):
                yield TrainingTensors(
                    positions=torch.from_numpy(example.position),
                    legal_masks=torch.from_numpy(example.legal_mask),
                    move_targets=torch.tensor(example.move_index, dtype=torch.long),
                    value_targets=torch.tensor(example.value, dtype=torch.float32),
                )
