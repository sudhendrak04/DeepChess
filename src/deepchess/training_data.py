"""Build supervised examples from standard chess PGN games."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal, TextIO

import chess
import chess.pgn
import numpy as np
from numpy.typing import NDArray

from deepchess.encoding import encode_board
from deepchess.move_encoding import encode_move, legal_move_mask


GameSplit = Literal["train", "validation", "test"]


@dataclass(frozen=True)
class TrainingExample:
    position: NDArray[np.float32]
    legal_mask: NDArray[np.bool_]
    move_index: int
    value: float


def read_pgn_games(source: TextIO, *, limit: int) -> Iterator[chess.pgn.Game]:
    """Read up to limit game records from an open PGN text stream."""
    if limit < 1:
        raise ValueError("The game limit must be at least one.")
    for _ in range(limit):
        game = chess.pgn.read_game(source)
        if game is None:
            return
        yield game


def assign_game_split(game: chess.pgn.Game, *, seed: int = 7) -> GameSplit:
    """Assign a game to an approximate 80/10/10 split by its starting state and moves."""
    start = game.board().epd()
    moves = " ".join(move.uci() for move in game.mainline_moves())
    # Use stable text instead of Python's process-dependent string hash.
    digest = sha256(f"{seed}\n{start}\n{moves}".encode("ascii")).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "validation"
    return "test"


def examples_from_games(
    games: Iterable[chess.pgn.Game], *, split: GameSplit, seed: int = 7
) -> Iterator[TrainingExample]:
    """Replay only games assigned to the requested split."""
    if split not in ("train", "validation", "test"):
        raise ValueError(f"Unknown game split: {split!r}.")
    for game in games:
        if assign_game_split(game, seed=seed) == split:
            yield from examples_from_game(game)


def examples_from_game(game: chess.pgn.Game) -> Iterator[TrainingExample]:
    """Yield one example before each recorded move in a game with a result."""
    if game.errors:
        raise ValueError("PGN has parsing errors.") from game.errors[0]

    result = game.headers["Result"]
    if result == "*":
        return
    white_values = {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0}
    if result not in white_values:
        raise ValueError(f"Unknown PGN result: {result!r}.")
    white_value = white_values[result]

    board = game.board()
    if type(board) is not chess.Board or board.chess960 or not board.is_valid():
        raise ValueError("PGN must start from a valid standard chess position.")

    for move in game.mainline_moves():
        mask = legal_move_mask(board)
        move_index = encode_move(move)
        if not mask[move_index]:
            raise ValueError(f"Recorded move {move.uci()} is unavailable at ply {board.ply() + 1}.")

        yield TrainingExample(
            position=encode_board(board),
            legal_mask=mask,
            move_index=move_index,
            value=white_value if board.turn == chess.WHITE or white_value == 0 else -white_value,
        )
        board.push(move)
