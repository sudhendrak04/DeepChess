"""Map standard chess moves to fixed policy indices."""

from collections.abc import Iterator

import chess
import numpy as np
from numpy.typing import NDArray

from deepchess.board import game_outcome


def _promotion_moves() -> Iterator[str]:
    # Generate Black's promotions from rank 2 first, then White's from rank 7.
    for from_rank, to_rank in ((1, 0), (6, 7)):
        for from_file in range(8):
            origin = chess.square_name(chess.square(from_file, from_rank))
            # A pawn can promote straight ahead or capture on an adjacent file.
            for to_file in range(max(0, from_file - 1), min(8, from_file + 2)):
                destination = chess.square_name(chess.square(to_file, to_rank))
                for piece in "qrbn":
                    yield f"{origin}{destination}{piece}"


_ORDINARY_MOVES = tuple(
    f"{origin}{destination}"
    for origin in chess.SQUARE_NAMES
    for destination in chess.SQUARE_NAMES
    if origin != destination
)
_MOVES = _ORDINARY_MOVES + tuple(_promotion_moves())
_MOVE_INDICES = {uci: index for index, uci in enumerate(_MOVES)}
MOVE_COUNT = len(_MOVES)


def encode_move(move: chess.Move) -> int:
    """Return the policy index for a move, independent of board legality."""
    uci = move.uci()
    try:
        return _MOVE_INDICES[uci]
    except KeyError:
        raise ValueError(f"Move {uci!r} has no standard chess policy index.") from None


def decode_move(index: int) -> chess.Move:
    """Return the move represented by an index in the policy output."""
    if not 0 <= index < MOVE_COUNT:
        raise ValueError(f"Move index {index} is outside [0, {MOVE_COUNT}).")
    return chess.Move.from_uci(_MOVES[index])


def legal_move_mask(board: chess.Board) -> NDArray[np.bool_]:
    """Mark playable move indices with True. Ended games have no playable indices."""
    mask = np.zeros(MOVE_COUNT, dtype=np.bool_)
    if game_outcome(board) is None:
        for move in board.legal_moves:
            mask[encode_move(move)] = True
    return mask
