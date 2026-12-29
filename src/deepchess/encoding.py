"""Convert chess positions to channel-first numerical arrays."""

import chess
import numpy as np
from numpy.typing import NDArray


BOARD_CHANNELS = 19


def _board_coordinates(square: chess.Square) -> tuple[int, int]:
    """Return the array row and column measured from a8."""
    return 7 - chess.square_rank(square), chess.square_file(square)


def encode_board(board: chess.Board) -> NDArray[np.float32]:
    """Encode the current position as a (19, 8, 8) float32 array.

    Planes 0–5 contain White's pieces in pawn-to-king order, and
    planes 6–11 contain Black's pieces in the same order. Plane 12 is
    1 for White to move. Planes 13–16 are the castling flags K, Q, k, q.
    Plane 17 marks a legal en passant target. Plane 18 contains the
    halfmove clock divided by 150 and capped at 1.
    """
    planes = np.zeros((BOARD_CHANNELS, 8, 8), dtype=np.float32)

    for square, piece in board.piece_map().items():
        color_offset = 0 if piece.color == chess.WHITE else 6
        piece_plane = color_offset + piece.piece_type - 1
        row, column = _board_coordinates(square)
        planes[piece_plane, row, column] = 1

    planes[12].fill(board.turn == chess.WHITE)

    castling_rights = (
        board.has_kingside_castling_rights(chess.WHITE),
        board.has_queenside_castling_rights(chess.WHITE),
        board.has_kingside_castling_rights(chess.BLACK),
        board.has_queenside_castling_rights(chess.BLACK),
    )
    for plane, available in enumerate(castling_rights, start=13):
        planes[plane].fill(available)

    ep_square = board.ep_square
    if ep_square is not None and board.has_legal_en_passant():
        row, column = _board_coordinates(ep_square)
        planes[17, row, column] = 1

    planes[18].fill(min(board.halfmove_clock, 150) / 150)
    return planes
