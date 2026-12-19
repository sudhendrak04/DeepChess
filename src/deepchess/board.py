"""Construct validated standard chess positions."""

import chess


def create_board(fen: str | None = None) -> chess.Board:
    """Return a fresh standard chess board, optionally loaded from FEN.

    Raise ValueError if the FEN cannot be parsed or the position fails
    python-chess's basic validity checks.
    """
    board = chess.Board(fen) if fen is not None else chess.Board()
    if not board.is_valid():
        raise ValueError(f"Invalid standard chess position: {board.status().name}")
    return board
