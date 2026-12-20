"""Construct, play, and evaluate the outcome of standard chess games."""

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


def game_outcome(board: chess.Board, *, claim_draw: bool = False) -> chess.Outcome | None:
    """Report how a game ended, or return None while play can continue.

    With claim_draw=True, also report a draw the side to move can claim.
    """
    return board.outcome(claim_draw=claim_draw)


def play_move(board: chess.Board, uci: str) -> chess.Move:
    """Apply a legal UCI move in place and return it.

    Raise ValueError before changing the board if the game has ended
    or the move is malformed, illegal in this position, or a null move.
    """
    if game_outcome(board) is not None:
        raise chess.IllegalMoveError("The game has already ended.")

    move = board.parse_uci(uci)
    if move == chess.Move.null():
        raise chess.IllegalMoveError("A player cannot skip their turn.")
    board.push(move)
    return move
