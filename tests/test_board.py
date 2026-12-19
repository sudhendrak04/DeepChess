import chess
import pytest

from deepchess.board import create_board


def test_starting_board_has_twenty_legal_moves():
    board = create_board()

    assert board.fen() == chess.STARTING_FEN
    assert board.legal_moves.count() == 20
    assert chess.Move.from_uci("e2e4") in board.legal_moves
    assert chess.Move.from_uci("e2e5") not in board.legal_moves


def test_load_fen_preserves_position_and_side_to_move():
    fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"

    board = create_board(fen)

    assert board.fen() == fen
    assert board.turn == chess.BLACK
    assert board.piece_at(chess.F3) == chess.Piece(chess.KNIGHT, chess.WHITE)
    assert chess.Move.from_uci("g8f6") in board.legal_moves


@pytest.mark.parametrize(
    "fen",
    ["invalid", "8/8/8/8/8/8/8/8 w - - 0 1"],
    ids=["malformed-fen", "missing-kings"],
)
def test_invalid_fen_raises_value_error(fen):
    with pytest.raises(ValueError):
        create_board(fen)


def test_legal_moves_exclude_rook_move_that_exposes_king():
    board = create_board("4r1k1/8/8/8/8/8/4R3/4K3 w - - 0 1")
    sideways = chess.Move.from_uci("e2d2")

    assert sideways in board.pseudo_legal_moves
    assert sideways not in board.legal_moves
    assert chess.Move.from_uci("e2e3") in board.legal_moves
