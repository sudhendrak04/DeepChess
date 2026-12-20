import chess
import numpy as np

from deepchess.board import create_board, play_move
from deepchess.encoding import encode_board


def test_starting_position_piece_planes_follow_fen_orientation():
    planes = encode_board(create_board())

    assert planes.shape == (19, 8, 8)
    assert planes.dtype == np.float32
    np.testing.assert_array_equal(
        planes[:12].sum(axis=(1, 2)), [8, 2, 2, 2, 1, 1] * 2
    )
    assert planes[0, 6, 4] == 1  # White pawn on e2.
    assert planes[3, 7, 7] == 1  # White rook on h1.
    assert planes[9, 0, 0] == 1  # Black rook on a8.
    assert planes[11, 0, 4] == 1  # Black king on e8.
    assert not planes[:12, 4, 4].any()  # e4 is empty.
    assert planes[12:17].all()  # White to move, all castling rights.
    assert not planes[17:].any()


def test_turn_castling_and_halfmove_planes_cover_the_board():
    board = create_board("r3k2r/8/8/8/8/8/8/R3K2R b Kq - 75 38")
    planes = encode_board(board)

    for index, expected in enumerate([0, 1, 0, 0, 1], start=12):
        assert np.all(planes[index] == expected)
    assert np.all(planes[18] == 0.5)


def test_encoder_marks_legal_en_passant_without_changing_game_history():
    board = create_board()
    for uci in ("e2e4", "a7a6", "e4e5", "d7d5"):
        play_move(board, uci)
    position_before = board.fen()
    moves_before = board.move_stack.copy()

    planes = encode_board(board)

    assert planes[17, 2, 3] == 1  # d6 is rank 6, file d.
    assert planes[17].sum() == 1
    assert board.fen() == position_before
    assert board.move_stack == moves_before


def test_encoder_skips_en_passant_target_when_capturing_pawn_is_pinned():
    board = create_board("4r2k/8/8/3pP3/8/8/8/4K3 w - d6 0 3")
    assert board.ep_square == chess.D6

    assert not encode_board(board)[17].any()


def test_encoder_caps_the_halfmove_plane_at_one():
    board = create_board("7k/8/8/8/8/8/R7/K7 w - - 180 91")

    assert np.all(encode_board(board)[18] == 1)
