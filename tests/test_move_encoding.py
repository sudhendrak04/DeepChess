import chess
import numpy as np
import pytest

from deepchess.board import create_board
from deepchess.move_encoding import MOVE_COUNT, decode_move, encode_move, legal_move_mask


def test_move_indices_are_stable_unique_and_reversible():
    assert MOVE_COUNT == 4208
    assert encode_move(chess.Move.from_uci("e2e4")) == 783
    assert decode_move(4032).uci() == "a2a1q"
    assert decode_move(MOVE_COUNT - 1).uci() == "h7h8n"
    assert [encode_move(decode_move(index)) for index in range(MOVE_COUNT)] == list(
        range(MOVE_COUNT)
    )


@pytest.mark.parametrize("index", [-1, MOVE_COUNT])
def test_invalid_move_index_is_rejected(index):
    with pytest.raises(ValueError):
        decode_move(index)


def test_null_move_has_no_index():
    with pytest.raises(ValueError):
        encode_move(chess.Move.null())


def test_starting_mask_marks_exactly_the_twenty_opening_moves():
    board = create_board()
    mask = legal_move_mask(board)

    assert mask.shape == (MOVE_COUNT,)
    assert mask.dtype == np.bool_
    assert mask.sum() == 20
    assert {decode_move(index) for index in np.flatnonzero(mask)} == set(board.legal_moves)


@pytest.mark.parametrize(
    ("fen", "expected_moves"),
    [
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", ("e1g1", "e1c1")),
        ("7k/8/8/3pP3/8/8/8/K7 w - d6 0 3", ("e5d6",)),
        ("7k/P7/8/8/8/8/8/7K w - - 0 1", ("a7a8q", "a7a8r", "a7a8b", "a7a8n")),
        ("7k/8/8/8/8/8/1p6/R6K b - - 0 1", ("b2a1q", "b2a1r", "b2a1b", "b2a1n")),
    ],
    ids=["castling", "en-passant", "white-promotion", "black-capture-promotion"],
)
def test_special_moves_have_distinct_playable_indices(fen, expected_moves):
    mask = legal_move_mask(create_board(fen))
    indices = {encode_move(chess.Move.from_uci(uci)) for uci in expected_moves}

    assert len(indices) == len(expected_moves)
    assert all(mask[index] for index in indices)


def test_ended_game_has_no_playable_indices():
    board = create_board("7k/8/8/8/8/8/8/K7 w - - 0 1")
    assert board.legal_moves.count() > 0

    assert not legal_move_mask(board).any()
