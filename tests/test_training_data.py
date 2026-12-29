from io import StringIO

import chess.pgn
import numpy as np
import pytest

from deepchess.board import create_board, play_move
from deepchess.encoding import encode_board
from deepchess.move_encoding import decode_move, legal_move_mask
from deepchess.training_data import assign_game_split, examples_from_game, examples_from_games, read_pgn_games


def parse_pgn(text):
    game = chess.pgn.read_game(StringIO(text))
    assert game is not None
    return game


@pytest.mark.parametrize(
    ("result", "expected"),
    [("1-0", [1.0, -1.0, 1.0]), ("0-1", [-1.0, 1.0, -1.0]), ("1/2-1/2", [0.0, 0.0, 0.0])],
)
def test_examples_use_the_board_before_each_mainline_move(result, expected):
    game = parse_pgn(f"1. e4 (1. d4 d5) e5 2. Nf3 {result}")
    examples = list(examples_from_game(game))
    board = create_board()

    assert [decode_move(example.move_index).uci() for example in examples] == [
        "e2e4", "e7e5", "g1f3"
    ]
    assert [example.value for example in examples] == expected
    for example in examples:
        np.testing.assert_array_equal(example.position, encode_board(board))
        np.testing.assert_array_equal(example.legal_mask, legal_move_mask(board))
        assert example.legal_mask[example.move_index]
        play_move(board, decode_move(example.move_index).uci())


def test_game_without_result_has_no_supervised_examples():
    assert list(examples_from_game(parse_pgn("1. e4 e5 *"))) == []


def test_game_with_parse_errors_is_rejected():
    game = parse_pgn("1. e4 e5 1-0")
    game.errors.append(ValueError("test parser error"))

    with pytest.raises(ValueError, match="parsing errors"):
        list(examples_from_game(game))


def test_examples_respect_a_custom_pgn_starting_position():
    game = parse_pgn(
        '[SetUp "1"]\n[FEN "7k/P7/8/8/8/8/8/7K w - - 0 1"]\n\n1. a8=N 1/2-1/2'
    )
    example, = examples_from_game(game)
    assert decode_move(example.move_index).uci() == "a7a8n"
    assert example.position[0, 1, 0] == 1
    assert example.value == 0.0


def test_duplicate_games_stay_in_the_same_split_without_using_metadata():
    original = parse_pgn("1. e4 e5 2. Nf3 1-0")
    copy = parse_pgn(
        '[White "Different name"]\n\n1. e4 {A note} (1. d4 d5) e5 2. Nf3 0-1'
    )
    assert original.headers["Result"] != copy.headers["Result"]

    for seed in (7, 21, 99):
        assert assign_game_split(original, seed=seed) == assign_game_split(copy, seed=seed)


def test_game_assignments_are_repeatable_and_cover_all_three_splits():
    board = create_board()
    games = []
    for white_move in list(board.legal_moves):
        board.push(white_move)
        for black_move in list(board.legal_moves):
            game = chess.pgn.Game()
            game.add_line([white_move, black_move])
            games.append(game)
        board.pop()

    assignments = [assign_game_split(game) for game in games]

    assert set(assignments) == {"train", "validation", "test"}
    assert [assign_game_split(game) for game in reversed(games)] == assignments[::-1]
    assert [assign_game_split(game, seed=21) for game in games] != assignments


def test_split_iterator_replays_only_its_assigned_games():
    games = [
        parse_pgn("1. e4 e5 1-0"),
        parse_pgn("1. d4 d5 0-1"),
        parse_pgn("1. c4 c5 1/2-1/2"),
    ]
    expected_pairs = [("e2e4", "e7e5"), ("d2d4", "d7d5"), ("c2c4", "c7c5")]
    assert len({assign_game_split(game, seed=21) for game in games}) > 1

    for split in ("train", "validation", "test"):
        expected = [
            move
            for game, pair in zip(games, expected_pairs)
            if assign_game_split(game, seed=21) == split
            for move in pair
        ]
        actual = [
            decode_move(example.move_index).uci()
            for example in examples_from_games(games, split=split, seed=21)
        ]
        assert actual == expected


def test_pgn_reader_stops_at_limit_without_consuming_the_next_game():
    source = StringIO("1. e4 1-0\n\n1. d4 0-1\n")
    first, = read_pgn_games(source, limit=1)
    second, = read_pgn_games(source, limit=2)

    assert first.headers["Result"] == "1-0"
    assert second.headers["Result"] == "0-1"
    assert list(read_pgn_games(source, limit=1)) == []
