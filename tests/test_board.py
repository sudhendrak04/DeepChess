import chess
import pytest

from deepchess.board import create_board, game_outcome, play_move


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


def test_play_move_updates_pieces_turn_and_history():
    board = create_board()

    move = play_move(board, "e2e4")

    assert move.uci() == "e2e4"
    assert board.piece_at(chess.E2) is None
    assert board.piece_at(chess.E4) == chess.Piece(chess.PAWN, chess.WHITE)
    assert board.turn == chess.BLACK
    assert board.move_stack == [move]


@pytest.mark.parametrize(
    ("uci", "expected_error"),
    [
        ("e9e5", chess.InvalidMoveError),
        ("e7e4", chess.IllegalMoveError),
        ("0000", chess.IllegalMoveError),
    ],
    ids=["malformed-uci", "illegal-move", "null-move"],
)
def test_rejected_move_preserves_position_and_history(uci, expected_error):
    board = create_board()
    first_move = play_move(board, "e2e4")
    position_before = board.fen(en_passant="fen")

    with pytest.raises(expected_error):
        play_move(board, uci)

    assert board.fen(en_passant="fen") == position_before
    assert board.move_stack == [first_move]


@pytest.mark.parametrize(
    ("uci", "king_square", "rook_from", "rook_to"),
    [
        ("e1g1", chess.G1, chess.H1, chess.F1),
        ("e1c1", chess.C1, chess.A1, chess.D1),
    ],
    ids=["kingside", "queenside"],
)
def test_castling_moves_king_and_rook_and_removes_castling_rights(
    uci, king_square, rook_from, rook_to
):
    board = create_board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")

    move = play_move(board, uci)

    assert board.piece_at(chess.E1) is None
    assert board.piece_at(rook_from) is None
    assert board.piece_at(king_square) == chess.Piece(chess.KING, chess.WHITE)
    assert board.piece_at(rook_to) == chess.Piece(chess.ROOK, chess.WHITE)
    assert not board.has_castling_rights(chess.WHITE)
    assert board.has_castling_rights(chess.BLACK)
    assert board.move_stack == [move]


def test_castling_through_an_attacked_square_is_illegal():
    board = create_board("4kr2/8/8/8/8/8/8/4K2R w K - 0 1")

    with pytest.raises(chess.IllegalMoveError):
        play_move(board, "e1g1")


def test_en_passant_removes_the_captured_pawn_from_a_different_square():
    board = create_board()
    for uci in ("e2e4", "a7a6", "e4e5", "d7d5"):
        play_move(board, uci)

    play_move(board, "e5d6")

    assert board.piece_at(chess.E5) is None
    assert board.piece_at(chess.D5) is None
    assert board.piece_at(chess.D6) == chess.Piece(chess.PAWN, chess.WHITE)


def test_en_passant_expires_when_the_immediate_reply_is_another_move():
    board = create_board()
    for uci in ("e2e4", "a7a6", "e4e5", "d7d5", "g1f3", "a6a5"):
        play_move(board, uci)

    with pytest.raises(chess.IllegalMoveError):
        play_move(board, "e5d6")


@pytest.mark.parametrize(
    ("suffix", "piece_type"),
    [("q", chess.QUEEN), ("r", chess.ROOK), ("b", chess.BISHOP), ("n", chess.KNIGHT)],
    ids=["queen", "rook", "bishop", "knight"],
)
def test_promotion_uses_the_requested_piece(suffix, piece_type):
    board = create_board("7k/P7/8/8/8/8/8/7K w - - 0 1")

    move = play_move(board, f"a7a8{suffix}")

    assert board.piece_at(chess.A7) is None
    assert board.piece_at(chess.A8) == chess.Piece(piece_type, chess.WHITE)
    assert move.promotion == piece_type


def test_promotion_requires_a_piece_choice():
    board = create_board("7k/P7/8/8/8/8/8/7K w - - 0 1")

    with pytest.raises(chess.IllegalMoveError):
        play_move(board, "a7a8")


def test_game_outcome_reports_checkmate_and_winner():
    board = create_board()
    assert game_outcome(board) is None

    for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
        play_move(board, uci)

    assert game_outcome(board) == chess.Outcome(chess.Termination.CHECKMATE, chess.BLACK)


@pytest.mark.parametrize(
    ("fen", "termination"),
    [
        ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", chess.Termination.STALEMATE),
        ("7k/8/8/8/8/8/8/K7 w - - 0 1", chess.Termination.INSUFFICIENT_MATERIAL),
        ("7k/8/8/8/8/8/R7/K7 w - - 150 76", chess.Termination.SEVENTYFIVE_MOVES),
    ],
    ids=["stalemate", "insufficient-material", "seventy-five-move-rule"],
)
def test_game_outcome_reports_automatic_draws(fen, termination):
    board = create_board(fen)

    assert game_outcome(board) == chess.Outcome(termination, None)


def test_play_move_rejects_moves_after_an_automatic_draw():
    board = create_board("7k/8/8/8/8/8/8/K7 w - - 0 1")
    assert chess.Move.from_uci("a1a2") in board.legal_moves
    position_before = board.fen()

    with pytest.raises(chess.IllegalMoveError, match="already ended"):
        play_move(board, "a1a2")

    assert board.fen() == position_before
    assert not board.move_stack


def test_fifty_move_draw_requires_a_claim():
    board = create_board("7k/8/8/8/8/8/R7/K7 w - - 100 51")

    assert game_outcome(board) is None
    assert game_outcome(board, claim_draw=True) == chess.Outcome(
        chess.Termination.FIFTY_MOVES, None
    )
    play_move(board, "a2b2")


def test_threefold_repetition_can_be_claimed_and_fivefold_is_automatic():
    board = create_board()
    cycle = ("g1f3", "g8f6", "f3g1", "f6g8")
    for uci in cycle * 2:
        play_move(board, uci)

    assert game_outcome(board) is None
    assert game_outcome(board, claim_draw=True) == chess.Outcome(
        chess.Termination.THREEFOLD_REPETITION, None
    )

    for uci in cycle * 2:
        play_move(board, uci)

    assert game_outcome(board) == chess.Outcome(chess.Termination.FIVEFOLD_REPETITION, None)
