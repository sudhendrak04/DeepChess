from pathlib import Path

import chess
import pytest

from deepchess.board import create_board

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def test_board_click_updates_piece_turn_and_displayed_history():
    app = AppTest.from_file(str(APP)).run()

    assert not app.exception
    assert len([button for button in app.button if (button.key or "").startswith("square-")]) == 64
    assert app.button(key="square-e2").label == "**♙** e2"

    app.button(key="square-e2").click().run()
    app.button(key="square-e4").click().run()

    assert not app.exception
    assert app.button(key="square-e2").label == "e2"
    assert app.button(key="square-e4").label == "**♙** e4"
    assert app.button(key="square-e2").proto.help == "Previous move"
    assert app.button(key="square-e4").proto.help == "Previous move"
    assert app.session_state["board"].turn == chess.BLACK
    assert app.markdown[0].value == "**Black to move**"
    assert app.markdown[-1].value == "1. e4"


def test_clicking_an_illegal_destination_preserves_the_board():
    app = AppTest.from_file(str(APP)).run()
    app.button(key="square-e2").click().run()
    app.button(key="square-e5").click().run()

    assert not app.exception
    assert app.session_state["board"].fen() == chess.STARTING_FEN
    assert not app.session_state["board"].move_stack


def test_promotion_waits_for_a_piece_choice():
    app = AppTest.from_file(str(APP)).run()
    app.session_state["board"] = create_board("7k/P7/8/8/8/8/8/7K w - - 0 1")
    app.run()

    app.button(key="square-a7").click().run()
    app.button(key="square-a8").click().run()

    assert app.button(key="square-a7").label == "**♙** a7"
    assert {
        button.label for button in app.button if (button.key or "").startswith("promote-")
    } == {"Queen", "Rook", "Bishop", "Knight"}
    app.button(key="promote-knight").click().run()

    assert not app.exception
    assert app.button(key="square-a8").label == "**♘** a8"
    assert app.session_state["board"].peek().uci() == "a7a8n"


def test_restart_clears_position_history_and_selection():
    app = AppTest.from_file(str(APP)).run()
    app.button(key="square-e2").click().run()
    app.button(key="square-e4").click().run()
    app.button(key="square-e7").click().run()

    app.button(key="restart").click().run()

    assert not app.exception
    assert app.session_state["board"].fen() == chess.STARTING_FEN
    assert not app.session_state["board"].move_stack
    assert app.session_state["selected"] is None
    assert app.button(key="square-e2").label == "**♙** e2"


def test_undo_restores_turn_position_and_previous_move_history():
    app = AppTest.from_file(str(APP)).run()
    assert app.button(key="undo").proto.disabled
    for square in ("e2", "e4", "e7", "e5", "g1"):
        app.button(key=f"square-{square}").click().run()

    app.button(key="undo").click().run()

    assert not app.exception
    assert app.button(key="square-e7").label == "**♟** e7"
    assert app.button(key="square-e5").label == "e5"
    assert not app.button(key="square-e5").proto.help
    assert app.button(key="square-e4").proto.help == "Previous move"
    assert app.session_state["selected"] is None
    assert app.session_state["board"].turn == chess.BLACK
    assert [move.uci() for move in app.session_state["board"].move_stack] == ["e2e4"]
    assert app.markdown[-1].value == "1. e4"


def test_loading_fen_renders_a_new_position_and_clears_history():
    app = AppTest.from_file(str(APP)).run()
    for square in ("e2", "e4", "e7"):
        app.button(key=f"square-{square}").click().run()

    fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
    app.text_input(key="fen_input").set_value(f"  {fen}  ")
    app.button(key="load-fen").click().run()

    assert not app.exception
    assert not app.error
    assert app.button(key="square-f3").label == "**♘** f3"
    assert app.button(key="square-g1").label == "g1"
    assert not app.button(key="square-e4").proto.help
    assert app.session_state["board"].fen() == fen
    assert app.session_state["board"].turn == chess.BLACK
    assert app.session_state["selected"] is None
    assert app.button(key="undo").proto.disabled
    assert app.code[0].value == fen


def test_invalid_fen_keeps_game_and_move_history():
    app = AppTest.from_file(str(APP)).run()
    for square in ("e2", "e4"):
        app.button(key=f"square-{square}").click().run()
    fen_before = app.code[0].value

    app.text_input(key="fen_input").set_value("8/8/8/8/8/8/8/8 w - - 0 1")
    app.button(key="load-fen").click().run()

    assert not app.exception
    assert app.error[0].value.startswith("Could not load FEN.")
    assert app.code[0].value == fen_before
    assert app.button(key="square-e4").label == "**♙** e4"
    assert [move.uci() for move in app.session_state["board"].move_stack] == ["e2e4"]


def test_check_highlights_king_until_the_check_is_resolved():
    app = AppTest.from_file(str(APP)).run()
    app.text_input(key="fen_input").set_value("4k3/8/8/8/8/8/8/K3R3 b - - 0 1")
    app.button(key="load-fen").click().run()

    assert app.markdown[0].value == "**Black to move** · Check"
    assert app.button(key="square-e8").proto.help == "King in check"

    app.button(key="square-e8").click().run()
    app.button(key="square-d8").click().run()

    assert not app.exception
    assert app.markdown[0].value == "**White to move**"
    assert app.button(key="square-e8").proto.help == "Previous move"
    assert app.button(key="square-d8").proto.help == "Previous move"
