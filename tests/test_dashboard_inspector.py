import json
from pathlib import Path

import pytest

from deepchess.board import create_board

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
pytest.importorskip("torch")
pytest.importorskip("plotly")
DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard"


def test_inspector_reads_current_position_and_updates_feature_map():
    app = AppTest.from_file(str(DASHBOARD / "app.py"), default_timeout=15).run()
    app.button(key="square-e2").click().run()
    app.button(key="square-e4").click().run()
    app.switch_page("network_inspector.py").run()

    assert not app.exception
    assert app.metric[0].label == "Position value for Black to move"
    assert len(app.table[0].value) == 5
    assert len(app.dataframe[0].value) == 15

    app.selectbox[1].select(2).run()
    assert not app.exception
    assert app.selectbox[1].value == 2
    trace = json.loads(app.get("plotly_chart")[0].proto.spec)["data"][0]
    assert len(trace["z"]) == 8
    assert all(len(row) == 8 for row in trace["z"])
    assert trace["customdata"][0][0] == "a8"


def test_inspector_omits_move_rankings_after_game_end():
    app = AppTest.from_file(str(DASHBOARD / "network_inspector.py"), default_timeout=15)
    app.session_state["board"] = create_board("7k/8/8/8/8/8/8/K7 w - - 0 1")
    app.run()

    assert not app.exception
    assert not app.table
    assert any("no moves to rank" in caption.value for caption in app.caption)
