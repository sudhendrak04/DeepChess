import json

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
pytest.importorskip("plotly")


def results_app(root):
    return AppTest.from_string(
        "from pathlib import Path\n"
        "from dashboard.training_results import show_training_results\n"
        f"show_training_results(Path({str(root)!r}))\n"
    ).run()


def test_training_dashboard_plots_saved_metrics_and_displays_reserved_results(tmp_path):
    run = tmp_path / "sample"
    run.mkdir()
    baseline = {"total_loss": 4.0, "policy_loss": 3.0, "value_loss": 1.0, "move_accuracy": 0.05}
    improved = {"total_loss": 3.5, "policy_loss": 2.8, "value_loss": 0.7, "move_accuracy": 0.1}
    report = {
        "config": {"limit": 100, "batch_size": 32, "seed": 7, "learning_rate": 0.001},
        "pgn_sha256": "source",
        "best_checkpoint": "epoch-001.pt",
        "epochs": [
            {"epoch": 0, "validation": baseline},
            {"epoch": 1, "train": improved, "validation": improved},
        ],
    }
    (run / "metrics.json").write_text(json.dumps(report), encoding="utf-8")
    (run / "test-metrics.json").write_text(json.dumps({
        "checkpoint": "epoch-001.pt",
        "pgn_sha256": "source",
        "untrained": {**baseline, "positions": 20},
        "trained": {**improved, "positions": 20},
    }), encoding="utf-8")

    app = results_app(tmp_path)
    assert not app.exception
    charts = app.get("plotly_chart")
    loss = json.loads(charts[0].proto.spec)["data"]
    assert loss[0]["x"] == [1]
    assert loss[1]["x"] == [0, 1]
    assert loss[1]["y"] == [4.0, 3.5]
    assert list(app.table[0].value["Move accuracy"]) == ["5.00%", "10.00%"]

    app.selectbox[1].select("value_loss").run()
    assert not app.exception
    loss = json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
    assert loss[1]["y"] == [1.0, 0.7]


def test_training_dashboard_handles_no_saved_runs(tmp_path):
    app = results_app(tmp_path)

    assert not app.exception
    assert "No saved training runs" in app.info[0].value
