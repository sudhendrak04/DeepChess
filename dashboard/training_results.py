"""Display saved training and evaluation results."""

import json
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st


LOSS_LABELS = {
    "total_loss": "Total loss",
    "policy_loss": "Move prediction loss",
    "value_loss": "Game result loss",
}


def plot_history(epochs: list[dict], metric: str, label: str) -> None:
    figure = go.Figure()
    accuracy = metric == "move_accuracy"
    for split, name, color in (
        ("train", "Training", "#31856c"),
        ("validation", "Validation", "#637fe8"),
    ):
        points = [row for row in epochs if split in row]
        if points:
            figure.add_scatter(
                x=[row["epoch"] for row in points],
                y=[row[split][metric] for row in points],
                mode="lines+markers",
                name=name,
                line={"color": color},
                hovertemplate="%{y:.2%}<extra>%{fullData.name}</extra>" if accuracy else None,
            )
    figure.update_layout(
        height=285,
        margin={"l": 15, "r": 15, "t": 15, "b": 20},
        xaxis={"title": "Training pass", "dtick": 1},
        yaxis={"title": label, "tickformat": ".0%" if accuracy else None},
        legend={"orientation": "h", "y": 1.12},
        hovermode="x unified",
    )
    st.plotly_chart(figure, key=f"history-{metric}")


def show_training_results(results_root: Path) -> None:
    st.title("Training Results")
    reports = sorted(results_root.glob("*/metrics.json"))
    if not reports:
        st.info("No saved training runs yet. Run the training command with --output-dir to create one.")
        return

    report_path = st.selectbox("Run", reports, format_func=lambda path: path.parent.name)
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        st.error(f"Could not read the training report. {error}")
        return
    epochs = report["epochs"]
    checkpoint = report["best_checkpoint"]
    st.caption("Pass 0 is the model before training. Validation uses separate games at every pass.")
    if checkpoint is not None:
        st.markdown(f"**Selected checkpoint** · `{checkpoint}`")

    st.subheader("Loss")
    metric = st.selectbox("Loss to display", list(LOSS_LABELS), format_func=LOSS_LABELS.__getitem__)
    plot_history(epochs, metric, LOSS_LABELS[metric])
    st.caption("Lower loss means the predictions were closer to their targets.")

    st.subheader("Move accuracy")
    plot_history(epochs, "move_accuracy", "Move accuracy")
    st.caption("The percentage of positions where the top legal move matched the recorded move.")

    test_path = report_path.with_name("test-metrics.json")
    if test_path.is_file():
        st.subheader("Reserved test games")
        try:
            test = json.loads(test_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            st.warning(f"Could not read the test report. {error}")
            return
        if test.get("checkpoint") != checkpoint or test.get("pgn_sha256") != report["pgn_sha256"]:
            st.warning("The test report belongs to a different checkpoint or data file.")
            return
        st.table([
            {
                "Model": label,
                "Positions": test[key]["positions"],
                "Move accuracy": f"{test[key]['move_accuracy']:.2%}",
                "Total loss": f"{test[key]['total_loss']:.4f}",
            }
            for label, key in (("Untrained", "untrained"), ("Selected checkpoint", "trained"))
        ])

    with st.expander("Run settings and duration"):
        config = report["config"]
        st.write(f"PGN record limit {config['limit']} · Batch size {config['batch_size']} · Split seed {config['seed']}")
        st.write(f"Learning rate {config['learning_rate']}")
        durations = [
            {"Training pass": row["epoch"], "Seconds": round(row["seconds"], 2)}
            for row in epochs if "seconds" in row
        ]
        if durations:
            st.table(durations)


if __name__ == "__main__":
    show_training_results(Path(__file__).resolve().parents[1] / "results")
