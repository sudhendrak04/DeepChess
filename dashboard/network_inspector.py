"""Show what the chess network computes for the current position."""

from importlib.util import find_spec

import chess
import plotly.graph_objects as go
import streamlit as st

from deepchess.board import create_board, game_outcome
from deepchess.move_encoding import encode_move

st.title("Network Inspector")
if find_spec("torch") is None:
    st.info("Install the model tools to open the inspector.")
    st.code('python -m pip install -e ".[dashboard,model]"', language="shell")
    st.stop()

from torch import nn

from deepchess.inspection import inspect_position
from deepchess.model import PolicyValueNetwork

st.caption("Untrained model · The scores use the network's starting weights.")

board = st.session_state.get("board")
if board is None:
    board = create_board()

if "inspector_model" not in st.session_state:
    st.session_state.inspector_model = PolicyValueNetwork().eval()
model = st.session_state.inspector_model

with st.expander("Position being inspected"):
    st.code(board.fen(en_passant="fen"), language=None, wrap_lines=True)
    st.caption("To change this position, play a move or load a FEN on the Play page.")

convolutions = {
    name: layer.out_channels
    for name, layer in model.named_modules()
    if isinstance(layer, nn.Conv2d)
}
st.subheader("Feature map")
layer_name = st.selectbox("Convolution layer", list(convolutions), index=1)
channel_number = st.selectbox("Channel", range(1, convolutions[layer_name] + 1))
inspection = inspect_position(model, board, feature_layer=layer_name, channel=channel_number - 1)

heatmap = go.Figure(go.Heatmap(
    x=list(range(1, 9)),
    y=list(range(8, 0, -1)),
    z=inspection.feature_map.tolist(),
    customdata=[[f"{file}{rank}" for file in chess.FILE_NAMES] for rank in range(8, 0, -1)],
    colorscale="RdBu_r",
    zmid=0,
    hovertemplate="%{customdata} · %{z:.4f}<extra></extra>",
    colorbar={"title": "Response"},
))
heatmap.update_layout(
    height=430,
    margin={"l": 40, "r": 30, "b": 35, "t": 20},
    xaxis={"tickmode": "array", "tickvals": list(range(1, 9)), "ticktext": list(chess.FILE_NAMES)},
    yaxis={"scaleanchor": "x", "tick0": 1, "dtick": 1},
)
st.plotly_chart(heatmap, key="activation-map")
st.caption("Each square shows this filter's response. Explaining a move would require checking how the prediction changes when the input changes.")

st.subheader("Model outputs")
turn = "White" if board.turn == chess.WHITE else "Black"
st.metric(f"Position value for {turn} to move", f"{inspection.value:+.3f}")
st.caption("The value scale runs from −1 for a loss, through 0 for a draw, to +1 for a win.")

if game_outcome(board) is None:
    st.markdown("**Top legal moves**")
    scored_moves = [
        (move, inspection.probabilities[encode_move(move)].item())
        for move in board.legal_moves
    ]
    scored_moves.sort(key=lambda entry: entry[1], reverse=True)
    st.table([
        {"Move": board.san(move), "Probability": f"{probability:.2%}"}
        for move, probability in scored_moves[:5]
    ])
else:
    st.caption("The game has ended. There are no moves to rank.")

with st.expander("Layer shapes and parameter counts"):
    st.caption("Shapes list the dimensions in order. For a board grid, that means positions, channels, rows, and columns.")
    st.caption("Parameters are weights and biases that training can change.")
    st.dataframe([
        {
            "Layer": layer.name,
            "Type": layer.kind,
            "Input shape": str(layer.input_shape),
            "Output shape": str(layer.output_shape),
            "Parameters": layer.parameter_count,
        }
        for layer in inspection.layers
    ], hide_index=True)
