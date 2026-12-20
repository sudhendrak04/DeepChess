# DeepChess

DeepChess is a learning project to build a neural chess engine in Python. A small PyTorch convolutional network will suggest legal moves and estimate game outcomes. Monte Carlo Tree Search will use both predictions to explore candidate moves. The Streamlit dashboard will let you play the engine, watch models play each other, and inspect predictions, activations, search, and saved games.

DeepChess currently loads and validates standard chess positions, plays legal moves, reports game outcomes, and encodes positions as numerical feature planes.

## Try the board

In a Python 3.11 or newer virtual environment, install the project and run the tests.

```shell
python -m pip install -e ".[test]"
python -m pytest
```

```python
from deepchess.board import create_board, play_move
from deepchess.encoding import encode_board
from deepchess.move_encoding import legal_move_mask

board = create_board()
print(board.legal_moves.count())  # 20
print(legal_move_mask(board).sum())  # 20 playable policy indices

play_move(board, "e2e4")
print(board)
print([move.uci() for move in board.move_stack])  # ['e2e4']
print(encode_board(board).shape)  # (19, 8, 8)
```

## Project documentation

- [Proposed architecture](docs/ARCHITECTURE.md)
