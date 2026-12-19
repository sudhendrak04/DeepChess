# DeepChess

DeepChess is a learning project to build a neural chess engine in Python. A small PyTorch convolutional network will suggest legal moves and estimate game outcomes. Monte Carlo Tree Search will use both predictions to explore candidate moves. The Streamlit dashboard will let you play the engine, watch models play each other, and inspect predictions, activations, search, and saved games.

DeepChess currently loads and validates standard chess positions and exposes their legal moves through python-chess.

## Try the board

In a Python 3.11 or newer virtual environment, install the project and run the tests.

```shell
python -m pip install -e ".[test]"
python -m pytest
```

```python
from deepchess.board import create_board

board = create_board()
print(board)
print(board.legal_moves.count())  # 20
print(sorted(move.uci() for move in board.legal_moves))
```

## Project documentation

- [Proposed architecture](docs/ARCHITECTURE.md)
