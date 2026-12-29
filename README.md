# DeepChess

DeepChess is a learning project to build a neural chess engine in Python. A small PyTorch convolutional network will suggest legal moves and estimate game outcomes. Monte Carlo Tree Search will use both predictions to explore candidate moves. The Streamlit dashboard will let you play the engine, watch models play each other, and inspect predictions, activations, search, and saved games.

DeepChess currently loads and validates standard chess positions, plays legal moves, reports game outcomes, and encodes positions as numerical feature planes.

## Play locally

In a Python 3.11 or newer virtual environment, install the dashboard and start Streamlit.

```shell
python -m pip install -e ".[dashboard,test]"
python -m streamlit run dashboard/app.py
```

Click a piece, then a highlighted destination. The previous move appears in blue, and a checked king appears in red. Two players take turns on the same board. Use **Undo** to take back the last move or **Position (FEN)** to copy the current position or load a new one.

Install `.[dashboard,model]` to open **Network Inspector** from the sidebar. It shows feature maps and move predictions for the current board using an untrained model.

## Try the Python API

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

## Try the untrained policy-value network

```shell
python -m pip install -e ".[model,test]"
```

```python
import torch

from deepchess.board import create_board
from deepchess.encoding import encode_board
from deepchess.model import PolicyValueNetwork
from deepchess.move_encoding import legal_move_mask
from deepchess.policy import legal_move_probabilities

board = create_board()
position = torch.from_numpy(encode_board(board)).unsqueeze(0)
mask = torch.from_numpy(legal_move_mask(board)).unsqueeze(0)
with torch.no_grad():
    logits, values = PolicyValueNetwork()(position)
    probabilities = legal_move_probabilities(logits, mask)
print(logits.shape)  # torch.Size([1, 4208])
print(values.shape)  # torch.Size([1])
print(probabilities.sum().item())  # approximately 1.0
```

To see how Adam updates the model on one illustrative position:

```shell
python scripts/adam_demo.py
```

To inspect an intermediate layer of the untrained model:

```python
from deepchess.board import create_board
from deepchess.inspection import inspect_position
from deepchess.model import PolicyValueNetwork

inspection = inspect_position(PolicyValueNetwork().eval(), create_board())
print(inspection.layers[0])
print(inspection.feature_map.shape)  # torch.Size([8, 8])
```

## Count a small PGN sample

Download the January 2013 standard rated archive from the [Lichess database](https://database.lichess.org/) and decompress it with Zstandard into `data/`. Then count the first 500 records.

```shell
python scripts/summarize_pgn.py data/lichess_db_standard_rated_2013-01.pgn --limit 500 --seed 7
```

The script reports the number of games and positions in each split. Each position corresponds to one recorded move.

With the model dependencies installed, use PyTorch's `DataLoader` to read a mini-batch.

```python
from torch.utils.data import DataLoader

from deepchess.batches import PgnPositionDataset

dataset = PgnPositionDataset("data/lichess_db_standard_rated_2013-01.pgn", split="train")
loader = DataLoader(dataset, batch_size=32)
for batch in loader:
    print(batch.positions.shape)  # torch.Size([32, 19, 8, 8])
    break
```

## Run a small training experiment

The command below runs two CPU training passes on the first 100 PGN records. It reports validation results before training and after each pass.

```shell
python scripts/train_supervised.py data/lichess_db_standard_rated_2013-01.pgn --limit 100 --epochs 2 --output-dir results/supervised-baseline
```

Move accuracy is the fraction of positions where the highest-scored legal move matches the recorded move.
Use a new output directory for each run. Its `metrics.json` file records the measurements and names the checkpoint with the lowest validation loss. The checkpoint contains model weights for evaluation.

After selecting a checkpoint, evaluate it on the reserved test games.

```shell
python scripts/evaluate_supervised.py results/supervised-baseline
```

The command compares the checkpoint with the untrained model and saves the results in `test-metrics.json`.

Open **Training Results** in the Streamlit sidebar to explore runs saved under `results/`. The charts show loss and move accuracy for training and validation. A matching test report appears separately.

## Project documentation

- [Proposed architecture](docs/ARCHITECTURE.md)
