"""Demonstrate one Adam update on an illustrative chess training example."""

import chess
import torch

from deepchess.board import create_board
from deepchess.encoding import encode_board
from deepchess.losses import policy_value_loss
from deepchess.model import PolicyValueNetwork
from deepchess.move_encoding import encode_move, legal_move_mask


def main() -> None:
    torch.manual_seed(7)
    board = create_board()
    position = torch.from_numpy(encode_board(board)).unsqueeze(0)
    mask = torch.from_numpy(legal_move_mask(board)).unsqueeze(0)
    # Illustrative labels: White played e4 and eventually won.
    move_target = torch.tensor([encode_move(chess.Move.from_uci("e2e4"))])
    value_target = torch.tensor([1.0])

    model = PolicyValueNetwork()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    optimizer.zero_grad()
    logits, values = model(position)
    before = policy_value_loss(logits, values, mask, move_target, value_target)
    before.total.backward()
    optimizer.step()

    with torch.no_grad():
        logits, values = model(position)
        after = policy_value_loss(logits, values, mask, move_target, value_target)

    print("One Adam update on the same illustrative position")
    print("Loss      Before     After")
    print(f"Policy  {before.policy.item():8.6f} {after.policy.item():9.6f}")
    print(f"Value   {before.value.item():8.6f} {after.value.item():9.6f}")
    print(f"Total   {before.total.item():8.6f} {after.total.item():9.6f}")


if __name__ == "__main__":
    main()
