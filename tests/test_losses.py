import math

import chess
import pytest

from deepchess.board import create_board
from deepchess.encoding import encode_board
from deepchess.move_encoding import MOVE_COUNT, encode_move, legal_move_mask

torch = pytest.importorskip("torch")

from deepchess.losses import policy_value_loss
from deepchess.model import PolicyValueNetwork


def test_loss_matches_hand_calculation_with_illegal_moves_masked():
    logits = torch.full((2, MOVE_COUNT), 1000.0)
    logits[:, :2] = 0.0
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[:, :2] = True

    loss = policy_value_loss(
        logits,
        torch.tensor([-0.5, 0.5]),
        mask,
        torch.tensor([0, 1]),
        torch.tensor([1.0, 0.0]),
    )

    torch.testing.assert_close(loss.policy, torch.tensor(math.log(2)))
    torch.testing.assert_close(loss.value, torch.tensor(1.25))
    torch.testing.assert_close(loss.total, torch.tensor(math.log(2) + 1.25))


@pytest.mark.parametrize("target", [-1, MOVE_COUNT, 1])
def test_loss_rejects_out_of_range_or_illegal_move_targets(target):
    logits = torch.zeros((1, MOVE_COUNT))
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[0, 0] = True

    with pytest.raises(ValueError, match="Move targets must|Each move target must"):
        policy_value_loss(
            logits, torch.zeros(1), mask, torch.tensor([target]), torch.zeros(1)
        )


def test_loss_rejects_an_ended_game_without_a_legal_target():
    board = create_board("7k/8/8/8/8/8/8/K7 w - - 0 1")
    mask = torch.from_numpy(legal_move_mask(board)).unsqueeze(0)

    with pytest.raises(ValueError, match="must be legal"):
        policy_value_loss(
            torch.zeros((1, MOVE_COUNT)), torch.zeros(1), mask, torch.tensor([0]), torch.zeros(1)
        )


@pytest.mark.parametrize("target", [1.1, float("nan")])
def test_loss_rejects_invalid_value_targets(target):
    logits = torch.zeros((1, MOVE_COUNT))
    mask = torch.ones_like(logits, dtype=torch.bool)

    with pytest.raises(ValueError, match="Value targets must be finite"):
        policy_value_loss(
            logits, torch.zeros(1), mask, torch.tensor([0]), torch.tensor([target])
        )


def test_combined_loss_backpropagates_through_both_heads_and_shared_layers():
    board = create_board()
    positions = torch.from_numpy(encode_board(board)).unsqueeze(0)
    mask = torch.from_numpy(legal_move_mask(board)).unsqueeze(0)
    move_target = torch.tensor([encode_move(chess.Move.from_uci("e2e4"))])
    model = PolicyValueNetwork()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.01)

    logits, values = model(positions)
    loss = policy_value_loss(logits, values, mask, move_target, torch.tensor([1.0]))
    loss.total.backward()

    for parameter in (
        model.policy_head[-1].weight,
        model.value_head[-2].weight,
        model.feature_extractor.conv1.weight,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
