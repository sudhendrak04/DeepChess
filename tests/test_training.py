import math

import pytest

torch = pytest.importorskip("torch")

from deepchess.batches import TrainingTensors
from deepchess.model import PolicyValueNetwork
from deepchess.move_encoding import MOVE_COUNT
from deepchess.training import run_epoch


def make_batch(move_targets, value_targets):
    size = len(move_targets)
    masks = torch.zeros(size, MOVE_COUNT, dtype=torch.bool)
    masks[:, :2] = True
    return TrainingTensors(
        positions=torch.zeros(size, 19, 8, 8),
        legal_masks=masks,
        move_targets=torch.tensor(move_targets, dtype=torch.long),
        value_targets=torch.tensor(value_targets, dtype=torch.float32),
    )


def test_validation_weights_metrics_by_position_and_ignores_illegal_scores():
    model = PolicyValueNetwork()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.policy_head[-1].bias[2] = 10

    batches = [make_batch([0, 0], [1.0, 0.0]), make_batch([1], [0.0])]
    metrics = run_epoch(model, batches)

    assert metrics.positions == 3
    assert metrics.move_accuracy == pytest.approx(2 / 3)
    assert metrics.policy_loss == pytest.approx(math.log(2))
    assert metrics.value_loss == pytest.approx(1 / 3)
    assert metrics.total_loss == pytest.approx(math.log(2) + 1 / 3)
    assert model.policy_head[-1].bias[2].item() == 10
    assert all(parameter.grad is None for parameter in model.parameters())


def test_training_updates_weights_but_followup_validation_leaves_them_alone():
    model = PolicyValueNetwork()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    batch = make_batch([0], [1.0])
    weights = model.policy_head[-1].bias
    before = weights.detach().clone()

    run_epoch(model, [batch], optimizer=optimizer)
    after_training = weights.detach().clone()
    run_epoch(model, [batch])

    assert not torch.equal(after_training, before)
    torch.testing.assert_close(weights, after_training, rtol=0, atol=0)


def test_empty_split_has_no_epoch_metrics():
    with pytest.raises(ValueError, match="No positions"):
        run_epoch(PolicyValueNetwork(), [])
