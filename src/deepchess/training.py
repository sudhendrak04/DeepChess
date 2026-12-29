"""Train or evaluate the policy-value network one pass at a time."""

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch.optim import Optimizer

from deepchess.batches import TrainingTensors
from deepchess.losses import policy_value_loss
from deepchess.model import PolicyValueNetwork
from deepchess.policy import mask_policy_logits


@dataclass(frozen=True)
class EpochMetrics:
    positions: int
    total_loss: float
    policy_loss: float
    value_loss: float
    move_accuracy: float


def run_epoch(
    model: PolicyValueNetwork,
    batches: Iterable[TrainingTensors],
    *,
    optimizer: Optimizer | None = None,
) -> EpochMetrics:
    """Update weights if an optimizer is supplied. Otherwise, evaluate only."""
    model.train(optimizer is not None)
    device = next(model.parameters()).device
    positions_seen = 0
    correct_moves = 0
    policy_loss_sum = 0.0
    value_loss_sum = 0.0

    with torch.set_grad_enabled(optimizer is not None):
        for batch in batches:
            positions, masks, move_targets, value_targets = (
                tensor.to(device) for tensor in batch
            )
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            logits, values = model(positions)
            losses = policy_value_loss(logits, values, masks, move_targets, value_targets)
            if not torch.isfinite(losses.total):
                raise FloatingPointError("The batch produced a non-finite loss.")

            if optimizer is not None:
                losses.total.backward()
                optimizer.step()

            batch_size = positions.shape[0]
            predicted_moves = mask_policy_logits(logits.detach(), masks).argmax(dim=1)
            correct_moves += (predicted_moves == move_targets).sum().item()
            positions_seen += batch_size
            policy_loss_sum += losses.policy.item() * batch_size
            value_loss_sum += losses.value.item() * batch_size

    if positions_seen == 0:
        raise ValueError("No positions were available for this pass.")
    policy_loss = policy_loss_sum / positions_seen
    value_loss = value_loss_sum / positions_seen
    return EpochMetrics(
        positions=positions_seen,
        total_loss=policy_loss + value_loss,
        policy_loss=policy_loss,
        value_loss=value_loss,
        move_accuracy=correct_moves / positions_seen,
    )
