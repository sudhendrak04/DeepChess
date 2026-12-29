"""Supervised losses for the policy and value predictions."""

from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F

from deepchess.move_encoding import MOVE_COUNT
from deepchess.policy import mask_policy_logits


class PolicyValueLoss(NamedTuple):
    total: Tensor
    policy: Tensor
    value: Tensor


def policy_value_loss(
    logits: Tensor,
    values: Tensor,
    legal_mask: Tensor,
    move_targets: Tensor,
    value_targets: Tensor,
) -> PolicyValueLoss:
    """Compute mean cross-entropy and MSE for a batch of recorded moves.

    Each position needs one legal move index and a value target in [-1, 1]
    from the side-to-move perspective. The two mean losses are added.
    """
    if logits.ndim != 2 or logits.shape[0] == 0:
        raise ValueError("Expected a nonempty batch of move logits.")

    batch_shape = logits.shape[:1]
    if any(tensor.shape != batch_shape for tensor in (values, move_targets, value_targets)):
        raise ValueError("Values and targets must each have shape (batch,).")
    if move_targets.dtype != torch.int64:
        raise TypeError("Move targets must be torch.int64 policy indices.")
    if not values.is_floating_point() or value_targets.dtype != values.dtype:
        raise TypeError("Values and value targets must have the same floating-point type.")

    masked_logits = mask_policy_logits(logits, legal_mask)
    if ((move_targets < 0) | (move_targets >= MOVE_COUNT)).any():
        raise ValueError("Move targets must be valid policy indices.")
    if not legal_mask.gather(1, move_targets.unsqueeze(1)).all():
        raise ValueError("Each move target must be legal in its position.")
    if not (value_targets.abs() <= 1).all():
        raise ValueError("Value targets must be finite and between -1 and 1.")

    policy = F.cross_entropy(masked_logits, move_targets)
    value = F.mse_loss(values, value_targets)
    return PolicyValueLoss(total=policy + value, policy=policy, value=value)
