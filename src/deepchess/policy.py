"""Mask raw policy scores and normalize them over playable moves."""

import torch
from torch import Tensor

from deepchess.move_encoding import MOVE_COUNT


def mask_policy_logits(logits: Tensor, legal_mask: Tensor) -> Tensor:
    """Set illegal logits to negative infinity while preserving legal scores."""
    if logits.ndim not in (1, 2) or logits.shape[-1] != MOVE_COUNT:
        raise ValueError(f"Logits must have shape ({MOVE_COUNT},) or (batch, {MOVE_COUNT}).")
    if legal_mask.shape != logits.shape:
        raise ValueError("The legal mask and logits must have the same shape.")
    if not logits.is_floating_point() or legal_mask.dtype != torch.bool:
        raise TypeError("Expected floating-point logits and a Boolean legal mask.")

    return logits.masked_fill(~legal_mask, -torch.inf)


def legal_move_probabilities(logits: Tensor, legal_mask: Tensor) -> Tensor:
    """Normalize finite legal scores and assign zero to every other slot.

    Both tensors must have shape (4208,) or (batch, 4208) on the same
    device. A position without playable moves returns a row of zeros.
    """
    masked_logits = mask_policy_logits(logits, legal_mask)
    has_legal_move = legal_mask.any(dim=-1, keepdim=True)
    # Avoid passing an all-negative-infinity row into softmax after game end.
    safe_logits = torch.where(has_legal_move, masked_logits, 0.0)
    probabilities = safe_logits.softmax(dim=-1)
    return probabilities.masked_fill(~legal_mask, 0.0)
