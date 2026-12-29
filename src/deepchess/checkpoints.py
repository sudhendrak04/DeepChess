"""Save and load policy-value model weights for evaluation."""

from pathlib import Path

import torch

from deepchess.model import PolicyValueNetwork


def save_checkpoint(path: Path, model: PolicyValueNetwork) -> None:
    """Write weights without leaving a partially written checkpoint at path."""
    temporary = path.with_suffix(".pt.tmp")
    torch.save(model.state_dict(), temporary)
    temporary.replace(path)


def load_checkpoint(path: str | Path) -> PolicyValueNetwork:
    """Load weights into a CPU model ready for evaluation."""
    weights = torch.load(path, map_location="cpu", weights_only=True)
    model = PolicyValueNetwork()
    model.load_state_dict(weights)
    return model.eval()
