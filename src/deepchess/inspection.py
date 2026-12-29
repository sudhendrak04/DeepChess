"""Read layer shapes and one activation map from a model forward pass."""

from dataclasses import dataclass
from functools import partial

import chess
import torch
from torch import Tensor, nn

from deepchess.encoding import encode_board
from deepchess.model import PolicyValueNetwork
from deepchess.move_encoding import legal_move_mask
from deepchess.policy import legal_move_probabilities


@dataclass(frozen=True)
class LayerSummary:
    name: str
    kind: str
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    parameter_count: int


@dataclass(frozen=True)
class PositionInspection:
    layers: tuple[LayerSummary, ...]
    feature_map: Tensor
    logits: Tensor
    probabilities: Tensor
    value: float


@torch.no_grad()
def inspect_position(
    model: PolicyValueNetwork,
    board: chess.Board,
    *,
    feature_layer: str = "feature_extractor.relu2",
    channel: int = 0,
) -> PositionInspection:
    """Inspect one board and return a single 8×8 activation map plus CPU outputs.

    The network runs with its current weights and mode. The shape summary
    includes individual layers in forward execution order.
    """
    leaf_layers = {
        name: layer
        for name, layer in model.named_modules()
        if name and not list(layer.children())
    }
    if feature_layer not in leaf_layers:
        raise ValueError(f"Unknown feature layer: {feature_layer!r}.")

    layers: list[LayerSummary] = []
    feature_map: Tensor | None = None

    def record_layer(
        name: str, layer: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
    ) -> None:
        nonlocal feature_map
        layers.append(
            LayerSummary(
                name=name,
                kind=type(layer).__name__,
                input_shape=tuple(inputs[0].shape),
                output_shape=tuple(output.shape),
                parameter_count=sum(param.numel() for param in layer.parameters(recurse=False)),
            )
        )
        if name == feature_layer:
            if output.ndim != 4:
                raise ValueError(f"Layer {name!r} does not produce a spatial feature map.")
            if not 0 <= channel < output.shape[1]:
                raise ValueError(f"Channel {channel} is outside [0, {output.shape[1]}).")
            feature_map = output[0, channel].to(device="cpu", copy=True)

    parameter = next(model.parameters())
    position = torch.from_numpy(encode_board(board)).unsqueeze(0)
    position = position.to(device=parameter.device, dtype=parameter.dtype)
    mask = torch.from_numpy(legal_move_mask(board)).to(device=parameter.device)

    hooks = []
    try:
        for name, layer in leaf_layers.items():
            hooks.append(layer.register_forward_hook(partial(record_layer, name)))
        logits, values = model(position)
    finally:
        for hook in hooks:
            hook.remove()

    if feature_map is None:
        raise RuntimeError(f"Layer {feature_layer!r} did not run during the forward pass.")

    scores = logits[0]
    return PositionInspection(
        layers=tuple(layers),
        feature_map=feature_map,
        logits=scores.cpu(),
        probabilities=legal_move_probabilities(scores, mask).cpu(),
        value=values[0].item(),
    )
