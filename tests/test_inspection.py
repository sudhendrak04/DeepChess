import pytest

from deepchess.board import create_board
from deepchess.encoding import encode_board
from deepchess.move_encoding import MOVE_COUNT

torch = pytest.importorskip("torch")

from deepchess.inspection import inspect_position
from deepchess.model import PolicyValueNetwork


def test_inspection_records_the_real_forward_pass():
    model = PolicyValueNetwork()
    board = create_board()
    position = torch.from_numpy(encode_board(board)).unsqueeze(0)

    with torch.no_grad():
        expected_map = model.feature_extractor.conv1(position)[0, 7]
        expected_logits, expected_values = model(position)

    result = inspect_position(model, board, feature_layer="feature_extractor.conv1", channel=7)

    first = result.layers[0]
    assert first.name == "feature_extractor.conv1"
    assert first.kind == "Conv2d"
    assert first.input_shape == (1, 19, 8, 8)
    assert first.output_shape == (1, 32, 8, 8)
    assert first.parameter_count == 5504
    assert sum(layer.parameter_count for layer in result.layers) == 559796
    assert result.feature_map.shape == (8, 8)
    assert result.logits.shape == (MOVE_COUNT,)
    assert result.feature_map.device.type == "cpu"
    assert not result.feature_map.requires_grad
    assert model.training
    torch.testing.assert_close(result.feature_map, expected_map)
    torch.testing.assert_close(result.logits, expected_logits[0])
    assert result.value == pytest.approx(expected_values[0].item())
    assert result.probabilities.count_nonzero().item() == 20
    assert result.probabilities.sum().item() == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("layer", "channel", "message"),
    [
        ("missing", 0, "Unknown feature layer"),
        ("policy_head.3", 0, "does not produce a spatial feature map"),
        ("feature_extractor.conv1", 32, "Channel 32 is outside"),
    ],
)
def test_invalid_selection_leaves_no_inspection_hooks(layer, channel, message):
    model = PolicyValueNetwork()
    board = create_board()

    with pytest.raises(ValueError, match=message):
        inspect_position(model, board, feature_layer=layer, channel=channel)

    position = torch.from_numpy(encode_board(board)).unsqueeze(0)
    with torch.no_grad():
        logits, _ = model(position)
    assert logits.shape == (1, MOVE_COUNT)
