import pytest

from deepchess.board import create_board, play_move
from deepchess.encoding import encode_board
from deepchess.move_encoding import MOVE_COUNT

torch = pytest.importorskip("torch")

from deepchess.model import ChessFeatureExtractor, PolicyValueNetwork


def test_feature_extractor_preserves_the_board_grid_and_batch_size():
    board = create_board()
    starting_position = torch.from_numpy(encode_board(board))
    play_move(board, "e2e4")
    after_e4 = torch.from_numpy(encode_board(board))
    positions = torch.stack([starting_position, after_e4])

    extractor = ChessFeatureExtractor()
    with torch.no_grad():
        features = extractor(positions)

    assert features.shape == (2, 32, 8, 8)
    assert features.dtype == torch.float32
    assert torch.isfinite(features).all()
    assert (features >= 0).all()
    assert sum(parameter.numel() for parameter in extractor.parameters()) == 14752


def test_backward_reaches_both_convolution_layers():
    extractor = ChessFeatureExtractor()
    with torch.no_grad():
        for parameter in extractor.parameters():
            parameter.fill_(0.1)
    position = torch.from_numpy(encode_board(create_board())).unsqueeze(0)

    extractor(position).mean().backward()

    for convolution in (extractor.conv1, extractor.conv2):
        gradient = convolution.weight.grad
        assert gradient is not None
        assert torch.isfinite(gradient).all()
        assert gradient.abs().sum() > 0


@pytest.mark.parametrize("batch_size", [1, 3])
def test_policy_value_network_keeps_the_batch_axis(batch_size):
    model = PolicyValueNetwork()
    position = torch.from_numpy(encode_board(create_board()))
    positions = torch.stack([position] * batch_size)

    with torch.no_grad():
        logits, values = model(positions)

    assert logits.shape == (batch_size, MOVE_COUNT)
    assert values.shape == (batch_size,)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(values).all()
    assert (values.abs() <= 1).all()
    assert sum(parameter.numel() for parameter in model.parameters()) == 559796


def test_policy_returns_raw_logits_and_value_applies_tanh():
    model = PolicyValueNetwork()
    position = torch.from_numpy(encode_board(create_board())).unsqueeze(0)

    with torch.no_grad():
        model.policy_head[-1].weight.zero_()
        model.policy_head[-1].bias.fill_(-2)
        model.value_head[-2].weight.zero_()
        model.value_head[-2].bias.fill_(-2)
        logits, values = model(position)

    torch.testing.assert_close(logits, torch.full((1, MOVE_COUNT), -2.0))
    torch.testing.assert_close(values, torch.tanh(torch.tensor([-2.0])))


def test_both_heads_send_gradients_to_the_shared_extractor():
    model = PolicyValueNetwork()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.01)
    position = torch.from_numpy(encode_board(create_board())).unsqueeze(0)
    shared_weights = model.feature_extractor.conv1.weight

    logits, values = model(position)
    policy_gradient, = torch.autograd.grad(logits.mean(), shared_weights, retain_graph=True)
    value_gradient, = torch.autograd.grad(values.mean(), shared_weights)

    assert policy_gradient.abs().sum() > 0
    assert value_gradient.abs().sum() > 0
