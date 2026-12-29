import pytest

torch = pytest.importorskip("torch")

from deepchess.checkpoints import load_checkpoint, save_checkpoint
from deepchess.model import PolicyValueNetwork


def test_checkpoint_restores_predictions_and_keeps_saved_weights(tmp_path):
    path = tmp_path / "epoch-001.pt"
    model = PolicyValueNetwork().eval()
    positions = torch.zeros(1, 19, 8, 8)

    with torch.no_grad():
        expected_logits, expected_values = model(positions)
        save_checkpoint(path, model)
        model.policy_head[-1].bias.add_(10)
        restored = load_checkpoint(path)
        logits, values = restored(positions)

    assert not restored.training
    torch.testing.assert_close(logits, expected_logits)
    torch.testing.assert_close(values, expected_values)
