import chess
import pytest

from deepchess.board import create_board
from deepchess.encoding import encode_board
from deepchess.move_encoding import MOVE_COUNT, encode_move, legal_move_mask

torch = pytest.importorskip("torch")

from deepchess.model import PolicyValueNetwork
from deepchess.policy import legal_move_probabilities


def test_masked_softmax_normalizes_only_legal_logits():
    e4 = encode_move(chess.Move.from_uci("e2e4"))
    d4 = encode_move(chess.Move.from_uci("d2d4"))
    logits = torch.full((MOVE_COUNT,), 20000.0)
    logits[e4] = 10000.0
    logits[d4] = 9999.0
    mask = torch.zeros(MOVE_COUNT, dtype=torch.bool)
    mask[[e4, d4]] = True

    probabilities = legal_move_probabilities(logits, mask)

    expected = torch.tensor([0.7310586, 0.2689414])
    torch.testing.assert_close(probabilities[[e4, d4]], expected)
    assert torch.count_nonzero(probabilities[~mask]) == 0


def test_policy_probabilities_handle_active_and_ended_games_in_one_batch():
    boards = [create_board(), create_board("7k/8/8/8/8/8/8/K7 w - - 0 1")]
    positions = torch.stack([torch.from_numpy(encode_board(board)) for board in boards])
    masks = torch.stack([torch.from_numpy(legal_move_mask(board)) for board in boards])

    with torch.no_grad():
        logits, _ = PolicyValueNetwork()(positions)
        probabilities = legal_move_probabilities(logits, masks)

    assert probabilities.shape == (2, MOVE_COUNT)
    assert torch.isfinite(probabilities).all()
    assert torch.count_nonzero(probabilities[0]) == 20
    assert torch.count_nonzero(probabilities[~masks]) == 0
    torch.testing.assert_close(probabilities.sum(dim=-1), torch.tensor([1.0, 0.0]))


@pytest.mark.parametrize(
    ("logits_shape", "mask_shape"),
    [((2,), (2,)), ((2, MOVE_COUNT), (MOVE_COUNT,))],
)
def test_policy_probabilities_reject_wrong_shapes(logits_shape, mask_shape):
    with pytest.raises(ValueError):
        legal_move_probabilities(
            torch.zeros(logits_shape), torch.zeros(mask_shape, dtype=torch.bool)
        )


@pytest.mark.parametrize(
    ("logits_type", "mask_type"),
    [(torch.int64, torch.bool), (torch.float32, torch.int64)],
)
def test_policy_probabilities_reject_wrong_types(logits_type, mask_type):
    with pytest.raises(TypeError):
        legal_move_probabilities(
            torch.zeros(MOVE_COUNT, dtype=logits_type),
            torch.zeros(MOVE_COUNT, dtype=mask_type),
        )
