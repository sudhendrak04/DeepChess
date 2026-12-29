import pytest

from deepchess.move_encoding import decode_move

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader

from deepchess.batches import PgnPositionDataset


def test_batches_preserve_split_labels_shapes_and_final_partial_batch(tmp_path):
    pgn = tmp_path / "games.pgn"
    pgn.write_text("1. e4 e5 1-0\n\n1. c4 c5 1/2-1/2\n\n1. d4 d5 0-1\n", encoding="utf-8")
    dataset = PgnPositionDataset(pgn, split="train", seed=21, limit=3)
    loader = DataLoader(dataset, batch_size=3)

    first, last = list(loader)

    assert first.positions.shape == (3, 19, 8, 8)
    assert first.legal_masks.shape == (3, 4208)
    assert first.positions.dtype == torch.float32
    assert first.legal_masks.dtype == torch.bool
    assert first.move_targets.shape == first.value_targets.shape == (3,)
    assert first.move_targets.dtype == torch.long
    assert first.value_targets.dtype == torch.float32
    assert first.legal_masks.gather(1, first.move_targets[:, None]).all()
    assert first.value_targets.tolist() == [1.0, -1.0, -1.0]
    assert [decode_move(index).uci() for index in first.move_targets.tolist()] == [
        "e2e4", "e7e5", "d2d4"
    ]
    assert last.positions.shape == (1, 19, 8, 8)
    assert decode_move(last.move_targets.item()).uci() == "d7d5"
    assert last.value_targets.tolist() == [1.0]

    next_pass = next(iter(loader))
    torch.testing.assert_close(next_pass.positions, first.positions)
    torch.testing.assert_close(next_pass.move_targets, first.move_targets)


def test_game_limit_is_applied_before_split_filtering(tmp_path):
    pgn = tmp_path / "games.pgn"
    pgn.write_text("1. e4 e5 1-0\n\n1. c4 c5 1/2-1/2\n", encoding="utf-8")
    dataset = PgnPositionDataset(pgn, split="validation", seed=21, limit=1)

    assert list(DataLoader(dataset, batch_size=8)) == []
