"""PyTorch model for chess policy and value predictions."""

from torch import Tensor, nn

from deepchess.encoding import BOARD_CHANNELS
from deepchess.move_encoding import MOVE_COUNT


FEATURE_CHANNELS = 32


class ChessFeatureExtractor(nn.Module):
    """Map a batch of boards to spatial features for the policy and value heads."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(BOARD_CHANNELS, FEATURE_CHANNELS, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(FEATURE_CHANNELS, FEATURE_CHANNELS, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()

    def forward(self, positions: Tensor) -> Tensor:
        """Map (batch, 19, 8, 8) positions to (batch, 32, 8, 8) activations."""
        features = self.relu1(self.conv1(positions))
        return self.relu2(self.conv2(features))


class PolicyValueNetwork(nn.Module):
    """Predict move logits and a side-to-move value from encoded boards."""

    def __init__(self) -> None:
        super().__init__()
        self.feature_extractor = ChessFeatureExtractor()
        self.policy_head = nn.Sequential(
            nn.Conv2d(FEATURE_CHANNELS, 2, kernel_size=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * 8 * 8, MOVE_COUNT),
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(FEATURE_CHANNELS, 1, kernel_size=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(8 * 8, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Tanh(),
        )

    def forward(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        """Return logits of shape (batch, 4208) and values of shape (batch,)."""
        features = self.feature_extractor(positions)
        logits = self.policy_head(features)
        values = self.value_head(features).squeeze(-1)
        return logits, values
