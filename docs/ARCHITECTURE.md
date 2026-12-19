# Proposed architecture

1. Python chess state supplies the board, game history, legal moves, and termination checks.
2. The encoder maps a position to numerical planes and legal moves to deterministic policy indices, including underpromotions.
3. A shared convolutional feature extractor feeds a policy head for move scores and a value head for expected outcome from the side to move. Legal-move masks constrain move probabilities.
4. Supervised learning starts from recorded moves and outcomes. Later, MCTS uses network priors and value estimates to explore continuations. Self-play uses root visit distributions and final outcomes as targets.
5. The UI uses actual game state, model outputs, search statistics, saved metrics, and selected recorded games. Training runs separately.

The exact channels, move indices, network width, and search settings will be decided during implementation.
