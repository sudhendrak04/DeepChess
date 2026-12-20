# Proposed architecture

1. Python chess state supplies the board, game history, legal moves, and termination checks.
2. The encoder maps a position to numerical planes and legal moves to deterministic policy indices, including underpromotions.
3. A shared convolutional feature extractor feeds a policy head for move scores and a value head for expected outcome from the side to move. Legal-move masks constrain move probabilities.
4. Supervised learning starts from recorded moves and outcomes. Later, MCTS uses network priors and value estimates to explore continuations. Self-play uses root visit distributions and final outcomes as targets.
5. The UI uses actual game state, model outputs, search statistics, saved metrics, and selected recorded games. Training runs separately.

The position encoder produces a `float32` array of shape `(19, 8, 8)`. Rows run from rank 8 to rank 1 and columns from file a to file h. The channels hold 12 piece planes, side to move, four castling rights, a legal en passant target, and the halfmove clock scaled by 150 and capped at 1. The game board retains the move history used for repetition checks.

The policy vocabulary contains 4,208 indices. It lists the 4,032 distinct origin–destination pairs first, ordered by square from a1 to h8. Promotion indices follow, ordered by color (Black, White), then origin file, destination file, and piece (queen, rook, bishop, knight). The legal-move mask uses the current game state to mark playable indices.

Network width and search settings will be decided during implementation.
