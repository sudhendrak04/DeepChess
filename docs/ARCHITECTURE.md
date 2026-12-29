# Proposed architecture

1. Python chess state supplies the board, game history, legal moves, and termination checks.
2. The encoder maps a position to numerical planes and legal moves to deterministic policy indices, including underpromotions.
3. A shared convolutional feature extractor feeds a policy head for move scores and a value head for expected outcome from the side to move. Legal-move masks constrain move probabilities.
4. Supervised learning starts from recorded moves and outcomes. Later, MCTS uses network priors and value estimates to explore continuations. Self-play uses root visit distributions and final outcomes as targets.
5. The UI uses actual game state, model outputs, search statistics, saved metrics, and selected recorded games. Training runs separately.

The position encoder produces a `float32` array of shape `(19, 8, 8)`. Rows run from rank 8 to rank 1 and columns from file a to file h. The channels hold 12 piece planes, side to move, four castling rights, a legal en passant target, and the halfmove clock scaled by 150 and capped at 1. The game board retains the move history used for repetition checks.

The policy vocabulary contains 4,208 indices. It lists the 4,032 distinct origin–destination pairs first, ordered by square from a1 to h8. Promotion indices follow, ordered by color (Black, White), then origin file, destination file, and piece (queen, rook, bishop, knight). The legal-move mask uses the current game state to mark playable indices.

The shared feature extractor applies two 3×3 convolutions with 32 output channels and ReLU after each. Each convolution uses stride 1 and one square of zero padding to preserve the 8×8 grid. The extractor has 14,752 trainable parameters.

The policy head uses a 1×1 convolution to reduce the 32 maps to two, then flattens the grid and returns 4,208 raw move scores per position. The value head reduces the features to one map, flattens it, and uses a 32-unit dense layer before producing one value in the range −1 to +1. The whole network has 559,796 trainable parameters.

Masked softmax converts the policy's scores to probabilities over playable moves. Illegal slots get zero probability. An ended game gets an all-zero row.

The supervised objective adds mean cross-entropy for the recorded legal move and mean squared error for the side-to-move game result. Cross-entropy receives masked raw logits. Each supervised training position must have a legal next-move label.

The inspection API records layer shapes and parameter counts during a forward pass. It copies one selected 8×8 activation map to the CPU and returns the position's logits, legal probabilities, and value for display.

The Streamlit Network Inspector reads the same session board as the Play page. It draws the selected convolution channel with Plotly and displays the model outputs and layer details from the inspection API.

The CPU training entry point streams whole-game splits into mini-batches. It updates weights with Adam on training batches and evaluates validation batches with gradients disabled. Reported epoch losses give every position equal weight, including positions in the final partial batch.
