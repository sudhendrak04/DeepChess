"""Count usable games and training examples in a bounded local PGN sample."""

import argparse
from collections import Counter
from pathlib import Path
import sys

from deepchess.training_data import assign_game_split, examples_from_game, read_pgn_games


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pgn", type=Path, help="Path to an uncompressed PGN file")
    parser.add_argument("--limit", type=int, default=500, help="Maximum game records to read")
    parser.add_argument("--seed", type=int, default=7, help="Seed for assigning game splits")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least one")

    game_counts: Counter[str] = Counter()
    position_counts: Counter[str] = Counter()
    records_read = 0
    with args.pgn.open(encoding="utf-8-sig") as source:
        for records_read, game in enumerate(read_pgn_games(source, limit=args.limit), start=1):
            try:
                split = assign_game_split(game, seed=args.seed)
                positions = sum(1 for _ in examples_from_game(game))
            except ValueError as error:
                print(f"Skipped record {records_read}. {error}", file=sys.stderr)
                continue
            if positions:
                game_counts[split] += 1
                position_counts[split] += positions

    print(f"Records read: {records_read} | Skipped: {records_read - game_counts.total()}")
    print(f"Game limit: {args.limit} | Split seed: {args.seed}")
    print(f"{'Split':<12}{'Games':>8}{'Positions':>12}")
    for split in ("train", "validation", "test"):
        print(f"{split:<12}{game_counts[split]:>8}{position_counts[split]:>12}")
    print(f"{'Total':<12}{game_counts.total():>8}{position_counts.total():>12}")


if __name__ == "__main__":
    main()
