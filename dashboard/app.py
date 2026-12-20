"""Local two-player chess using DeepChess's Python game state."""

from collections.abc import Iterable

import chess
import streamlit as st

from deepchess.board import create_board, game_outcome, play_move


def clear_selection() -> None:
    st.session_state.selected = None
    st.session_state.promotion_target = None


def restart() -> None:
    st.session_state.board = create_board()
    st.session_state.fen_error = None
    clear_selection()


def undo() -> None:
    board = st.session_state.board
    if board.move_stack:
        board.pop()
        clear_selection()


def load_fen() -> None:
    try:
        board = create_board(st.session_state.fen_input.strip())
    except ValueError as error:
        st.session_state.fen_error = f"Could not load FEN. {error}"
        return

    st.session_state.board = board
    st.session_state.fen_error = None
    clear_selection()


def commit_move(move: chess.Move) -> None:
    board = st.session_state.board
    paths = [(move.from_square, move.to_square)]
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        rook_file, landing_file = (7, 5) if board.is_kingside_castling(move) else (0, 3)
        paths.append((chess.square(rook_file, rank), chess.square(landing_file, rank)))
    play_move(board, move.uci())
    st.session_state.move_animation = paths
    clear_selection()


def choose_square(square: chess.Square) -> None:
    board = st.session_state.board
    selected = st.session_state.selected
    if square == selected:
        clear_selection()
        return

    moves = [
        move
        for move in board.legal_moves
        if move.from_square == selected and move.to_square == square
    ]
    if len(moves) == 1:
        commit_move(moves[0])
    elif moves:
        st.session_state.promotion_target = square
    else:
        piece = board.piece_at(square)
        clear_selection()
        if piece is not None and piece.color == board.turn:
            st.session_state.selected = square


def square_key(square: chess.Square) -> str:
    return f"square-{chess.square_name(square)}"


def square_selectors(squares: Iterable[chess.Square]) -> str:
    return ", ".join(f".st-key-{square_key(square)}" for square in sorted(squares))


def style_board(
    selected: chess.Square | None,
    destinations: set[chess.Square],
    previous_squares: tuple[chess.Square, ...],
    checked_king: chess.Square | None,
    animation_paths: list[tuple[chess.Square, chess.Square]],
) -> None:
    light_squares = square_selectors(chess.SquareSet(chess.BB_LIGHT_SQUARES))
    rules = [
        """
        .st-key-chessboard { container-type: inline-size; }
        .st-key-chessboard [data-testid="stHorizontalBlock"] {
            display: grid; grid-template-columns: repeat(8, minmax(0, 1fr));
        }
        .st-key-chessboard [data-testid="stColumn"] {
            width: 100% !important; min-width: 0 !important;
        }
        .st-key-chessboard button {
            background: #819b8e; color: #142820; border: 0; border-radius: 0;
            aspect-ratio: 1; min-height: 0; padding: 0; overflow: visible;
        }
        .st-key-chessboard button:hover, .st-key-chessboard button:focus-visible {
            outline: 2px solid #142820; outline-offset: -2px;
        }
        .st-key-chessboard button p {
            display: flex; flex-direction: column; align-items: center;
            font-size: .625rem; line-height: 1; margin: 0;
        }
        .st-key-chessboard button strong {
            font: normal clamp(1.25rem, 6vw, 2.4rem) / 1 "Segoe UI Symbol", serif;
        }
        """,
        f".st-key-chessboard :is({light_squares}) button {{ background: #e9efe5; }}",
    ]
    if previous_squares:
        rules.append(
            f".st-key-chessboard :is({square_selectors(previous_squares)}) button "
            "{ box-shadow: inset 0 0 0 3px #4b6483; background: #bbcee3; }"
        )
    if destinations:
        rules.append(
            f".st-key-chessboard :is({square_selectors(destinations)}) button "
            "{ box-shadow: inset 0 0 0 3px #286450; background: #a8d0b6; }"
        )
    if selected is not None:
        rules.append(
            f".st-key-chessboard .st-key-{square_key(selected)} button "
            "{ box-shadow: inset 0 0 0 3px #6c4c15; background: #e8bc68; }"
        )
    if checked_king is not None:
        rules.append(
            f".st-key-chessboard .st-key-{square_key(checked_king)} button "
            "{ box-shadow: inset 0 0 0 3px #a52e42; background: #f1aab1; }"
        )
    for origin, destination in animation_paths:
        # One square is 12.5% of the board width. Larger ranks appear higher.
        x_offset = (chess.square_file(origin) - chess.square_file(destination)) * 12.5
        y_offset = (chess.square_rank(destination) - chess.square_rank(origin)) * 12.5
        animation = f"slide-{chess.square_name(destination)}"
        rules.append(f"""
            @media (prefers-reduced-motion: no-preference) {{
                .st-key-chessboard .st-key-{square_key(destination)} button strong {{
                    position: relative; z-index: 1;
                    animation: {animation} 180ms ease-out;
                }}
                @keyframes {animation} {{
                    from {{ transform: translate({x_offset}cqw, {y_offset}cqw); }}
                    to {{ transform: translate(0, 0); }}
                }}
            }}
        """)
    st.html("<style>" + "\n".join(rules) + "</style>")


st.set_page_config(page_title="DeepChess")
st.title("DeepChess")

if "board" not in st.session_state:
    restart()

board = st.session_state.board
selected = st.session_state.selected
outcome = game_outcome(board)
selected_moves = (
    [move for move in board.legal_moves if move.from_square == selected]
    if selected is not None and outcome is None
    else []
)
destinations = {move.to_square for move in selected_moves}
previous_move = board.peek() if board.move_stack else None
previous_squares = (
    (previous_move.from_square, previous_move.to_square) if previous_move else ()
)
checked_king = board.king(board.turn) if board.is_check() else None
animation_paths = st.session_state.pop("move_animation", [])

if outcome is None:
    turn = "White" if board.turn == chess.WHITE else "Black"
    check = " · Check" if checked_king is not None else ""
    st.markdown(f"**{turn} to move**{check}")
else:
    reason = outcome.termination.name.replace("_", " ").capitalize()
    st.markdown(f"**{outcome.result()}** · {reason}")

style_board(selected, destinations, previous_squares, checked_king, animation_paths)
with st.container(key="chessboard", width=512, gap=None):
    for rank in range(7, -1, -1):
        for file, column in enumerate(st.columns(8, gap=None)):
            square = chess.square(file, rank)
            name = chess.square_name(square)
            piece = board.piece_at(square)
            label = f"**{piece.unicode_symbol()}** {name}" if piece else name
            square_notes = []
            if square in previous_squares:
                square_notes.append("Previous move")
            if square == checked_king:
                square_notes.append("King in check")
            column.button(
                label,
                key=square_key(square),
                help=" · ".join(square_notes) or None,
                on_click=choose_square,
                args=(square,),
                disabled=outcome is not None,
                width="stretch",
            )

promotion_target = st.session_state.promotion_target
if promotion_target is not None:
    st.markdown("**Promote to**")
    for move, column in zip(
        (move for move in selected_moves if move.to_square == promotion_target),
        st.columns(4, width=512),
    ):
        piece_name = chess.piece_name(move.promotion).capitalize()
        column.button(
            piece_name,
            key=f"promote-{piece_name.lower()}",
            on_click=commit_move,
            args=(move,),
            width="stretch",
        )

undo_column, restart_column = st.columns(2, width=512)
undo_column.button("Undo", key="undo", on_click=undo, disabled=not board.move_stack)
restart_column.button("Restart", key="restart", on_click=restart)

with st.expander("Position (FEN)"):
    st.caption("Current FEN")
    st.code(board.fen(en_passant="fen"), language=None, wrap_lines=True)
    with st.form("position-loader"):
        st.text_input("FEN to load", key="fen_input")
        st.caption("Loading a position starts a new move history.")
        st.form_submit_button("Load FEN", key="load-fen", on_click=load_fen)
    if st.session_state.fen_error:
        st.error(st.session_state.fen_error)

if board.move_stack:
    st.subheader("Moves")
    st.write(board.root().variation_san(board.move_stack))
