from __future__ import annotations

import argparse
from typing import List, Sequence

import chess

from dice_chess.engine import DiceChessEngine
from dice_chess.rules import DIE_TO_PIECE_TYPE
from dice_chess.turn_generator import generate_turn_sequences


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play Dice Chess against the offline AI.")
    parser.add_argument(
        "--mode",
        choices=("human", "ai"),
        default="human",
        help="Play as a human against the AI (default) or run AI vs AI self-play.",
    )
    parser.add_argument(
        "--human-color",
        choices=("white", "black"),
        default="white",
        help="Color controlled by the human in human-vs-AI mode.",
    )
    parser.add_argument(
        "--max-depth", type=int, default=3, help="Maximum search depth for the AI engines."
    )
    parser.add_argument(
        "--time-per-move",
        type=float,
        default=5.0,
        help="Target thinking time per AI move in seconds.",
    )
    parser.add_argument(
        "--max-plies",
        type=int,
        default=200,
        help="Maximum number of plies before the AI-vs-AI demo stops.",
    )
    parser.add_argument(
        "--no-quiescence",
        action="store_true",
        help="Disable capture-only quiescence at the leaf nodes.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose search logging.",
    )
    return parser.parse_args()


def describe_dice(dice: Sequence[int]) -> str:
    pieces = []
    for die in dice:
        piece_type = DIE_TO_PIECE_TYPE.get(die)
        piece_name = chess.piece_name(piece_type).capitalize() if piece_type else "?"
        pieces.append(f"{die} ({piece_name})")
    return ", ".join(pieces)


def format_sequence(moves: Sequence[chess.Move]) -> str:
    return "(pass)" if not moves else " -> ".join(move.uci() for move in moves)


def list_sequences(sequences: Sequence[Sequence[chess.Move]]) -> None:
    print("Legal sequences for this roll:")
    for idx, seq in enumerate(sequences, start=1):
        print(f"  {idx:>2}: {format_sequence(seq)}")


def parse_user_sequence(
    state: chess.Board, tokens: Sequence[str]
) -> List[chess.Move]:
    board = state.copy(stack=True)
    original_turn = board.turn
    parsed: List[chess.Move] = []
    for token in tokens:
        if not token:
            continue
        board.turn = original_turn
        move: chess.Move
        try:
            move = board.parse_san(token)
        except ValueError:
            try:
                move = chess.Move.from_uci(token)
            except ValueError as exc:
                raise ValueError(f"Invalid move token: {token}") from exc
            if move not in board.pseudo_legal_moves:
                raise ValueError(f"Illegal move: {token}")
        else:
            if move not in board.pseudo_legal_moves:
                raise ValueError(f"Illegal move: {token}")
        parsed.append(move)
        board.push(move)
        # Keep the side-to-move consistent with Dice Chess rules (up to three moves per turn).
        board.turn = original_turn
    return parsed


def prompt_human_turn(
    engine: DiceChessEngine, dice: Sequence[int]
) -> List[chess.Move]:
    sequences = generate_turn_sequences(engine.state, dice)
    sequence_keys = {tuple(move.uci() for move in seq): list(seq) for seq in sequences}
    print(f"Dice roll: {describe_dice(dice)}")
    print("Type move sequences in SAN or UCI (e.g., 'e4', 'e2e4'). Type 'list' to see all options.")
    if not sequences:
        print("No moves available. Passing turn.")
        return []

    while True:
        raw = input("Your sequence> ").strip()
        if raw.lower() in {"list", "l"}:
            list_sequences(sequences)
            continue
        if raw.lower() in {"quit", "exit"}:
            raise KeyboardInterrupt
        if raw.lower() == "pass" or raw == "":
            candidate: List[chess.Move] = []
        else:
            tokens = raw.split()
            try:
                candidate = parse_user_sequence(engine.state.board, tokens)
            except ValueError as exc:
                print(exc)
                continue
        key = tuple(move.uci() for move in candidate)
        if key in sequence_keys:
            return candidate
        print("Sequence is not legal for this dice roll. Type 'list' to view options.")


def human_vs_ai_game(
    engine: DiceChessEngine,
    human_color: chess.Color,
    time_per_move: float,
) -> None:
    print("Starting human vs AI Dice Chess. Enter 'quit' at any prompt to exit.")
    try:
        while not engine.state.is_terminal():
            board = engine.state.board
            print("\n" + str(board))
            print(
                f"Turn: {'White' if board.turn == chess.WHITE else 'Black'} | FEN: {board.fen()}"
            )

            if board.turn == human_color:
                dice = engine.roll_dice()
                moves = prompt_human_turn(engine, dice)
                engine.apply_opponent_turn(moves)
                print(f"Human played: {format_sequence(moves)}")
            else:
                dice, moves = engine.play_best_turn(time_per_move)
                print(f"AI dice: {describe_dice(dice)}")
                print(f"AI plays: {format_sequence(moves)}")
                stats = engine.search_engine.last_stats
                if stats:
                    print(
                        f"AI stats: depth {stats.depth_reached}, nodes {stats.nodes_searched}, "
                        f"time {stats.elapsed_seconds:.2f}s"
                    )
        winner = "White" if engine.state.board.king(chess.BLACK) is None else "Black"
        print(f"\nGame over. {winner} wins by king capture.")
    except KeyboardInterrupt:
        print("\nExiting game.")


def ai_vs_ai_game(
    max_depth: int,
    time_per_move: float,
    no_quiescence: bool,
    debug: bool,
    max_plies: int,
) -> None:
    print("Running AI vs AI self-play demo.")
    white_engine = DiceChessEngine(
        chess.WHITE,
        max_depth=max_depth,
        debug=debug,
        use_quiescence=not no_quiescence,
    )
    black_engine = DiceChessEngine(
        chess.BLACK,
        max_depth=max_depth,
        debug=debug,
        use_quiescence=not no_quiescence,
    )
    current_engine = white_engine
    other_engine = black_engine
    ply_count = 0

    while not current_engine.state.is_terminal() and ply_count < max_plies:
        board = current_engine.state.board
        print("\n" + str(board))
        print(
            f"Ply {ply_count + 1}: {'White' if board.turn == chess.WHITE else 'Black'} to move."
        )
        dice, moves = current_engine.play_best_turn(time_per_move)
        print(f"Rolled dice: {describe_dice(dice)}")
        print(f"Moves: {format_sequence(moves)}")
        stats = current_engine.search_engine.last_stats
        if stats:
            print(
                f"Stats: depth {stats.depth_reached}, nodes {stats.nodes_searched}, "
                f"time {stats.elapsed_seconds:.2f}s"
            )
        other_engine.load_state(current_engine.state)
        current_engine, other_engine = other_engine, current_engine
        ply_count += 1

    if current_engine.state.is_terminal():
        winner = "White" if current_engine.state.board.king(chess.BLACK) is None else "Black"
        print(f"\nGame over. {winner} wins by king capture.")
    else:
        print("\nReached ply limit. Stopping self-play.")


def main() -> None:
    args = parse_args()
    if args.mode == "ai":
        ai_vs_ai_game(
            max_depth=args.max_depth,
            time_per_move=args.time_per_move,
            no_quiescence=args.no_quiescence,
            debug=args.debug,
            max_plies=args.max_plies,
        )
        return

    human_color = chess.WHITE if args.human_color == "white" else chess.BLACK
    ai_color = not human_color
    engine = DiceChessEngine(
        ai_color,
        max_depth=args.max_depth,
        debug=args.debug,
        use_quiescence=not args.no_quiescence,
    )
    human_vs_ai_game(engine, human_color, args.time_per_move)


if __name__ == "__main__":
    main()
