from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Set, Tuple

import chess

from .rules import generate_pseudo_legal_moves_for_piece_type
from .state import DiceChessState


@dataclass(frozen=True)
class TurnSequence:
    """Annotated representation of a single Dice Chess turn.

    Attributes:
        moves: The ordered tuple of moves executed during the turn.
        captures_king: True if the last move captured the opposing king.
    """

    moves: Tuple[chess.Move, ...]
    captures_king: bool

    def to_move_list(self) -> List[chess.Move]:
        """Returns a mutable copy of this sequence's moves."""

        return list(self.moves)


def generate_turn_sequences(state: DiceChessState, dice: Sequence[int]) -> List[List[chess.Move]]:
    """Returns all legal move sequences for `state` that respect `dice`.

    This is a convenience wrapper around `generate_annotated_turn_sequences`
    that strips the metadata for callers that only need the raw move lists.
    """

    annotated = generate_annotated_turn_sequences(state, dice)
    return [list(sequence.moves) for sequence in annotated]


def generate_annotated_turn_sequences(
    state: DiceChessState, dice: Sequence[int]
) -> List[TurnSequence]:
    """Returns annotated turn sequences for a roll of `dice`.

    The returned sequences obey the Dice Chess rules:
        * Up to one move per die (maximum of three) is attempted.
        * Dice are treated as a multiset; every permutation that respects the
          current board state is explored.
        * Dice may be skipped only when the current state has no legal moves
          for that die's piece type.
        * Sequences that capture the opposing king end immediately and are
          always included, regardless of length.
        * Among non-capturing sequences, only those with the maximal number of
          moves are returned.
        * If no die can move at all, a single empty sequence (a "pass") is
          returned.

    Example:
        >>> state = DiceChessState.from_fen("8/8/8/8/8/8/4k3/4K3 w - - 0 1")
        >>> sequences = generate_turn_sequences(state, [6, 1, 2])
        >>> [[move.uci() for move in seq] for seq in sequences]
        [['e1e2']]
    """

    if not dice:
        # Trivial pass if no dice were rolled (defensive guard).
        return [TurnSequence(tuple(), False)]

    working_state = state.clone()
    board = working_state.board
    player_color = board.turn
    opponent_color = not player_color

    sequences: List[TurnSequence] = []
    seen: Set[Tuple[Tuple[str, ...], bool]] = set()
    current_moves: List[chess.Move] = []
    dice_tuple: Tuple[int, ...] = tuple(dice)

    def record_sequence(captures_king: bool) -> None:
        key = (tuple(move.uci() for move in current_moves), captures_king)
        if key in seen:
            return
        seen.add(key)
        sequences.append(TurnSequence(tuple(current_moves), captures_king))

    def dfs(remaining_dice: Tuple[int, ...]) -> None:
        # Ensure the side to move stays consistent throughout the turn.
        board.turn = player_color

        if board.king(opponent_color) is None:
            record_sequence(True)
            return

        if not remaining_dice:
            record_sequence(False)
            return

        used_values_at_depth: Set[int] = set()
        for idx, die_value in enumerate(remaining_dice):
            if die_value in used_values_at_depth:
                continue
            used_values_at_depth.add(die_value)

            remaining_after_die = remaining_dice[:idx] + remaining_dice[idx + 1 :]
            moves = generate_pseudo_legal_moves_for_piece_type(working_state, die_value)

            if not moves:
                dfs(remaining_after_die)
                continue

            for move in moves:
                board.push(move)
                current_moves.append(move)

                if board.king(opponent_color) is None:
                    record_sequence(True)
                else:
                    dfs(remaining_after_die)

                current_moves.pop()
                board.pop()

    dfs(dice_tuple)

    if not sequences:
        return [TurnSequence(tuple(), False)]

    capture_sequences = [seq for seq in sequences if seq.captures_king]
    non_capture_sequences = [seq for seq in sequences if not seq.captures_king]

    filtered: List[TurnSequence] = []
    filtered.extend(capture_sequences)

    if non_capture_sequences:
        max_length = max(len(seq.moves) for seq in non_capture_sequences)
        filtered.extend(
            seq for seq in non_capture_sequences if len(seq.moves) == max_length
        )

    if not filtered:
        filtered = [TurnSequence(tuple(), False)]

    # Order deterministically by (captures_king desc, move sequence).
    filtered.sort(
        key=lambda seq: (
            0 if seq.captures_king else 1,
            tuple(move.uci() for move in seq.moves),
        )
    )

    return filtered
