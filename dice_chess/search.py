from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import chess
from chess import polyglot

from .eval import PIECE_VALUES, evaluate_state
from .state import DiceChessState, WIN_SCORE
from .turn_generator import generate_turn_sequences

DiceTuple = Tuple[int, ...]
ChanceOutcomes = Tuple[DiceTuple, float]

VALUE_MIN = -float(WIN_SCORE)
VALUE_MAX = float(WIN_SCORE)


class SearchTimeout(Exception):
    """Raised when the allotted search time elapses."""


@dataclass
class TTEntry:
    depth: int
    value: float
    flag: str  # "exact", "lower", "upper"
    node_kind: str
    dice: Optional[DiceTuple]
    best_sequence: Optional[Tuple[chess.Move, ...]] = None


@dataclass
class SearchStats:
    depth_reached: int
    nodes_searched: int
    elapsed_seconds: float


@dataclass
class _ChildInfo:
    moves: Tuple[chess.Move, ...]
    state: DiceChessState
    captures_king: bool
    capture_score: float
    heuristic: float


def _enumerate_dice_outcomes() -> List[ChanceOutcomes]:
    counts: Dict[DiceTuple, int] = {}
    for d1 in range(1, 7):
        for d2 in range(1, 7):
            for d3 in range(1, 7):
                combo = tuple(sorted((d1, d2, d3)))
                counts[combo] = counts.get(combo, 0) + 1
    total = 6 ** 3
    outcomes = [
        (combo, count / total) for combo, count in sorted(counts.items())
    ]
    return outcomes


DICE_OUTCOMES: List[ChanceOutcomes] = _enumerate_dice_outcomes()


class SearchEngine:
    """Expectiminimax search with chance nodes for Dice Chess."""

    def __init__(
        self,
        ai_color: chess.Color,
        max_depth: int = 3,
        debug: bool = False,
        use_quiescence: bool = True,
    ) -> None:
        self.ai_color = ai_color
        self.max_depth = max_depth
        self.debug = debug
        self._use_quiescence = use_quiescence

        self._transposition_table: Dict[Tuple[int, int, str, Optional[DiceTuple]], TTEntry] = {}
        self._node_count: int = 0
        self._last_stats: Optional[SearchStats] = None

    @property
    def last_stats(self) -> Optional[SearchStats]:
        return self._last_stats

    def search_best_action(
        self,
        state: DiceChessState,
        dice: Sequence[int],
        max_time_seconds: float,
    ) -> List[chess.Move]:
        if state.turn != self.ai_color:
            raise ValueError("search_best_action expects the AI to be on move.")

        dice_tuple: DiceTuple = tuple(sorted(dice))
        start_time = time.perf_counter()
        deadline = start_time + max_time_seconds
        self._transposition_table.clear()
        self._node_count = 0

        best_sequence: Optional[List[chess.Move]] = None
        best_value: float = VALUE_MIN
        completed_depth = 0

        for depth in range(1, self.max_depth + 1):
            try:
                value, sequence = self._search_decision_node(
                    state,
                    dice_tuple,
                    depth,
                    VALUE_MIN,
                    VALUE_MAX,
                    want_sequence=True,
                    deadline=deadline,
                )
                if sequence is not None:
                    best_sequence = sequence
                    best_value = value
                completed_depth = depth
            except SearchTimeout:
                break

        if best_sequence is None:
            fallback_sequences = generate_turn_sequences(state, dice_tuple)
            best_sequence = fallback_sequences[0] if fallback_sequences else []

        elapsed = time.perf_counter() - start_time
        self._last_stats = SearchStats(
            depth_reached=completed_depth,
            nodes_searched=self._node_count,
            elapsed_seconds=elapsed,
        )
        if self.debug:
            print(
                f"[DiceChessSearch] depth={completed_depth} value={best_value:.2f} "
                f"nodes={self._node_count} time={elapsed:.2f}s"
            )

        return list(best_sequence)

    def _search_decision_node(
        self,
        state: DiceChessState,
        dice: DiceTuple,
        depth: int,
        alpha: float,
        beta: float,
        *,
        want_sequence: bool,
        deadline: float,
    ) -> Tuple[float, Optional[List[chess.Move]]]:
        self._check_time(deadline)
        self._node_count += 1

        if state.is_terminal():
            value = float(state.get_result(self.ai_color))
            return value, [] if want_sequence else None

        if depth == 0:
            value = self._evaluate_leaf(state, dice, alpha, beta, deadline)
            return value, [] if want_sequence else None

        is_max_node = state.turn == self.ai_color
        node_kind = "max" if is_max_node else "min"
        tt_key = (polyglot.zobrist_hash(state.board), depth, node_kind, dice)
        alpha_orig = alpha
        beta_orig = beta

        tt_entry = self._transposition_table.get(tt_key)
        if tt_entry and tt_entry.depth >= depth:
            if tt_entry.flag == "exact":
                if want_sequence and tt_entry.best_sequence is not None:
                    return tt_entry.value, list(tt_entry.best_sequence)
                return tt_entry.value, None
            if tt_entry.flag == "lower":
                alpha = max(alpha, tt_entry.value)
            elif tt_entry.flag == "upper":
                beta = min(beta, tt_entry.value)
            if alpha >= beta:
                if want_sequence and tt_entry.best_sequence is not None:
                    return tt_entry.value, list(tt_entry.best_sequence)
                return tt_entry.value, None

        sequences = generate_turn_sequences(state, dice)
        child_nodes: List[_ChildInfo] = []
        for moves in sequences:
            (
                next_state,
                capture_score,
                captures_king,
            ) = self._analyze_sequence(state, moves)
            heuristic = (
                float(next_state.get_result(self.ai_color))
                if next_state.is_terminal()
                else evaluate_state(next_state, self.ai_color)
            )
            child_nodes.append(
                _ChildInfo(
                    moves=tuple(moves),
                    state=next_state,
                    captures_king=captures_king,
                    capture_score=capture_score,
                    heuristic=heuristic,
                )
            )

        if not child_nodes:
            empty_value = evaluate_state(state, self.ai_color)
            return empty_value, [] if want_sequence else None

        tt_best_sequence = (
            tt_entry.best_sequence if tt_entry and tt_entry.best_sequence else None
        )
        ordered_children = self._order_children(child_nodes, tt_best_sequence, is_max_node)

        best_value = VALUE_MIN if is_max_node else VALUE_MAX
        best_sequence: Optional[List[chess.Move]] = None
        best_sequence_tuple: Optional[Tuple[chess.Move, ...]] = None

        for child in ordered_children:
            next_state = child.state
            if next_state.is_terminal():
                child_value = float(next_state.get_result(self.ai_color))
            else:
                child_value = self._search_chance_node(
                    next_state,
                    depth - 1,
                    alpha,
                    beta,
                    deadline=deadline,
                )

            if is_max_node:
                if child_value > best_value:
                    best_value = child_value
                    best_sequence_tuple = child.moves
                    if want_sequence:
                        best_sequence = list(child.moves)
                alpha = max(alpha, best_value)
            else:
                if child_value < best_value:
                    best_value = child_value
                    best_sequence_tuple = child.moves
                    if want_sequence:
                        best_sequence = list(child.moves)
                beta = min(beta, best_value)

            if alpha >= beta:
                break

        if best_sequence is None and want_sequence:
            best_sequence = list(ordered_children[0].moves)

        if best_sequence_tuple is None and ordered_children:
            best_sequence_tuple = ordered_children[0].moves

        flag = "exact"
        if best_value <= alpha_orig:
            flag = "upper"
        elif best_value >= beta_orig:
            flag = "lower"

        stored_sequence = best_sequence_tuple
        self._transposition_table[tt_key] = TTEntry(
            depth=depth,
            value=best_value,
            flag=flag,
            node_kind=node_kind,
            dice=dice,
            best_sequence=stored_sequence,
        )

        return best_value, best_sequence if want_sequence else None

    def _search_chance_node(
        self,
        state: DiceChessState,
        depth: int,
        alpha: float,
        beta: float,
        *,
        deadline: float,
    ) -> float:
        self._check_time(deadline)
        self._node_count += 1

        if state.is_terminal():
            return float(state.get_result(self.ai_color))

        if depth == 0:
            return evaluate_state(state, self.ai_color)

        tt_key = (polyglot.zobrist_hash(state.board), depth, "chance", None)
        tt_entry = self._transposition_table.get(tt_key)
        if tt_entry and tt_entry.depth >= depth and tt_entry.flag == "exact":
            return tt_entry.value

        expected_value = 0.0
        remaining_prob = 1.0

        for dice_tuple, probability in DICE_OUTCOMES:
            child_value, _ = self._search_decision_node(
                state,
                dice_tuple,
                depth,
                alpha,
                beta,
                want_sequence=False,
                deadline=deadline,
            )
            expected_value += probability * child_value
            remaining_prob -= probability

            max_possible = expected_value + remaining_prob * VALUE_MAX
            min_possible = expected_value - remaining_prob * VALUE_MAX
            if max_possible <= alpha:
                expected_value = max_possible
                break
            if min_possible >= beta:
                expected_value = min_possible
                break

        self._transposition_table[tt_key] = TTEntry(
            depth=depth,
            value=expected_value,
            flag="exact",
            node_kind="chance",
            dice=None,
        )
        return expected_value

    def _evaluate_leaf(
        self,
        state: DiceChessState,
        dice: DiceTuple,
        alpha: float,
        beta: float,
        deadline: float,
    ) -> float:
        if self._use_quiescence and self._should_enter_quiescence(state):
            return self._quiescence_search_capture_only(state, dice, alpha, beta, deadline)
        return evaluate_state(state, self.ai_color)

    def _should_enter_quiescence(self, state: DiceChessState) -> bool:
        return self._king_under_immediate_threat(state) or self._last_move_was_capture(state)

    def _quiescence_search_capture_only(
        self,
        state: DiceChessState,
        dice: DiceTuple,
        alpha: float,
        beta: float,
        deadline: float,
    ) -> float:
        self._check_time(deadline)
        self._node_count += 1

        sequences = generate_turn_sequences(state, dice)
        capture_children: List[_ChildInfo] = []
        for moves in sequences:
            next_state, capture_score, captures_king = self._analyze_sequence(state, moves)
            if capture_score <= 0.0:
                continue
            heuristic = (
                float(next_state.get_result(self.ai_color))
                if next_state.is_terminal()
                else evaluate_state(next_state, self.ai_color)
            )
            capture_children.append(
                _ChildInfo(
                    moves=tuple(moves),
                    state=next_state,
                    captures_king=captures_king,
                    capture_score=capture_score,
                    heuristic=heuristic,
                )
            )

        if not capture_children:
            return evaluate_state(state, self.ai_color)

        is_max_node = state.turn == self.ai_color
        ordered_children = self._order_children(capture_children, None, is_max_node)

        alpha_local = alpha
        beta_local = beta
        best_value = VALUE_MIN if is_max_node else VALUE_MAX

        for child in ordered_children:
            if child.state.is_terminal():
                child_value = float(child.state.get_result(self.ai_color))
            else:
                child_value = evaluate_state(child.state, self.ai_color)

            if is_max_node:
                best_value = max(best_value, child_value)
                alpha_local = max(alpha_local, best_value)
            else:
                best_value = min(best_value, child_value)
                beta_local = min(beta_local, best_value)

            if alpha_local >= beta_local:
                break

        return best_value

    def _king_under_immediate_threat(self, state: DiceChessState) -> bool:
        board = state.board
        king_square = board.king(board.turn)
        if king_square is None:
            return False
        return board.is_attacked_by(not board.turn, king_square)

    def _last_move_was_capture(self, state: DiceChessState) -> bool:
        board = state.board
        if not board.move_stack:
            return False
        move = board.pop()
        try:
            return board.is_capture(move)
        finally:
            board.push(move)

    def _order_children(
        self,
        children: Sequence[_ChildInfo],
        tt_sequence: Optional[Tuple[chess.Move, ...]],
        is_max_node: bool,
    ) -> List[_ChildInfo]:
        def sort_key(child: _ChildInfo) -> Tuple[int, int, float, float, int]:
            tt_bias = 0 if tt_sequence and child.moves == tt_sequence else 1
            king_bias = 0 if child.captures_king else 1
            capture_value_bias = -child.capture_score
            heuristic_bias = -child.heuristic if is_max_node else child.heuristic
            return (tt_bias, king_bias, capture_value_bias, heuristic_bias, len(child.moves))

        return sorted(children, key=sort_key)

    def _analyze_sequence(
        self,
        state: DiceChessState,
        moves: Sequence[chess.Move],
    ) -> Tuple[DiceChessState, float, bool]:
        next_state = state.clone()
        board = next_state.board
        original_turn = board.turn
        capture_score = 0.0
        captures_king = False

        for move in moves:
            captured_piece_type = self._captured_piece_type(board, move)
            if captured_piece_type is not None:
                capture_score += self._capture_value(captured_piece_type)
                if captured_piece_type == chess.KING:
                    captures_king = True
            board.turn = original_turn
            board.push(move)
            if next_state.is_terminal():
                captures_king = True
                break

        if not next_state.is_terminal():
            board.turn = not original_turn

        return next_state, capture_score, captures_king

    def _capture_value(self, piece_type: int) -> float:
        if piece_type == chess.KING:
            return float(WIN_SCORE)
        return PIECE_VALUES.get(piece_type, 0.0)

    def _captured_piece_type(self, board: chess.Board, move: chess.Move) -> Optional[int]:
        if not board.is_capture(move):
            return None
        if board.is_en_passant(move):
            return chess.PAWN
        piece_type = board.piece_type_at(move.to_square)
        if piece_type is None:
            return chess.PAWN
        return piece_type

    def _check_time(self, deadline: float) -> None:
        if time.perf_counter() >= deadline:
            raise SearchTimeout


class DiceChessEngine:
    """Convenience wrapper that rolls dice before searching."""

    def __init__(
        self,
        ai_color: chess.Color,
        *,
        max_depth: int = 3,
        debug: bool = False,
        rng: Optional[random.Random] = None,
        use_quiescence: bool = True,
    ) -> None:
        self.search_engine = SearchEngine(
            ai_color, max_depth=max_depth, debug=debug, use_quiescence=use_quiescence
        )
        self._rng = rng or random.Random()

    def roll_dice(self) -> List[int]:
        return [self._rng.randint(1, 6) for _ in range(3)]

    def play_best_turn(
        self,
        state: DiceChessState,
        max_time_seconds: float,
    ) -> Tuple[List[int], List[chess.Move]]:
        dice = self.roll_dice()
        moves = self.search_engine.search_best_action(state, dice, max_time_seconds)
        return dice, moves


