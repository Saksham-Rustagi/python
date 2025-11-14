from __future__ import annotations

import random
from typing import List, Optional, Sequence, Tuple

import chess

from .search import SearchEngine
from .state import DiceChessState


class DiceChessEngine:
    """Stateful engine that can play full Dice Chess games offline."""

    def __init__(
        self,
        ai_color: chess.Color,
        *,
        max_depth: int = 3,
        debug: bool = False,
        rng: Optional[random.Random] = None,
        use_quiescence: bool = True,
        state: Optional[DiceChessState] = None,
    ) -> None:
        self.ai_color = ai_color
        self.search_engine = SearchEngine(
            ai_color=ai_color,
            max_depth=max_depth,
            debug=debug,
            use_quiescence=use_quiescence,
        )
        self.state = state.clone() if state is not None else DiceChessState.from_start_position()
        self._rng = rng or random.Random()
        self._last_roll: Optional[List[int]] = None

    def set_position_from_fen(self, fen: str) -> None:
        """Loads a new game state from a FEN string."""

        self.state = DiceChessState.from_fen(fen)

    def load_state(self, state: DiceChessState) -> None:
        """Replaces the current state with a copy of `state`."""

        self.state = state.clone()

    def get_fen(self) -> str:
        """Returns the current board's FEN string."""

        return self.state.board.fen()

    def roll_dice(self) -> List[int]:
        """Rolls three dice to determine the available piece types."""

        roll = [self._rng.randint(1, 6) for _ in range(3)]
        self._last_roll = list(roll)
        return roll

    @property
    def last_roll(self) -> Optional[List[int]]:
        """Returns the most recent dice roll, if any."""

        return None if self._last_roll is None else list(self._last_roll)

    def play_best_turn(
        self,
        max_time_seconds: float,
    ) -> Tuple[List[int], List[chess.Move]]:
        """Rolls dice, searches for the best turn, applies it, and returns the result."""

        if self.state.turn != self.ai_color:
            raise ValueError("It is not the AI's turn to move.")

        dice = self.roll_dice()
        moves = self.search_engine.search_best_action(self.state, dice, max_time_seconds)
        self._apply_moves(moves)
        return dice, moves

    def apply_opponent_turn(self, moves: Sequence[chess.Move]) -> None:
        """Applies the opponent's turn to the internal state."""

        self._apply_moves(moves)

    def _apply_moves(self, moves: Sequence[chess.Move]) -> None:
        """Pushes `moves` onto the internal board, stopping on king capture."""

        board = self.state.board
        original_turn = board.turn

        for move in moves:
            board.turn = original_turn
            board.push(move)
            if self.state.is_terminal():
                break

        if not self.state.is_terminal():
            board.turn = not original_turn

