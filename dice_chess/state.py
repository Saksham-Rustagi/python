from __future__ import annotations

from typing import Optional

import chess

WIN_SCORE: int = 10_000


class DiceChessState:
    """Represents a Dice Chess position built on top of python-chess.

    Differences vs. standard chess:
        * Games end immediately when a king is captured; there is no checkmate.
        * Kings may move into, stay in, or move through check. Pseudo-legal move
          generation is therefore sufficient for most play (except castling,
          which python-chess already keeps legal by disallowing passing through
          attacked squares).
        * Dice rolls are *not* part of the state. Each turn consumes dice
          externally and simply asks this state for pseudo-legal moves that
          match the rolled piece types.
    """

    def __init__(self, board: Optional[chess.Board] = None) -> None:
        self.board = board.copy(stack=True) if board is not None else chess.Board()

    @property
    def turn(self) -> chess.Color:
        """Convenience accessor for the player to move."""
        return self.board.turn

    @turn.setter
    def turn(self, color: chess.Color) -> None:
        self.board.turn = color

    @classmethod
    def from_start_position(cls) -> "DiceChessState":
        """Creates a state at the standard chess initial position."""
        return cls(chess.Board())

    @classmethod
    def from_fen(cls, fen: str) -> "DiceChessState":
        """Creates a state from a FEN string."""
        return cls(chess.Board(fen=fen))

    def clone(self) -> "DiceChessState":
        """Returns a deep copy of this state, including move stack metadata."""
        return DiceChessState(self.board.copy(stack=True))

    def is_terminal(self) -> bool:
        """Returns True if either king is missing from the board."""
        return self.board.king(chess.WHITE) is None or self.board.king(chess.BLACK) is None

    def get_result(self, perspective_color: chess.Color) -> int:
        """Returns +WIN_SCORE/-WIN_SCORE/0 from the perspective of `perspective_color`."""
        white_alive = self.board.king(chess.WHITE) is not None
        black_alive = self.board.king(chess.BLACK) is not None

        if white_alive and black_alive:
            return 0

        if not white_alive and not black_alive:
            # Should be impossible, but stay deterministic.
            return 0

        winner = chess.WHITE if white_alive else chess.BLACK
        if winner == perspective_color:
            return WIN_SCORE
        return -WIN_SCORE


def apply_move(state: DiceChessState, move: chess.Move) -> DiceChessState:
    """Returns a new state with `move` applied to a clone of `state`."""

    next_state = state.clone()
    next_state.board.push(move)
    return next_state

