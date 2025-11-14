"""Core helpers for the dicechess.net 3-dice Dice Chess variant.

Unlike orthodox chess, games end by capturing the opposing king, and the king
may move into or remain in check. We therefore expose pseudo-legal move
generation while still delegating base move semantics (including castling
constraints, en passant, and promotion) to python-chess.
"""

from .engine import DiceChessEngine
from .rules import (
    DIE_TO_PIECE_TYPE,
    generate_pseudo_legal_moves_for_piece_type,
    get_result,
    is_terminal,
)
from .state import DiceChessState, WIN_SCORE, apply_move
from .turn_generator import (
    TurnSequence,
    generate_annotated_turn_sequences,
    generate_turn_sequences,
)

__all__ = [
    "DiceChessEngine",
    "DIE_TO_PIECE_TYPE",
    "DiceChessState",
    "WIN_SCORE",
    "apply_move",
    "TurnSequence",
    "generate_pseudo_legal_moves_for_piece_type",
    "generate_turn_sequences",
    "generate_annotated_turn_sequences",
    "get_result",
    "is_terminal",
]

