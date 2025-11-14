from __future__ import annotations

from typing import Dict, List

import chess

from .state import DiceChessState, WIN_SCORE

# Mapping from die result (1-6) to python-chess piece type constants.
DIE_TO_PIECE_TYPE: Dict[int, chess.PieceType] = {
    1: chess.PAWN,
    2: chess.KNIGHT,
    3: chess.BISHOP,
    4: chess.ROOK,
    5: chess.QUEEN,
    6: chess.KING,
}


def generate_pseudo_legal_moves_for_piece_type(
    state: DiceChessState, piece_type: int
) -> List[chess.Move]:
    """Returns all pseudo-legal moves for the current player using `piece_type`.

    We deliberately use `board.pseudo_legal_moves` instead of `board.legal_moves`
    so that kings are allowed to move into or remain in check, as specified by
    the Dice Chess rules. python-chess still enforces the standard castling
    restriction that the king cannot castle through or into attacked squares,
    which matches dicechess.net's behavior.
    """

    if piece_type not in DIE_TO_PIECE_TYPE:
        raise ValueError("piece_type must be an integer between 1 (Pawn) and 6 (King).")

    board = state.board
    desired_piece_type = DIE_TO_PIECE_TYPE[piece_type]

    moves: List[chess.Move] = []
    for move in board.pseudo_legal_moves:
        origin_piece = board.piece_type_at(move.from_square)
        if origin_piece == desired_piece_type:
            moves.append(move)
    return moves


def is_terminal(state: DiceChessState) -> bool:
    """Returns True if the game ended via king capture."""

    return state.is_terminal()


def get_result(state: DiceChessState, perspective_color: chess.Color) -> int:
    """Thin wrapper around `DiceChessState.get_result` for convenience."""

    return state.get_result(perspective_color)

