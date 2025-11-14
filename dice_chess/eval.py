from __future__ import annotations

from typing import Dict, Iterable, Tuple

import chess

from .rules import DIE_TO_PIECE_TYPE, generate_pseudo_legal_moves_for_piece_type
from .state import DiceChessState, WIN_SCORE

PIECE_VALUES: Dict[int, float] = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.05,
    chess.BISHOP: 3.25,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.25,
}

# Evaluation weights (tunable).
MATERIAL_WEIGHT = 1.0
KING_SAFETY_WEIGHT = 35.0
MOBILITY_WEIGHT = 0.12
DEAD_DICE_PENALTY = 0.7
CENTER_CONTROL_WEIGHT = 0.4
PAWN_SHIELD_WEIGHT = 0.3
PROMOTION_WEIGHT = 0.4

# Constants for king pressure calculations.
KING_ATTACK_BASE = 6.0
KING_ATTACK_PER_ATTACKER = 2.5
KING_ATTACK_PIECE_VALUE_FACTOR = 4.0

PRIMARY_CENTER = {chess.D4, chess.E4, chess.D5, chess.E5}
EXTENDED_CENTER = PRIMARY_CENTER | {
    chess.C3,
    chess.C4,
    chess.C5,
    chess.C6,
    chess.D3,
    chess.E3,
    chess.D6,
    chess.E6,
    chess.F3,
    chess.F4,
    chess.F5,
    chess.F6,
}


def evaluate_state(state: DiceChessState, perspective_color: chess.Color) -> float:
    """Returns a heuristic evaluation from the perspective of `perspective_color`."""

    if state.is_terminal():
        return float(state.get_result(perspective_color))

    board = state.board
    opponent = not perspective_color

    material_diff = _material_value(board, perspective_color) - _material_value(
        board, opponent
    )

    king_pressure_for = _king_pressure(board, perspective_color, opponent)
    king_pressure_against = _king_pressure(board, opponent, perspective_color)

    mobility_for, dead_dice_for = _mobility_metrics(state, perspective_color)
    mobility_against, dead_dice_against = _mobility_metrics(state, opponent)

    center_control_diff = _center_control(board, perspective_color) - _center_control(
        board, opponent
    )

    pawn_shield_diff = _pawn_shield_score(board, perspective_color) - _pawn_shield_score(
        board, opponent
    )

    promotion_diff = _promotion_potential(board, perspective_color) - _promotion_potential(
        board, opponent
    )

    score = 0.0
    score += MATERIAL_WEIGHT * material_diff
    score += KING_SAFETY_WEIGHT * (king_pressure_for - king_pressure_against)
    score += MOBILITY_WEIGHT * (mobility_for - mobility_against)
    score += DEAD_DICE_PENALTY * (dead_dice_against - dead_dice_for)
    score += CENTER_CONTROL_WEIGHT * center_control_diff
    score += PAWN_SHIELD_WEIGHT * pawn_shield_diff
    score += PROMOTION_WEIGHT * promotion_diff

    return score


def _material_value(board: chess.Board, color: chess.Color) -> float:
    value = 0.0
    for piece_type, piece_value in PIECE_VALUES.items():
        value += piece_value * len(board.pieces(piece_type, color))
    return value


def _king_pressure(
    board: chess.Board, attacker: chess.Color, target: chess.Color
) -> float:
    king_square = board.king(target)
    if king_square is None:
        return float(WIN_SCORE)

    attackers = board.attackers(attacker, king_square)
    if not attackers:
        return 0.0

    unique_piece_types = set()
    weighted_attackers = 0.0
    for square in attackers:
        piece_type = board.piece_type_at(square)
        if piece_type is None:
            continue
        unique_piece_types.add(piece_type)
        weighted_attackers += PIECE_VALUES.get(piece_type, 1.0)

    diversity_term = KING_ATTACK_BASE * len(unique_piece_types)
    attacker_term = KING_ATTACK_PER_ATTACKER * len(attackers)
    value_term = KING_ATTACK_PIECE_VALUE_FACTOR * weighted_attackers
    return diversity_term + attacker_term + value_term


def _mobility_metrics(state: DiceChessState, color: chess.Color) -> Tuple[int, int]:
    board = state.board
    original_turn = board.turn
    board.turn = color
    try:
        total_moves = 0
        zero_piece_types = 0
        for die in DIE_TO_PIECE_TYPE.keys():
            moves = generate_pseudo_legal_moves_for_piece_type(state, die)
            move_count = len(moves)
            total_moves += move_count
            if move_count == 0:
                zero_piece_types += 1
        return total_moves, zero_piece_types
    finally:
        board.turn = original_turn


def _center_control(board: chess.Board, color: chess.Color) -> float:
    primary = sum(len(board.attackers(color, square)) for square in PRIMARY_CENTER)
    extended = sum(len(board.attackers(color, square)) for square in EXTENDED_CENTER)
    return primary + 0.5 * extended


def _pawn_shield_score(board: chess.Board, color: chess.Color) -> float:
    king_square = board.king(color)
    if king_square is None:
        return 0.0

    rank = chess.square_rank(king_square)
    file_idx = chess.square_file(king_square)
    direction = 1 if color == chess.WHITE else -1
    score = 0.0

    for file_delta in (-1, 0, 1):
        target_file = file_idx + file_delta
        if not 0 <= target_file < 8:
            continue
        first_rank = rank + direction
        second_rank = rank + 2 * direction
        if 0 <= first_rank < 8:
            square = chess.square(target_file, first_rank)
            if board.piece_at(square) == chess.Piece(chess.PAWN, color):
                score += 1.0
        if 0 <= second_rank < 8:
            square = chess.square(target_file, second_rank)
            if board.piece_at(square) == chess.Piece(chess.PAWN, color):
                score += 0.5
    return score


def _promotion_potential(board: chess.Board, color: chess.Color) -> float:
    pawns = board.pieces(chess.PAWN, color)
    if not pawns:
        return 0.0

    total = 0.0
    for square in pawns:
        rank = chess.square_rank(square)
        advancement = rank if color == chess.WHITE else 7 - rank
        # Pawns on the starting rank contribute minimally; advanced pawns contribute more.
        total += max(0.0, advancement - 1) / 5.0
    return total


