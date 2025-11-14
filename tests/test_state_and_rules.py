import chess

from dice_chess.rules import (
    generate_pseudo_legal_moves_for_piece_type,
    get_result,
    is_terminal,
)
from dice_chess.state import DiceChessState, WIN_SCORE, apply_move


def test_king_can_move_into_check():
    state = DiceChessState.from_fen("4r3/8/8/8/8/8/8/4K3 w - - 0 1")
    king_moves = generate_pseudo_legal_moves_for_piece_type(state, 6)

    assert chess.Move.from_uci("e1e2") in king_moves


def test_king_capture_sets_terminal_result():
    state = DiceChessState.from_fen("8/8/8/8/8/8/4k3/4K3 w - - 0 1")
    capture_move = chess.Move.from_uci("e1e2")

    next_state = apply_move(state, capture_move)

    assert is_terminal(next_state)
    assert get_result(next_state, chess.WHITE) == WIN_SCORE
    assert get_result(next_state, chess.BLACK) == -WIN_SCORE


def test_castling_still_blocks_when_passing_through_check():
    state = DiceChessState.from_fen("8/8/b7/8/8/8/8/R3K2R w KQ - 0 1")
    king_moves = generate_pseudo_legal_moves_for_piece_type(state, 6)

    assert chess.Move.from_uci("e1g1") not in king_moves


def test_en_passant_captures_remain_available():
    state = DiceChessState.from_fen("8/8/8/3pP3/8/8/8/8 w - d6 0 1")
    pawn_moves = generate_pseudo_legal_moves_for_piece_type(state, 1)

    assert chess.Move.from_uci("e5d6") in pawn_moves


def test_pawn_promotion_moves_include_queen_by_default():
    state = DiceChessState.from_fen("8/P7/8/8/8/8/8/k6K w - - 0 1")
    pawn_moves = generate_pseudo_legal_moves_for_piece_type(state, 1)

    assert chess.Move.from_uci("a7a8q") in pawn_moves

