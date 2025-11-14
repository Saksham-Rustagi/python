from __future__ import annotations

import chess

from dice_chess.search import DiceChessEngine, SearchEngine
from dice_chess.state import DiceChessState
from dice_chess.turn_generator import generate_turn_sequences


def test_search_prefers_immediate_king_capture() -> None:
    state = DiceChessState.from_fen("4k3/8/8/8/4Q3/8/8/4K3 w - - 0 1")
    engine = SearchEngine(ai_color=chess.WHITE, max_depth=1)

    dice = [5, 2, 1]  # queen plus unusable dice ensures a single queen move
    best_sequence = engine.search_best_action(state, dice, max_time_seconds=1.0)

    assert best_sequence == [chess.Move.from_uci("e4e8")]


def test_search_avoids_sequence_min_can_punish() -> None:
    state = DiceChessState.from_fen("3r3k/8/3p4/8/3Q4/8/8/4K3 w - - 0 1")
    engine = SearchEngine(ai_color=chess.WHITE, max_depth=2)
    dice = [5, 1, 1]

    sequences = generate_turn_sequences(state, dice)
    capture_sequence = [chess.Move.from_uci("d4d6")]
    assert capture_sequence in sequences

    best_sequence = engine.search_best_action(state, dice, max_time_seconds=1.0)

    assert best_sequence != capture_sequence


def test_search_returns_pass_when_no_matching_piece_type() -> None:
    state = DiceChessState.from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
    engine = SearchEngine(ai_color=chess.WHITE, max_depth=1)

    dice = [1, 1, 1]  # pawns only, but no pawns exist
    best_sequence = engine.search_best_action(state, dice, max_time_seconds=1.0)

    assert best_sequence == []


class _StubRandom:
    def __init__(self, values):
        self._values = list(values)
        self._index = 0

    def randint(self, _a: int, _b: int) -> int:
        value = self._values[self._index]
        self._index = (self._index + 1) % len(self._values)
        return value


def test_dice_chess_engine_rolls_dice_and_plays_turn() -> None:
    state = DiceChessState.from_fen("4k3/8/8/8/4Q3/8/8/4K3 w - - 0 1")
    stub_rng = _StubRandom([5, 5, 6])
    engine = DiceChessEngine(ai_color=chess.WHITE, max_depth=1, rng=stub_rng)

    dice, moves = engine.play_best_turn(state, max_time_seconds=1.0)

    assert dice == [5, 5, 6]
    expected_moves = engine.search_engine.search_best_action(state, dice, 1.0)
    assert moves == expected_moves

