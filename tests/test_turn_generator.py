from __future__ import annotations

import chess

from dice_chess import (
    DiceChessState,
    TurnSequence,
    generate_annotated_turn_sequences,
    generate_turn_sequences,
)


def _sequences_to_uci(sequences: list[list[chess.Move]]) -> list[list[str]]:
    return [[move.uci() for move in seq] for seq in sequences]


def _annotated_to_uci(sequences: list[TurnSequence]) -> list[list[str]]:
    return [[move.uci() for move in seq.moves] for seq in sequences]


def test_knight_sequences_use_all_available_moves():
    state = DiceChessState.from_fen("4k3/8/8/8/8/8/8/1N2K3 w - - 0 1")
    dice = [2, 2, 5]  # two knight dice, one unusable queen die

    sequences = generate_turn_sequences(state, dice)

    assert sequences  # there should be at least one available action
    assert all(len(seq) == 2 for seq in sequences)

    uci_sequences = _sequences_to_uci(sequences)
    assert all(len(seq) == 2 for seq in uci_sequences)
    # Knights should move twice despite the unusable queen die.
    assert any("b1c3" in seq for seq in uci_sequences)


def test_unlocking_sequence_prefers_three_moves():
    state = DiceChessState.from_fen("7k/8/8/8/8/3P4/PP6/RBN4K w - - 0 1")
    dice = [4, 4, 3]  # two rook dice that depend on the bishop moving first

    sequences = generate_turn_sequences(state, dice)

    assert _sequences_to_uci(sequences) == [["b1c2", "a1b1", "b1a1"]]


def test_king_capture_sequences_always_kept():
    state = DiceChessState.from_fen("8/8/8/8/8/8/4k3/R3K3 w - - 0 1")
    dice = [4, 4, 6]

    annotated = generate_annotated_turn_sequences(state, dice)

    capture_sequences = [seq for seq in annotated if seq.captures_king]
    assert ["e1e2"] in _annotated_to_uci(capture_sequences)

    non_capture_lengths = {len(seq.moves) for seq in annotated if not seq.captures_king}
    assert non_capture_lengths
    assert max(non_capture_lengths) == 3


def test_no_moves_returns_pass_sequence():
    state = DiceChessState.from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
    dice = [1, 2, 3]

    annotated = generate_annotated_turn_sequences(state, dice)

    assert len(annotated) == 1
    assert annotated[0].moves == tuple()
    assert not annotated[0].captures_king

    raw_sequences = generate_turn_sequences(state, dice)
    assert raw_sequences == [[]]

