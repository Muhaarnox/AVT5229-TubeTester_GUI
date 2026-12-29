"""Tube bases: pin sets and positions in the bottom view.

The numbering direction is the property a wrong drawing gets wrong: a
socket wired from a counter-clockwise picture puts every electrode on the
mirror pin. So the pins below are checked as a sequence (each next pin a
pitch further clockwise), the mirror view as the reverse, and the mark
position as the empty slot of a miniature base.
"""
from __future__ import annotations

import pytest

from lm19.tube_bases import (
    BASE_B7G,
    BASE_GEOMETRY,
    BASE_JUMBO4,
    BASE_NOVAL,
    BASE_OCTAL,
    BASE_RIMLOCK,
    BASE_SEPTAR,
    BASE_UX4,
    KNOWN_BASES,
    MARK_GAP,
    MARK_BAYONET,
    MARK_NONE,
    MARK_RIM_PIP,
    MARK_SPIGOT_KEY,
    MARKS,
    mark_angle,
    pin_angles,
    pin_numbers,
)

FULL_TURN = 360.0
EIGHT_PITCH = 45.0
NOVAL_PITCH = 36.0
B7G_PITCH = 45.0
# RCA 829B (7-63), outline 92CM-6397R5, bottom view: pins 7 and 1 at 26
# degrees either side of the line opposite pin 4, then 52, 51 and 51
# degrees on each side to pin 4; so clockwise from pin 4 round to it again
SEPTAR_STEPS_FROM_PIN_4 = (51.0, 51.0, 52.0, 26.0 + 26.0, 52.0, 51.0, 51.0)


def _clockwise_step(a: float, b: float) -> float:
    return (b - a) % FULL_TURN


class TestPinSets:
    @pytest.mark.parametrize("base, count", [
        (BASE_NOVAL, 9), (BASE_B7G, 7), (BASE_OCTAL, 8), (BASE_RIMLOCK, 8),
        (BASE_UX4, 4), (BASE_JUMBO4, 4), (BASE_SEPTAR, 7)])
    def test_every_base_numbers_its_pins_from_one(self, base, count):
        assert pin_numbers(base) == tuple(range(1, count + 1))

    def test_the_registry_is_the_geometry_table(self):
        assert KNOWN_BASES == frozenset(BASE_GEOMETRY)
        assert all(g.mark in MARKS for g in BASE_GEOMETRY.values())

    def test_an_unknown_base_is_an_error_not_an_empty_set(self):
        with pytest.raises(KeyError):
            pin_numbers("loctal-unknown")


class TestClockwiseNumbering:
    @pytest.mark.parametrize("base, pitch", [
        (BASE_NOVAL, NOVAL_PITCH), (BASE_B7G, B7G_PITCH),
        (BASE_OCTAL, EIGHT_PITCH), (BASE_RIMLOCK, EIGHT_PITCH)])
    def test_each_next_pin_sits_one_pitch_clockwise(self, base, pitch):
        angles = pin_angles(base)
        pins = sorted(angles)
        for a, b in zip(pins, pins[1:]):
            assert _clockwise_step(angles[a], angles[b]) == pytest.approx(pitch)

    @pytest.mark.parametrize("base, pitch", [(BASE_NOVAL, NOVAL_PITCH),
                                             (BASE_B7G, B7G_PITCH)])
    def test_the_gap_of_a_miniature_base_is_at_the_mark(self, base, pitch):
        angles = pin_angles(base)
        assert BASE_GEOMETRY[base].mark == MARK_GAP
        # pin 1 one pitch after the mark, the last pin one pitch before it
        assert angles[1] == pytest.approx(pitch)
        assert angles[max(angles)] == pytest.approx(FULL_TURN - pitch)

    @pytest.mark.parametrize("base, mark", [(BASE_OCTAL, MARK_SPIGOT_KEY),
                                            (BASE_RIMLOCK, MARK_RIM_PIP)])
    def test_an_eight_pin_mark_sits_between_the_last_pin_and_pin_one(self, base, mark):
        angles = pin_angles(base)
        assert BASE_GEOMETRY[base].mark == mark
        assert angles[1] == pytest.approx(EIGHT_PITCH / 2)
        assert angles[8] == pytest.approx(FULL_TURN - EIGHT_PITCH / 2)

    def test_a_ux4_base_has_its_heavy_filament_pins_at_the_bottom(self):
        geometry = BASE_GEOMETRY[BASE_UX4]
        angles = pin_angles(BASE_UX4)
        assert geometry.mark == MARK_NONE
        assert geometry.heavy_pins == frozenset({1, 4})
        for pin in geometry.heavy_pins:
            assert 90.0 < angles[pin] < 270.0
        pins = sorted(angles)
        steps = [_clockwise_step(angles[a], angles[b]) for a, b in zip(pins, pins[1:])]
        assert all(0.0 < s < 180.0 for s in steps)

    def test_a_jumbo_base_has_four_equal_pins_and_its_bayonet_between_2_and_3(self):
        # RCA 211 (1950): pins on the corners of a square, numbered clockwise
        # in the bottom view, the bayonet pin of the shell above pins 2 and 3
        geometry = BASE_GEOMETRY[BASE_JUMBO4]
        angles = pin_angles(BASE_JUMBO4)
        assert geometry.mark == MARK_BAYONET and geometry.heavy_pins == frozenset()
        pins = sorted(angles)
        steps = [_clockwise_step(angles[a], angles[b]) for a, b in zip(pins, pins[1:])]
        assert steps == [pytest.approx(90.0)] * 3
        assert _clockwise_step(angles[2], 0.0) == pytest.approx(45.0)
        assert _clockwise_step(0.0, angles[3]) == pytest.approx(45.0)

    def test_a_septar_numbers_clockwise_from_its_heavy_cathode_pin_at_the_mark(self):
        geometry = BASE_GEOMETRY[BASE_SEPTAR]
        angles = pin_angles(BASE_SEPTAR)
        assert geometry.mark == MARK_NONE and geometry.heavy_pins == frozenset({4})
        assert angles[4] == pytest.approx(0.0)
        order = (4, 5, 6, 7, 1, 2, 3, 4)
        steps = [_clockwise_step(angles[a], angles[b]) for a, b in zip(order, order[1:])]
        assert steps == [pytest.approx(s) for s in SEPTAR_STEPS_FROM_PIN_4]
        # the two sides mirror each other across the line through pin 4
        for left, right in ((3, 5), (2, 6), (1, 7)):
            assert angles[left] + angles[right] == pytest.approx(FULL_TURN)


class TestTurnAndMirror:
    def test_a_turn_moves_every_pin_and_the_mark_alike(self):
        turn = 18.0
        plain = pin_angles(BASE_NOVAL)
        turned = pin_angles(BASE_NOVAL, turn_deg=turn)
        for pin in plain:
            assert _clockwise_step(plain[pin], turned[pin]) == pytest.approx(turn)
        assert mark_angle(turn_deg=turn) == pytest.approx(turn)

    def test_the_view_from_above_runs_the_numbering_counter_clockwise(self):
        above = pin_angles(BASE_OCTAL, from_above=True)
        pins = sorted(above)
        for a, b in zip(pins, pins[1:]):
            assert _clockwise_step(above[a], above[b]) == pytest.approx(
                FULL_TURN - EIGHT_PITCH)

    def test_mirroring_a_turned_base_mirrors_the_turned_picture(self):
        turn = 45.0
        turned = pin_angles(BASE_B7G, turn_deg=turn)
        mirrored = pin_angles(BASE_B7G, turn_deg=turn, from_above=True)
        for pin in turned:
            wrap = (turned[pin] + mirrored[pin]) % FULL_TURN
            assert min(wrap, FULL_TURN - wrap) == pytest.approx(0.0, abs=1e-9)
        assert mark_angle(turn_deg=turn, from_above=True) == pytest.approx(
            FULL_TURN - turn)
