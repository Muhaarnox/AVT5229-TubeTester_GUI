"""The screen level a scan of several levels is analysed at, until
somebody chooses another.

The list of calculation levels used to stand on its first entry — the
lowest level of the scan. A power pentode is all but cut off there: the
analysis of a measurement shown from Compare gave a quiescent current of
a fraction of a milliamp, tens of percent of distortion and an
efficiency above 100 %, without a word. The list now starts on the level
nearest to the catalogue point of the tube whose data are shown (the
highest where the catalogue names none), follows the levels of a running
scan by the same rule, and leaves alone a level somebody chose.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Sequence, Tuple

import pytest


from app.main_window import MainWindow
from lm19.config import LampConfig
from lm19.plotting.grids import is_screen_voltage, level_to_start_with

pytestmark = [pytest.mark.smoke_ui]

# ── module local constants ──
OVERLAY_SID = 1
SCAN_SID = 0
# how far the levels of a test stand from the catalogue screen voltage:
# the nearest one, and those far below and far above it
NEAR_V = 4.0
BELOW_V = 30.0
FAR_V = 60.0
# the catalogue screen voltages of the two tubes of a test differ by more
# than the levels around either of them span
APART_V = 2.0 * NEAR_V + 1.0


def _two_tubes(window: MainWindow) -> Tuple[LampConfig, LampConfig]:
    """Two tubes of the catalogue with a screen, whose catalogue screen
    voltages stand apart — picked by what their entries hold."""
    with_screen = [lamp for lamp in window.lamps
                   if not lamp.is_triode
                   and is_screen_voltage(lamp.ug2 - FAR_V)]
    for one in with_screen:
        for other in with_screen:
            if other.ug2 - one.ug2 > APART_V:
                return one, other
    pytest.fail("the catalogue has no two tubes with screen voltages apart")


def _select(window: MainWindow, lamp: LampConfig) -> None:
    index = window.lamp_combo.findText(lamp.tube_type)
    assert index >= 0
    window.lamp_combo.setCurrentIndex(index)


def _levels_between(one: LampConfig, other: LampConfig) -> List[float]:
    """Four levels: the second is the nearest to the catalogue point of
    ``one``, the third — to that of ``other``; neither is the first or
    the last of the list."""
    return [one.ug2 - FAR_V, one.ug2 + NEAR_V,
            other.ug2 - NEAR_V, other.ug2 + FAR_V]


def _levels_around(lamp: LampConfig) -> List[float]:
    """Four ascending levels, the third the nearest to the catalogue
    point of the tube."""
    return [lamp.ug2 - FAR_V, lamp.ug2 - BELOW_V,
            lamp.ug2 + NEAR_V, lamp.ug2 + FAR_V]


def _points(levels: Sequence[float], tube: Optional[str] = None,
            sid: int = OVERLAY_SID) -> List[Dict]:
    points = [{"ua": ua, "ug1": ug1, "ug2": level, "ig2": 1.0,
               "ia": 0.1 * ua + 2.0 * (ug1 + 12.0) + 0.02 * level,
               "series_id": sid}
              for level in levels
              for ug1 in (-9.0, -7.0, -5.0, -3.0)
              for ua in (50.0, 100.0, 150.0, 200.0, 250.0)]
    if tube is not None:
        for point in points:
            point.update(lamp_type=tube, lamp_id="x")
    return points


def _show(window: MainWindow, points: List[Dict]) -> None:
    """Show a measurement from Compare."""
    window._on_compare_show_main_plot(
        points, {OVERLAY_SID: "shown"}, {}, {OVERLAY_SID: False})


def _scan_brings(window: MainWindow, levels: Sequence[float]) -> None:
    """The current scan has got as far as these screen levels."""
    window.plot_mgr.points = _points(levels, sid=SCAN_SID)
    window.plot_mgr.refresh_ug2_combos(window.plot_mgr.points)


def _level(window: MainWindow) -> float:
    return float(window.ug2_calc_combo.currentText())


def _choose(window: MainWindow, level: float) -> None:
    """The user picks a level in the list."""
    index = window.ug2_calc_combo.findText(f"{level:g}")
    assert index >= 0
    window.ug2_calc_combo.setCurrentIndex(index)


class TestTheLevelThatStandsForAScan:
    """``level_to_start_with``."""

    def test_the_nearest_to_the_catalogue_point(self) -> None:
        """Neither the first nor the highest of them, and in whatever
        order the levels come."""
        assert level_to_start_with([150.0, 200.0, 260.0, 300.0], 250.0) == 260.0
        assert level_to_start_with([300.0, 260.0, 150.0, 200.0], 250.0) == 260.0

    def test_a_catalogue_point_outside_the_levels(self) -> None:
        assert level_to_start_with([150.0, 200.0, 220.0], 400.0) == 220.0
        assert level_to_start_with([150.0, 200.0, 220.0], 90.0) == 150.0

    def test_the_highest_where_the_catalogue_names_none(self) -> None:
        """Not the nearest to "zero volts", which is the lowest."""
        assert level_to_start_with([200.0, 300.0, 150.0], 0.0) == 300.0

    def test_a_voltage_no_screen_stands_at_is_no_catalogue_point(
        self,
    ) -> None:
        """What the channel of a tube without a screen reads is below
        any level; taken for a catalogue point it would give the
        lowest."""
        reading = 1.0
        assert not is_screen_voltage(reading)
        assert level_to_start_with([150.0, 300.0, 200.0], reading) == 300.0

    def test_a_single_level_is_that_level(self) -> None:
        assert level_to_start_with([99.0], 250.0) == 99.0
        assert level_to_start_with([99.0], 0.0) == 99.0

    def test_no_levels_no_answer(self) -> None:
        assert level_to_start_with([], 250.0) is None
        assert level_to_start_with((), 0.0) is None


class TestAMeasurementShownFromCompare:

    def test_the_list_starts_on_the_level_of_the_catalogue_point(
        self, window: MainWindow,
    ) -> None:
        one, other = _two_tubes(window)
        _select(window, one)
        levels = _levels_between(one, other)
        _show(window, _points(levels, one.tube_type))
        combo = window.ug2_calc_combo
        assert [float(combo.itemText(i)) for i in range(combo.count())] == \
            sorted(levels)
        assert _level(window) == pytest.approx(one.ug2 + NEAR_V)
        assert 0 < combo.currentIndex() < combo.count() - 1

    def test_the_tube_of_the_data_decides_not_the_one_selected(
        self, window: MainWindow,
    ) -> None:
        one, other = _two_tubes(window)
        levels = _levels_between(one, other)
        _select(window, other)
        _show(window, _points(levels, one.tube_type))
        assert _level(window) == pytest.approx(one.ug2 + NEAR_V)

    def test_and_the_other_way_round(self, window: MainWindow) -> None:
        one, other = _two_tubes(window)
        levels = _levels_between(one, other)
        _select(window, one)
        _show(window, _points(levels, other.tube_type))
        assert _level(window) == pytest.approx(other.ug2 - NEAR_V)

    def test_data_of_a_tube_nobody_named_take_the_tube_selected(
        self, window: MainWindow,
    ) -> None:
        one, other = _two_tubes(window)
        levels = _levels_between(one, other)
        _select(window, other)
        _show(window, _points(levels))
        assert _level(window) == pytest.approx(other.ug2 - NEAR_V)
        _select(window, one)
        window.ug2_calc_combo.clear()
        _show(window, _points(levels))
        assert _level(window) == pytest.approx(one.ug2 + NEAR_V)

    def test_a_tube_whose_card_names_no_screen_voltage_starts_on_the_highest(
        self, window: MainWindow,
    ) -> None:
        one, other = _two_tubes(window)
        levels = _levels_between(one, other)
        window.plot_mgr.lamp_of_data = lambda _sid: dataclasses.replace(
            one, ug2=0.0)
        _show(window, _points(levels, one.tube_type))
        assert _level(window) == pytest.approx(max(levels))

    def test_the_analysis_is_given_that_level(
        self, window: MainWindow,
    ) -> None:
        one, other = _two_tubes(window)
        _select(window, one)
        points = _points(_levels_between(one, other), one.tube_type)
        _show(window, points)
        wanted = one.ug2 + NEAR_V
        assert window.amplifier.stage.level_of_the_list() == pytest.approx(wanted)
        assert window.plot_mgr.select_ug2_calc(points) == pytest.approx(wanted)


class TestTheLevelsOfARunningScan:
    """A scan brings its screen levels one by one: the list goes on to
    the level nearest to the catalogue point as the levels arrive, and
    does not stay on the first of them."""

    def test_the_list_follows_them(self, window: MainWindow) -> None:
        one, _other = _two_tubes(window)
        _select(window, one)
        levels = _levels_around(one)
        stood_on = []
        for count in range(1, len(levels) + 1):
            _scan_brings(window, levels[:count])
            stood_on.append(_level(window))
        assert stood_on == pytest.approx(
            [levels[0], levels[1], levels[2], levels[2]])

    def test_a_level_the_user_chose_stays(self, window: MainWindow) -> None:
        one, _other = _two_tubes(window)
        _select(window, one)
        levels = _levels_around(one)
        _scan_brings(window, levels[:2])
        _choose(window, levels[0])
        _scan_brings(window, levels)
        assert _level(window) == pytest.approx(levels[0])

    def test_and_when_it_is_the_one_the_list_already_stood_on(
        self, window: MainWindow,
    ) -> None:
        """Chosen by the user, the level is the user's — also where the
        program had put the list on that very level before."""
        one, _other = _two_tubes(window)
        _select(window, one)
        levels = _levels_around(one)
        _scan_brings(window, levels[:2])
        assert _level(window) == pytest.approx(levels[1])
        _choose(window, levels[0])
        _choose(window, levels[1])
        _scan_brings(window, levels)
        assert _level(window) == pytest.approx(levels[1])

    def test_a_chosen_level_that_is_gone_gives_way_to_the_catalogue_one(
        self, window: MainWindow,
    ) -> None:
        """Not to the first of the list."""
        one, _other = _two_tubes(window)
        _select(window, one)
        levels = _levels_around(one)
        _scan_brings(window, levels[:2])
        _choose(window, levels[0])
        _scan_brings(window, levels[1:])
        assert _level(window) == pytest.approx(levels[2])
        assert window.ug2_calc_combo.currentIndex() == 1

    def test_the_same_levels_drawn_again_keep_the_level(
        self, window: MainWindow,
    ) -> None:
        one, _other = _two_tubes(window)
        _select(window, one)
        levels = _levels_around(one)
        _scan_brings(window, levels)
        _scan_brings(window, levels)
        assert _level(window) == pytest.approx(levels[2])
        _choose(window, levels[3])
        _scan_brings(window, levels)
        assert _level(window) == pytest.approx(levels[3])
