"""The model grid "from data" stands on the measured grid levels.

Its step used to be a tenth of the measured range: seven levels two
volts apart gave model curves every 1.2 V — between the measured ones,
so that a fit could not be compared curve to curve. The same of the
screen: its step used to be what lies between two readings of one level.
"""

from __future__ import annotations

from typing import Dict, List

import pytest

from PySide6.QtWidgets import QApplication

import app.model_dialog as model_dialog
from app.model_dialog import ModelDialog
from lm19.analysis import grid_levels, snap_grid_levels

pytestmark = [pytest.mark.smoke_ui]


def _scan(levels: List[float], jitter: float = 0.0) -> List[Dict]:
    """A triode scan: the grid voltage of a level is read with every
    point, a little differently each time."""
    points = []
    for index, level in enumerate(levels):
        for step, ua in enumerate(range(0, 301, 25)):
            read = level + jitter * ((index + step) % 3 - 1)
            points.append({"ua": float(ua), "ug1": read,
                           "ia": max(0.0, 2.0 * (level + ua / 20.0))})
    return points


def _pentode_scan(screens: List[float]) -> List[Dict]:
    """A pentode's scan: the screen is read back a volt to either side of
    what it was set to."""
    points = []
    for screen in screens:
        for index, point in enumerate(_scan([-8.0, -6.0, -4.0])):
            points.append({**point, "ug2": screen + float(index % 3 - 1), "ig2": 2.0})
    return points


def _dialog(points: List[Dict], is_triode: bool = True) -> ModelDialog:
    dialog = ModelDialog(points=points, is_triode=is_triode)
    combo = dialog.grid_source_combo
    combo.setCurrentIndex(combo.findData(model_dialog._GRID_FROM_DATA))
    dialog._fill_grid_from_source()
    return dialog


class TestTheGridFromDataStandsOnTheMeasuredLevels:

    @pytest.mark.parametrize("levels, spacing", [
        ([-12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0], 2.0),
        ([float(u) for u in range(-20, 1)], 1.0),
        ([-9.0, -7.5, -6.0, -4.5, -3.0], 1.5),
    ])
    def test_its_step_is_their_spacing(
            self, qapp: QApplication, levels: List[float],
            spacing: float) -> None:
        dialog = _dialog(_scan(levels))
        assert dialog.ug1_step.value() == pytest.approx(spacing)
        # a tenth of the range would be another step
        assert spacing != pytest.approx((levels[-1] - levels[0]) / 10.0)
        assert dialog.ug1_start.value() == pytest.approx(levels[0])
        assert dialog.ug1_stop.value() == pytest.approx(levels[-1])

    def test_the_model_curves_lie_on_the_measured_ones(
            self, qapp: QApplication) -> None:
        levels = [-12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0]
        grid = _dialog(_scan(levels))._build_grid()
        start, stop, step = grid.ug1
        made = [start + n * step
                for n in range(int(round((stop - start) / step)) + 1)]
        assert made == pytest.approx(levels)

    def test_the_readings_of_one_level_are_one_level(
            self, qapp: QApplication) -> None:
        """Readings a few millivolts apart are not levels of their
        own: their differences are not the spacing."""
        points = _scan([float(u) for u in range(-10, 1)], jitter=0.004)
        assert len({p["ug1"] for p in points}) > 11
        assert len(grid_levels(snap_grid_levels(points))) == 11
        assert _dialog(points).ug1_step.value() == pytest.approx(1.0)

    def test_uneven_levels_take_the_spacing_most_of_them_have(
            self, qapp: QApplication) -> None:
        levels = [-20.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0]
        assert _dialog(_scan(levels)).ug1_step.value() == pytest.approx(2.0)

    def test_one_level_has_no_spacing(self, qapp: QApplication) -> None:
        dialog = _dialog(_scan([-6.0]))
        assert dialog.ug1_step.value() == dialog.ug1_step.minimum()

    @pytest.mark.parametrize("screens, step", [
        ([200.0, 250.0], 50.0),
        ([150.0, 175.0, 200.0, 225.0], 25.0),
    ])
    def test_the_screens_are_those_the_supply_was_set_to(
            self, qapp: QApplication, screens: List[float],
            step: float) -> None:
        points = _pentode_scan(screens)
        # one level is read as three
        assert len({p["ug2"] for p in points}) == 3 * len(screens)
        made = _dialog(points, is_triode=False)._build_grid().ug2
        assert made == pytest.approx((screens[0], screens[-1], step))

    def test_a_screen_a_protection_took_off_is_no_level(
            self, qapp: QApplication) -> None:
        points = _pentode_scan([200.0, 250.0])
        for point in points[:4]:
            point.update(ug2=0.0, ia=0.0, ig2=0.0)
        made = _dialog(points, is_triode=False)._build_grid().ug2
        assert made == pytest.approx((200.0, 250.0, 50.0))

    def test_the_grid_of_the_scan_settings_is_another_matter(
            self, qapp: QApplication) -> None:
        dialog = ModelDialog(
            points=_scan([-12.0, -10.0, -8.0, -6.0]), is_triode=True,
            scan_settings={"ug1_start": -20.0, "ug1_stop": 0.0,
                           "ug1_step": 0.5})
        combo = dialog.grid_source_combo
        other = [combo.itemData(i) for i in range(combo.count())
                 if combo.itemData(i) != model_dialog._GRID_FROM_DATA]
        assert other
        combo.setCurrentIndex(combo.findData(other[0]))
        dialog._fill_grid_from_source()
        assert dialog.ug1_step.value() == pytest.approx(0.5)


class TestEveryFieldOfTheGrid:
    """... holds what is asked for: the anode, the grid and the screen each by
    its own range."""

    def test_of_the_data(self, qapp: QApplication) -> None:
        grid = _dialog(_pentode_scan([200.0, 250.0]), is_triode=False)._build_grid()
        assert grid.ua == pytest.approx((0.0, 300.0, 10.0))
        assert grid.ug1 == pytest.approx((-8.0, -4.0, 2.0))
        assert grid.ug2 == pytest.approx((200.0, 250.0, 50.0))

    def test_of_the_settings_of_the_scan(self, qapp: QApplication) -> None:
        grid = ModelDialog(scan_settings={
            "ua_start": 10.0, "ua_stop": 280.0, "ua_step": 15.0,
            "ug1_start": -12.0, "ug1_stop": -1.0, "ug1_step": 0.5,
            "ug2_start": 100.0, "ug2_stop": 220.0, "ug2_step": 40.0})._build_grid()
        assert (grid.ua, grid.ug1, grid.ug2) == (
            (10.0, 280.0, 15.0), (-12.0, -1.0, 0.5), (100.0, 220.0, 40.0))
        assert not grid.ug2_track_ua

    @pytest.mark.parametrize("points, offset", [
        ([], -20.0), ([{"ua": ua, "ug1": -4.0, "ug2": ua - 30.0, "ia": 5.0} for ua in (100.0, 150.0, 200.0)], -30.0)],
        ids=["of the settings", "of the data"])
    def test_a_screen_that_follows_the_anode_has_no_range(
            self, qapp: QApplication, points: List[Dict], offset: float) -> None:
        dialog = ModelDialog(points=points, scan_settings={"ug2_track_ua": True, "ug2_offset": -20.0})
        grid = dialog._build_grid()
        assert (grid.ug2, grid.ug2_track_ua, grid.ug2_offset) == (None, True, offset)
