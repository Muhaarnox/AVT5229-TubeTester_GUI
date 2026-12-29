"""A screen level is named by its setting, not by the mean of its readings.

The lists of screen levels — "Ug2 for calculation" and the Ug2 filter —
named a level by the mean of the readings that gather at it: a scan at
150 / 200 / 250 V offered "199.8", the next run of the same settings
"200". The supply is set in whole steps; a level is named by the setting
nearest to that mean, in the panel's lists and in the levels an analysis
is asked for (``grids.screen_levels``) alike.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import pytest

from PySide6.QtCore import Qt

from lm19.constants import UG2_CLUSTER_THR
from lm19.plotting.grids import clustered_levels, screen_levels
from lm19.protocol import UG2_RESOLUTION_V

pytestmark = [pytest.mark.smoke_ui]

# ── module local constants ──
SET_LEVELS_V = (150.0, 200.0, 250.0)
# how the readings of one level stand off its setting: below it, unevenly
# (mean −0.23 V), so the mean of the readings is no setting
READ_OFF_V = (-0.4, -0.3, -0.2, -0.1, 0.1, -0.5)


def _readings(levels: Sequence[float]) -> List[float]:
    return [level + off for level in levels for off in READ_OFF_V]


def _points(levels: Sequence[float]) -> List[Dict]:
    readings = _readings(levels)
    return [{"ua": ua, "ug1": -7.0 + i % 3, "ug2": ug2, "ig2": 1.0,
             "ia": 0.1 * ua + 0.02 * ug2, "series_id": 0}
            for i, ug2 in enumerate(readings)
            for ua in (100.0, 200.0)]


class TestTheLevelsOfTheReadings:

    def test_without_a_step_the_mean_names_the_level(self) -> None:
        """The control: the readings of these data name no setting."""
        levels = clustered_levels(_readings(SET_LEVELS_V), UG2_CLUSTER_THR)
        assert all(level not in SET_LEVELS_V for level in levels)

    def test_with_the_step_of_the_supply_the_setting_names_it(self) -> None:
        assert clustered_levels(_readings(SET_LEVELS_V), UG2_CLUSTER_THR,
                                setting_step=UG2_RESOLUTION_V) == list(
            SET_LEVELS_V)

    def test_a_reading_half_a_step_off_goes_to_the_nearer_setting(
            self) -> None:
        step = UG2_RESOLUTION_V
        assert clustered_levels([200.0 + 0.4 * step], UG2_CLUSTER_THR,
                                setting_step=step) == [200.0]
        assert clustered_levels([200.0 + 0.6 * step], UG2_CLUSTER_THR,
                                setting_step=step) == [200.0 + step]

    def test_the_levels_an_analysis_is_asked_for_are_the_settings(
            self) -> None:
        assert screen_levels(_points(SET_LEVELS_V)) == list(SET_LEVELS_V)


class TestThePanelNamesTheSettings:

    def _fill(self, window) -> None:
        window.plot_mgr.points = _points(SET_LEVELS_V)
        window.plot_mgr.refresh_ug2_combos(window.plot_mgr.points)

    def test_the_list_for_calculation(self, window) -> None:
        self._fill(window)
        combo = window.ug2_calc_combo
        assert [combo.itemText(i) for i in range(combo.count())] == [
            f"{level:g}" for level in SET_LEVELS_V]

    def test_the_filter_of_the_plots(self, window) -> None:
        self._fill(window)
        model = window.ug2_display_combo._model
        assert [model.item(row).data(Qt.ItemDataRole.UserRole)
                for row in range(model.rowCount())] == list(SET_LEVELS_V)

    def test_the_panel_and_the_analysis_name_the_same_levels(
            self, window) -> None:
        self._fill(window)
        combo = window.ug2_calc_combo
        assert [float(combo.itemText(i)) for i in range(combo.count())] == (
            screen_levels(window.plot_mgr.points))


class TestTheListForCalculationOffersScreenVoltages:
    """A series whose points read no screen gives the lists of the panel
    the level of its readings, "0". The filter of the plots keeps it — the
    curves of the series stand there; the list for calculation does not:
    asked at it, the analysis ran a model of a pentode at a screen of
    0 V, asked for the voltage at every update and took the "0" before
    the voltage given."""

    SCREENLESS_SID = 1

    def _fill(self, window, with_levels: bool = True) -> None:
        screenless = [dict({key: value for key, value in point.items()
                            if key not in ("ug2", "ig2")},
                           series_id=self.SCREENLESS_SID)
                      for point in _points(SET_LEVELS_V)]
        window.plot_mgr.points = (
            _points(SET_LEVELS_V) if with_levels else []) + screenless
        window.plot_mgr.refresh_ug2_combos(window.plot_mgr.points)

    def test_the_list_for_calculation_holds_screen_voltages(
            self, window) -> None:
        self._fill(window)
        combo = window.ug2_calc_combo
        assert [combo.itemText(i) for i in range(combo.count())] == [
            f"{level:g}" for level in SET_LEVELS_V]

    def test_the_filter_of_the_plots_keeps_the_level_of_no_screen(
            self, window) -> None:
        self._fill(window)
        model = window.ug2_display_combo._model
        levels = [model.item(row).data(Qt.ItemDataRole.UserRole)
                  for row in range(model.rowCount())]
        assert levels == [0.0, *SET_LEVELS_V]

    def test_with_no_screen_voltage_no_level_is_asked(self, window) -> None:
        """The stage then takes the voltage the user gives the analysis."""
        self._fill(window, with_levels=False)
        assert window.ug2_calc_combo.count() == 0
        assert window.amplifier.stage.level_of_the_list() is None
