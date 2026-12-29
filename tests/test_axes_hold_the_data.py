"""The axes hold the data that are on the plots.

The voltage axes were set from the catalogue range of the selected tube
and the current axis from a default: a scan over a wider range, a
measurement of another tube shown from Compare, a current above the
default — all were cut off (curves up to 216 mA behind an axis of 100).
An axis is widened whenever data appear on the plots — the range a scan
is about to take, the points of a finished one, a measurement shown —
and is not narrowed by anything but the one who sets it.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple
from unittest.mock import MagicMock

import pytest

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QMessageBox

from app.main_window import MainWindow
from app.plotting.renderer import (
    IA_AXIS_HEADROOM,
    IA_AXIS_MIN_MA,
    PlotRenderer,
    ia_axis_for,
)
from lm19.config import find_lamp
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE
from lm19.plotting.grids import RUN_MODE_KEY

pytestmark = [pytest.mark.smoke_ui]

# ── module local constants ──
SCAN_SID = 0
OVERLAY_SID = 1
# a power pentode at two screen voltages and a small triode beside it
POWER_SID, SMALL_SID = 1, 2
LOW_SCREEN_V, HIGH_SCREEN_V = 150.0, 250.0


def _x(plot: pg.PlotWidget) -> Tuple[float, float]:
    low, high = plot.getPlotItem().getViewBox().viewRange()[0]
    return low, high


def _y(plot: pg.PlotWidget) -> Tuple[float, float]:
    low, high = plot.getPlotItem().getViewBox().viewRange()[1]
    return low, high


def _holds(view: Tuple[float, float], span: Tuple[float, float]) -> bool:
    return view[0] <= span[0] and span[1] <= view[1]


def _points(ua: Tuple[float, float], ug1: Tuple[float, float],
            ia_top: float, sid: int = OVERLAY_SID) -> List[Dict]:
    """Four corners of a measurement spanning the given ranges."""
    return [{"ua": u, "ug1": g, "ug2": 250.0, "ig2": 1.0, "series_id": sid,
             "ia": ia_top if (u, g) == (ua[1], ug1[1]) else 1.0}
            for u in ua for g in ug1]


def _beyond(window: MainWindow) -> Tuple[Tuple[float, float],
                                         Tuple[float, float], float]:
    """Ranges that reach past everything the window shows now."""
    renderer = window.plot_renderer
    ua_axis, ug1_axis = renderer._ua_axis, renderer._ug1_axis
    return ((ua_axis[0] - 30.0, ua_axis[1] + 170.0),
            (ug1_axis[0] - 13.0, ug1_axis[1] + 4.0),
            window.ia_max_input.value() * 2.16)


class TestTheRendererWidensAndNeverNarrows:

    def test_a_wider_span_widens_the_axis(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_ranges(0.0, 300.0, 100.0, -20.0, 0.0)
        renderer.widen_axes(ua=(-10.0, 450.0), ug1=(-35.0, 2.0))
        assert renderer._ua_axis == (-10.0, 450.0)
        assert renderer._ug1_axis == (-35.0, 2.0)

    def test_only_the_side_that_is_passed_moves(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_ranges(0.0, 300.0, 100.0, -20.0, 0.0)
        renderer.widen_axes(ua=(50.0, 450.0), ug1=(-35.0, -5.0))
        assert renderer._ua_axis == (0.0, 450.0)
        assert renderer._ug1_axis == (-35.0, 0.0)

    def test_a_span_inside_the_axis_changes_nothing(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_ranges(0.0, 300.0, 100.0, -20.0, 0.0)
        renderer.plot.setXRange(100.0, 150.0, padding=0)   # the user's zoom
        renderer.widen_axes(ua=(20.0, 250.0), ug1=(-10.0, -1.0))
        assert renderer._ua_axis == (0.0, 300.0)
        assert _x(renderer.plot) == pytest.approx((100.0, 150.0))

    def test_an_axis_not_given_is_left_alone(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_ranges(0.0, 300.0, 100.0, -20.0, 0.0)
        renderer.widen_axes(ua=(0.0, 500.0))
        assert renderer._ug1_axis == (-20.0, 0.0)
        renderer.widen_axes(ug1=(-50.0, 0.0))
        assert renderer._ua_axis == (0.0, 500.0)

    def test_an_axis_never_set_takes_the_span(
            self, renderer: PlotRenderer) -> None:
        assert renderer._ua_axis is None and renderer._ug1_axis is None
        renderer.widen_axes(ua=(40.0, 10.0), ug1=(-3.0, -9.0))
        assert renderer._ua_axis == (10.0, 40.0)
        assert renderer._ug1_axis == (-9.0, -3.0)

    def test_the_span_may_come_either_way_round(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_ranges(0.0, 300.0, 100.0, -20.0, 0.0)
        renderer.widen_axes(ug1=(5.0, -40.0))
        assert renderer._ug1_axis == (-40.0, 5.0)

    def test_every_plot_of_the_axis_follows(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_ranges(0.0, 300.0, 100.0, -20.0, 0.0)
        renderer.widen_axes(ua=(0.0, 450.0), ug1=(-35.0, 0.0))
        for plot in (renderer.plot, renderer.contour_plot):
            assert _holds(_x(plot), (0.0, 450.0))
            assert _x(plot)[1] < 500.0
        assert _holds(_x(renderer.transfer_plot), (-35.0, 0.0))
        assert _holds(_y(renderer.contour_plot), (-35.0, 0.0))
        assert _x(renderer.transfer_plot)[0] > -40.0

    def test_setting_an_axis_does_narrow_it(
            self, renderer: PlotRenderer) -> None:
        renderer.widen_axes(ua=(0.0, 450.0), ug1=(-35.0, 0.0))
        renderer.apply_ua_axis(100.0, 200.0)
        renderer.apply_ug1_axis(-8.0, -2.0)
        assert renderer._ua_axis == (100.0, 200.0)
        assert renderer._ug1_axis == (-8.0, -2.0)
        assert _x(renderer.plot)[1] < 250.0
        assert _x(renderer.transfer_plot)[0] > -10.0


class TestTheCurrentAxisFromData:

    def test_the_axis_stands_above_the_largest_current(self) -> None:
        assert ia_axis_for(216.0) == pytest.approx(216.0 * IA_AXIS_HEADROOM)
        assert IA_AXIS_HEADROOM > 1.0

    def test_a_small_current_takes_the_floor(self) -> None:
        assert ia_axis_for(0.3) == IA_AXIS_MIN_MA
        assert ia_axis_for(0.0) == IA_AXIS_MIN_MA

    def test_the_button_uses_the_same_rule(self, window: MainWindow) -> None:
        window.plot_mgr.points = _points((0.0, 100.0), (-5.0, -1.0), 37.0)
        window._auto_ia_axis()
        assert window.ia_max_input.value() == pytest.approx(
            round(ia_axis_for(37.0)))

    def test_raising_never_lowers(self, window: MainWindow) -> None:
        window.ia_max_input.setValue(100.0)
        window._raise_ia_axis(40.0)
        assert window.ia_max_input.value() == 100.0
        window._raise_ia_axis(100.0)
        assert window.ia_max_input.value() == 100.0
        window._raise_ia_axis(216.0)
        assert window.ia_max_input.value() == pytest.approx(
            round(ia_axis_for(216.0)))
        assert _holds(_y(window.plot_renderer.plot), (0.0, 216.0))


class TestAMeasurementShownFromCompare:

    def test_the_axes_take_it_in(self, window: MainWindow) -> None:
        ua, ug1, ia_top = _beyond(window)
        shown = _points(ua, ug1, ia_top)
        window._on_compare_show_main_plot(shown, {OVERLAY_SID: "a tube"}, {})
        renderer = window.plot_renderer
        assert _holds(_x(renderer.plot), ua)
        assert _holds(_x(renderer.contour_plot), ua)
        assert _holds(_x(renderer.transfer_plot), ug1)
        assert _holds(_y(renderer.contour_plot), ug1)
        assert window.ia_max_input.value() >= ia_top
        assert _holds(_y(renderer.plot), (0.0, ia_top))
        assert _holds(_y(renderer.transfer_plot), (0.0, ia_top))

    def test_a_small_measurement_narrows_nothing(
            self, window: MainWindow) -> None:
        renderer = window.plot_renderer
        before = (renderer._ua_axis, renderer._ug1_axis,
                  window.ia_max_input.value())
        ua_mid = (before[0][0] + before[0][1]) / 2.0
        ug1_mid = (before[1][0] + before[1][1]) / 2.0
        shown = _points((ua_mid, ua_mid + 1.0), (ug1_mid, ug1_mid + 0.1),
                        before[2] / 4.0)
        window._on_compare_show_main_plot(shown, {OVERLAY_SID: "a tube"}, {})
        assert (renderer._ua_axis, renderer._ug1_axis,
                window.ia_max_input.value()) == before


class TestAScan:

    def _arm(self, window: MainWindow,
             monkeypatch: pytest.MonkeyPatch) -> None:
        client = MagicMock()
        client.is_open.return_value = True
        window.conn_mgr._client = client
        window.scan_ctrl.start_scan = MagicMock()
        window.preheat_enabled.setChecked(True)
        if window.uh_input.value() <= 0 and window.ih_input.value() <= 0:
            window.uh_input.setValue(6.3)
        monkeypatch.setattr("app.main_window_scan.QMessageBox.question",
                            lambda *a, **k: QMessageBox.Yes)
        window._emergency_lock = False

    def test_the_start_makes_room_for_the_range_to_be_scanned(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        self._arm(window, monkeypatch)
        window.ua_start.setValue(40.0)
        window.ua_stop.setValue(280.0)
        window.ug1_start.setValue(-9.0)
        window.ug1_stop.setValue(-1.0)
        renderer = window.plot_renderer
        renderer.apply_ua_axis(100.0, 150.0)
        renderer.apply_ug1_axis(-3.0, -2.0)
        window._run_scan()
        window.scan_ctrl.start_scan.assert_called_once()
        settings = window.scan_ctrl.start_scan.call_args.args[1]
        ua = tuple(sorted((settings.ua.start, settings.ua.stop)))
        ug1 = tuple(sorted((settings.ug1.start, settings.ug1.stop)))
        assert ua == (40.0, 280.0) and ug1 == (-9.0, -1.0)
        assert _holds(_x(renderer.plot), ua)
        assert _holds(_x(renderer.transfer_plot), ug1)
        assert _holds(_y(renderer.contour_plot), ug1)

    def test_a_point_above_the_current_axis_raises_it(
            self, window: MainWindow) -> None:
        window.ia_max_input.setValue(100.0)
        window._on_point({"ua": 200.0, "ug1": -2.0, "ug2": 250.0,
                          "ia": 216.0, "ig2": 3.0})
        assert window.ia_max_input.value() >= 216.0
        assert _holds(_y(window.plot_renderer.plot), (0.0, 216.0))

    def test_a_point_below_it_leaves_it(self, window: MainWindow) -> None:
        window.ia_max_input.setValue(100.0)
        window._on_point({"ua": 200.0, "ug1": -2.0, "ug2": 250.0,
                          "ia": 60.0, "ig2": 3.0})
        assert window.ia_max_input.value() == 100.0

    def test_the_end_takes_in_what_was_measured(
            self, window: MainWindow) -> None:
        ua, ug1, ia_top = _beyond(window)
        window.srk_measure_separately = MagicMock()
        window.srk_measure_separately.isChecked.return_value = False
        window.srk = MagicMock()
        ctrl = MagicMock()
        ctrl.scan_start_time = None
        ctrl.scan_was_stopped = False
        window.scan_ctrl = ctrl
        window._on_scan_finished(_points(ua, ug1, ia_top, sid=SCAN_SID))
        renderer = window.plot_renderer
        assert _holds(_x(renderer.plot), ua)
        assert _holds(_x(renderer.transfer_plot), ug1)
        assert window.ia_max_input.value() >= ia_top


class TestPickingATubeForTheNextRun:

    def _another_lamp(self, window: MainWindow) -> int:
        current = window.lamp_combo.currentIndex()
        for i in range(window.lamp_combo.count()):
            lamp = find_lamp(window.lamps, window.lamp_combo.itemText(i))
            if i != current and lamp is not None:
                return i
        pytest.fail("lamps.json holds a single lamp")

    def test_its_catalogue_range_does_not_cut_the_data_on_the_plots(
            self, window: MainWindow) -> None:
        ua, ug1, ia_top = _beyond(window)
        ua = (ua[0] - 400.0, ua[1] + 400.0)
        ug1 = (ug1[0] - 60.0, ug1[1] + 10.0)
        window._on_compare_show_main_plot(
            _points(ua, ug1, ia_top), {OVERLAY_SID: "a tube"}, {})
        window.lamp_combo.setCurrentIndex(self._another_lamp(window))
        renderer = window.plot_renderer
        assert _holds(_x(renderer.plot), ua)
        assert _holds(_x(renderer.transfer_plot), ug1)
        assert _holds(_y(renderer.contour_plot), ug1)

    def test_without_data_the_axes_are_those_of_the_catalogue(
            self, window: MainWindow) -> None:
        window.plot_mgr.points = []
        index = self._another_lamp(window)
        window.lamp_combo.setCurrentIndex(index)
        lamp = find_lamp(window.lamps, window.lamp_combo.itemText(index))
        assert window.plot_renderer._ua_axis == (
            0.0, lamp.ranges["ua"].max)


# ── what the user has zoomed ──────────────────────────────────────────

def _power_pentode() -> List[Dict]:
    """An EL84, 20-300 V: 26 mA at the lower of its screens, 84 at the other."""
    return [{"ua": float(ua), "ug1": ug1, "ug2": screen, "series_id": POWER_SID,
             "ia": 2.4 * max(0.0, screen / 19.0 + ug1 + ua / 180.0) ** 1.5, "ig2": 4.0,
             "lamp_type": "EL84", "lamp_id": "E1", RUN_MODE_KEY: TOPOLOGY_PENTODE}
            for screen in (LOW_SCREEN_V, HIGH_SCREEN_V) for ug1 in (-8.0, -6.0, -4.0)
            for ua in range(20, 301, 40)]


def _small_triode() -> List[Dict]:
    """An ECC83, 40-120 V and to 2 mA."""
    return [{"ua": float(ua), "ug1": ug1, "ug2": 0.0, "ig2": 0.0, "series_id": SMALL_SID,
             "ia": 1.6 * max(0.0, ua / 100.0 + ug1) ** 1.5,
             "lamp_type": "ECC83", "lamp_id": "T1", RUN_MODE_KEY: TOPOLOGY_TRIODE}
            for ug1 in (-0.6, -0.4, -0.2) for ua in range(40, 121, 20)]


@pytest.fixture
def shown(window: MainWindow) -> MainWindow:
    """Both of them on the plots."""
    window.lamp_combo.setCurrentText("EL84")
    window._on_compare_show_main_plot(
        _power_pentode() + _small_triode(), {POWER_SID: "power", SMALL_SID: "small"}, {},
        {POWER_SID: False, SMALL_SID: True})
    return window


def _tick(combo: object, value: object, on: bool) -> None:
    model = combo._model
    item, = [model.item(row) for row in range(model.rowCount())
             if model.item(row).data(Qt.ItemDataRole.UserRole) == value]
    item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)


def _choose_the_small_one(window: MainWindow) -> None:
    window.lamp_calc_combo.setCurrentIndex(window.lamp_calc_combo.findData(SMALL_SID))


Click = Callable[[MainWindow], None]


class TestAZoomOutlivesARedraw:
    """The view of the 2D plot was put back to the data along Ua by every
    control that draws it anew; the other plots kept theirs."""

    @pytest.mark.parametrize("click", [
        lambda window: window.plot_line_width.setValue(3.5),
        lambda window: window.series_markers_cb.click(),
        lambda window: window.pa_max_cb.click(),
        lambda window: window.ua_max_cb.click(),
        lambda window: window.ug2_mode_series.click(),
        lambda window: _tick(window.ug2_display_combo, LOW_SCREEN_V, False),
        _choose_the_small_one,
    ], ids=["line width", "markers", "the power limit", "the voltage limit", "families",
            "a screen level", "another series to calculate"])
    def test_on_every_line_plot(self, shown: MainWindow, click: Click) -> None:
        renderer = shown.plot_renderer
        zoomed = {renderer.plot: ((90.0, 160.0), (5.0, 30.0)),
                  renderer.transfer_plot: ((-7.0, -5.0), (5.0, 30.0)),
                  renderer.curves_plot: ((90.0, 160.0), (1.0, 2.0))}
        for plot, (x_range, y_range) in zoomed.items():
            plot.setRange(xRange=x_range, yRange=y_range, padding=0)
        click(shown)
        for plot, (x_range, y_range) in zoomed.items():
            assert (_x(plot), _y(plot)) == (
                pytest.approx(x_range), pytest.approx(y_range)), plot


class TestTheLimitsReachTheEdgesOfTheView:
    """They are drawn to the edges of the view of the moment. Zoomed out of it,
    or with an axis set anew, the plot showed the danger ending in the middle
    and the hyperbola of the power cut off flat."""

    def _reaches(self, plot: pg.PlotWidget) -> Dict[str, Tuple[float, float]]:
        """The farthest volts and milliamperes of the fill of each limit."""
        found = {}
        for item in plot.getPlotItem().items:
            if isinstance(item, pg.FillBetweenItem):
                xs, ys = zip(*(curve.getData() for curve in item.curves))
                found[len(found)] = (max(map(max, xs)), max(map(max, ys)))
        return found

    @staticmethod
    def _leave_one(window: MainWindow) -> None:
        """(over the curves of several tubes nothing is filled)"""
        _tick(window.lamp_display_combo, SMALL_SID, False)

    @pytest.mark.parametrize("grow", [
        lambda window: window.plot_renderer.plot.setRange(
            xRange=(0.0, 400.0), yRange=(0.0, 200.0), padding=0),
        lambda window: window.ia_max_input.setValue(400.0),
        lambda window: window.ua_auto_btn.click(),
    ], ids=["zoomed out", "the current axis set", "Auto"])
    def test_in_a_view_grown_since(self, shown: MainWindow, grow: Click) -> None:
        plot = shown.plot_renderer.plot
        self._leave_one(shown)
        for box in (shown.pa_max_cb, shown.ua_max_cb, shown.ia_max_limit_cb):
            box.click()
        shown.ua_max_input.setValue(120.0)
        plot.setRange(xRange=(90.0, 160.0), yRange=(5.0, 80.0), padding=0)
        shown.plot_line_width.setValue(3.5)         # drawn in the zoomed view
        grow(shown)
        right, top = _x(plot)[1], _y(plot)[1]
        assert right > 160.0 or top > 80.0
        reaches = self._reaches(plot)
        assert len(reaches) == 3
        for reach in reaches.values():
            assert reach == (pytest.approx(right), pytest.approx(top))

    def test_a_limit_past_the_view_appears_when_it_comes_in(self, shown: MainWindow) -> None:
        plot = shown.plot_renderer.plot
        self._leave_one(shown)
        plot.setRange(xRange=(0.0, 100.0), yRange=(0.0, 80.0), padding=0)
        shown.ua_max_cb.click()
        shown.ua_max_input.setValue(250.0)
        assert not self._reaches(plot)
        plot.setRange(xRange=(0.0, 300.0), padding=0)
        assert len(self._reaches(plot)) == 1

    def test_a_cleared_plot_has_none(self, shown: MainWindow) -> None:
        shown.pa_max_cb.click()
        shown.plot_renderer.clear()
        shown.plot_renderer.plot.setRange(xRange=(0.0, 900.0), padding=0)
        assert not self._reaches(shown.plot_renderer.plot)


class TestDataPutOnThePlotsByOtherHands:
    """A scan and a measurement of Compare widened the axes; the points of
    the Manual tab and a model were left beyond them."""

    def test_the_points_of_the_manual_tab(self, window: MainWindow) -> None:
        ua, ug1, ia_top = _beyond(window)
        window._on_manual_add_to_main_plot(_points(ua, ug1, ia_top))
        assert _holds(_x(window.plot_renderer.plot), ua)
        assert _holds(_x(window.plot_renderer.transfer_plot), ug1)
        assert _holds(_y(window.plot_renderer.plot), (0.0, ia_top))

    def test_a_model(self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        ua, ug1, ia_top = _beyond(window)
        model = MagicMock(topology=TOPOLOGY_TRIODE)
        model.generate_scan.return_value = _points(ua, ug1, ia_top)
        dialog = MagicMock()
        dialog.return_value.exec.return_value = QDialog.DialogCode.Accepted
        dialog.return_value.results_multi.return_value = [(model, MagicMock(), "a model")]
        monkeypatch.setattr("app.model_dialog.ModelDialog", dialog)
        monkeypatch.setattr(window.plot_mgr, "render_all", MagicMock())
        window._show_model_dialog()
        assert _holds(_x(window.plot_renderer.plot), ua)
        assert _holds(_y(window.plot_renderer.plot), (0.0, ia_top))


class TestTheAutoButtonsFitWhatIsSeen:

    def test_the_tubes_left_by_the_list(self, shown: MainWindow) -> None:
        """The voltage axis was fitted to the hidden tube too."""
        _tick(shown.lamp_display_combo, POWER_SID, False)
        shown.ua_auto_btn.click()
        shown.ia_max_auto_btn.click()
        low, high = _x(shown.plot_renderer.plot)
        assert 20.0 < low < 40.0 and 120.0 < high < 140.0
        assert shown.ia_max_input.value() == IA_AXIS_MIN_MA

    def test_the_screen_levels_left_by_the_list(self, shown: MainWindow) -> None:
        of_level = {screen: max(p["ia"] for p in _power_pentode() if p["ug2"] == screen)
                    for screen in (LOW_SCREEN_V, HIGH_SCREEN_V)}
        assert of_level[LOW_SCREEN_V] < of_level[HIGH_SCREEN_V] / 2
        shown.ia_max_auto_btn.click()
        assert shown.ia_max_input.value() == round(ia_axis_for(of_level[HIGH_SCREEN_V]))
        _tick(shown.ug2_display_combo, HIGH_SCREEN_V, False)
        shown.ia_max_auto_btn.click()
        assert shown.ia_max_input.value() == round(ia_axis_for(of_level[LOW_SCREEN_V]))


class TestTheAxesOfAPictureOfOneTube:
    """A report of one measurement pictures it alone, and the axes of the
    window are those of all the tubes on it and of the one chosen: a small
    triode was a line along the zero of a power tube."""

    def _views(self, window: MainWindow) -> List[Tuple]:
        renderer = window.plot_renderer
        return [(_x(plot), _y(plot)) for plot in (renderer.plot, renderer.transfer_plot)]

    def test_a_small_one_is_pictured_on_its_own(self, shown: MainWindow) -> None:
        before = self._views(shown)
        assert before[0][1][1] > 80.0 and before[1][0][0] < -8.0
        with shown.plot_mgr.only_series(SMALL_SID):
            (ua, ia), (ug1, ia_of_transfer) = self._views(shown)
            assert _holds(ua, (40.0, 120.0)) and ua[1] < 140.0
            assert ia == ia_of_transfer and _holds(ia, (0.0, 2.0)) and ia[1] < 12.0
            assert _holds(ug1, (-0.6, -0.2)) and ug1[0] > -1.0
        assert self._views(shown) == before

    def test_one_that_fills_the_axes_stays_on_them(self, shown: MainWindow) -> None:
        """Tubes of one type are compared by eye, sheet beside sheet: their
        scales are one while the axes suit them."""
        before = self._views(shown)
        with shown.plot_mgr.only_series(POWER_SID):
            now = self._views(shown)
            assert (now[0], now[1][1]) == (before[0], before[1][1])

    def test_one_cut_off_by_them_is_shown_whole(self, shown: MainWindow) -> None:
        _tick(shown.lamp_display_combo, POWER_SID, False)
        shown.ua_auto_btn.click()
        with shown.plot_mgr.only_series(POWER_SID):
            assert _holds(_x(shown.plot_renderer.plot), (20.0, 300.0))

    def test_a_plot_the_user_has_zoomed_is_pictured_as_it_is(self, shown: MainWindow) -> None:
        plot = shown.plot_renderer.plot
        plot.setRange(xRange=(60.0, 100.0), yRange=(0.0, 1.5), padding=0)
        with shown.plot_mgr.only_series(SMALL_SID):
            assert (_x(plot), _y(plot)) == (
                pytest.approx((60.0, 100.0)), pytest.approx((0.0, 1.5)))
            assert _x(shown.plot_renderer.transfer_plot)[0] > -1.0
