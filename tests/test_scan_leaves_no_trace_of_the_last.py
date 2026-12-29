"""What one scan leaves on the screen does not pass for the next.

A scan replaces the one before it on the plot, and several things kept
describing the old one: the progress bar counted the overlays and the
model series lying beside the scan, the Ug2 colour scale took their
screen voltages in (and stayed on the plot under curves that are not
coloured by it), the S/R/K label and the quality verdict of the last
tube stood through the whole next run, and the working line of the old
scan was recomputed from points the analysis still held and drawn
across the new one.

The S/R/K computed when a run ends read how the screen had been driven
from the controls — which by then describe the run armed next: a
triode-connected scan read as a screen sweep finds none of its points in
the zone. And a zone lying between two grid levels of the scan held no
point at all, although the levels on both sides bracket it.
"""

from __future__ import annotations

import re
import sys
from typing import Dict, List
from unittest.mock import MagicMock

import pytest

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from app.main_window import MainWindow
from app.plotting.line_plot import SeriesShown
from app.plotting.renderer import PlotRenderer
from app.srk_widget import SrkController
from i18n_setup import t
from lm19.config import find_lamp
from lm19.curve_data import CURVE_IA, CURVE_UA, CURVE_UG2
from lm19.label_formats import PARTS_SEPARATOR
from lm19.scan.events import SCAN_EVENT_CURVE_DONE

pytestmark = [pytest.mark.smoke_ui]

# ── module local constants ──
SCAN_TOTAL = 100
OVERLAY_SID = 1
MODEL_SID = 2
# A linear tube: Ia = S * Ug1 + Ua / R + I0 (mA, V, kOhm).
LINEAR_S_MA_V = 4.0
LINEAR_R_KOHM = 10.0
LINEAR_I0_MA = 40.0
GRID_LEVELS_V = (-8.0, -7.0, -6.0)
ANODE_STEPS_V = (90.0, 95.0, 100.0, 105.0, 110.0)


def _pick_lamp(window: MainWindow, *, triode: bool) -> None:
    """A lamp of the asked kind — by the lamp entry, not by its name."""
    for i in range(window.lamp_combo.count()):
        lamp = find_lamp(window.lamps, window.lamp_combo.itemText(i))
        if lamp is not None and lamp.is_triode is triode:
            window.lamp_combo.setCurrentIndex(i)
            return
    pytest.fail("lamps.json has no lamp of the required kind")


def _arm(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make a run startable without an instrument (after the lamp is
    picked: picking one rewrites the heater inputs)."""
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
    assert window._hw_busy_reason(exclude="scan") is None


def _finish(window: MainWindow, points: List[Dict]) -> None:
    """End the run with ``points``; the S/R/K controller is a spy."""
    window.srk_measure_separately = MagicMock()
    window.srk_measure_separately.isChecked.return_value = False
    window.srk = MagicMock()
    ctrl = MagicMock()
    ctrl.scan_start_time = None
    ctrl.scan_was_stopped = False
    window.scan_ctrl = ctrl
    window._on_scan_finished(points)


def _curve(ug1: float, screen: float, sid: int = 0,
           scale: float = 1.0) -> List[Dict]:
    """One pentode curve at a fixed screen."""
    return [{"ua": ua, "ug1": ug1, "ug2": screen,
             "ia": scale * (0.1 * ua + 2.0 * (ug1 + 12.0)),
             "ig2": 1.0, "series_id": sid}
            for ua in (50.0, 100.0, 150.0, 200.0, 250.0)]


def _old_scan() -> List[Dict]:
    return [p for ug1 in (-9.0, -7.0, -5.0, -3.0) for p in _curve(ug1, 250.0)]


def _linear_triode(levels=GRID_LEVELS_V) -> List[Dict]:
    return [{"ua": ua, "ug1": ug1,
             "ia": LINEAR_S_MA_V * ug1 + ua / LINEAR_R_KOHM + LINEAR_I0_MA}
            for ug1 in levels for ua in ANODE_STEPS_V]


class TestProgressCountsTheScanAlone:

    def test_overlays_and_model_series_are_not_progress(
            self, window: MainWindow) -> None:
        window.plot_mgr.points = (_curve(-5.0, 250.0, sid=OVERLAY_SID) * 6
                                  + _curve(-5.0, 250.0, sid=MODEL_SID) * 6)
        assert len(window.plot_mgr.points) > SCAN_TOTAL / 2
        window.scan_ctrl.scan_total_points = SCAN_TOTAL
        taken = 25
        for i in range(taken):
            window.scan_ctrl._on_scan_progress({"ua": 10.0 + i, "ug1": -5.0, "ug2": 250.0,
                                                "ia": 1.0 + i, "ig2": 0.5})
        assert window.scan_progress_bar.value() == taken

    def test_the_scan_points_are_those_of_the_scan(
            self, window: MainWindow) -> None:
        scan = _curve(-5.0, 250.0)
        window.plot_mgr.points = scan + _curve(-5.0, 250.0, sid=OVERLAY_SID)
        assert window.plot_mgr.scan_points() == scan

    def test_a_point_without_a_series_is_of_the_scan(
            self, window: MainWindow) -> None:
        bare = {"ua": 10.0, "ug1": -5.0, "ia": 1.0}
        window.plot_mgr.points = [bare]
        assert window.plot_mgr.scan_points() == [bare]


class TestTheUg2ScaleOfTheLiveScan:

    def test_an_overlay_at_another_screen_does_not_stretch_it(
            self, window: MainWindow) -> None:
        pm = window.plot_mgr
        low, high, far = 150.0, 200.0, 400.0
        done = _curve(-7.0, low)
        current = _curve(-7.0, high)
        pm.points = done + current + _curve(-7.0, far, sid=OVERLAY_SID)
        pm.current_curve_points = list(current)
        pm.set_scan_ug2_track(False)
        window.ug2_mode_series.setChecked(False)
        shown: List[tuple] = []
        pm.renderer.on_2d.show_scale = shown.append
        pm.render_curve_incremental(
            {"event": SCAN_EVENT_CURVE_DONE, "ug1": -7.0, "ug2": high})
        assert shown == [(low, high)]

    def test_it_is_that_of_the_run_from_its_first_curve(self, window: MainWindow) -> None:
        """The run says between what it takes the screen."""
        _pick_lamp(window, triode=False)
        pm, scan = window.plot_mgr, _curve(-7.0, 150.0)
        for name, volts in (("ug2_start", 150.0), ("ug2_stop", 250.0), ("ug2_step", 50.0)):
            getattr(window, name).setValue(volts)
        window.ug2_sweep_radio.setChecked(True)
        window.run_labels.freeze()
        pm.take_the_run(window.run_labels.record)
        pm.points, pm.current_curve_points = list(scan), list(scan)
        window.ug2_mode_series.setChecked(False)
        shown: List[tuple] = []
        pm.renderer.on_2d.show_scale = shown.append
        pm.render_curve_incremental({"event": SCAN_EVENT_CURVE_DONE, "ug1": -7.0, "ug2": 150.0})
        assert shown == [(150.0, 250.0)]

    def test_the_renderer_is_handed_the_scan_alone(
            self, window: MainWindow) -> None:
        pm = window.plot_mgr
        scan = _curve(-7.0, 150.0)
        pm.points = scan + _curve(-7.0, 400.0, sid=OVERLAY_SID)
        pm.current_curve_points = list(scan)
        pm.renderer.render_curve_incremental = MagicMock(return_value=set())
        pm.render_curve_incremental(
            {"event": SCAN_EVENT_CURVE_DONE, "ug1": -7.0, "ug2": 150.0})
        handed = pm.renderer.render_curve_incremental.call_args.args[1]
        assert handed == scan


class TestTheUg2ScaleLeavesWithItsCurves:

    def _draw(self, renderer: PlotRenderer, points: List[Dict], *,
              track: bool = False, families: bool = False) -> None:
        renderer.invalidate_cache()
        renderer.render_plot_2d(points, SeriesShown(following={OVERLAY_SID} if track else set(), families=families))

    def _coloured(self) -> List[Dict]:
        return (_curve(-7.0, 150.0, sid=OVERLAY_SID)
                + _curve(-7.0, 250.0, sid=OVERLAY_SID))

    def _following_the_anode(self) -> List[Dict]:
        return [{"ua": ua, "ug1": -7.0, "ug2": ua, "ia": 0.1 * ua,
                 "series_id": OVERLAY_SID}
                for ua in (50.0, 100.0, 150.0, 200.0)]

    def test_a_series_coloured_by_its_screen_shows_the_scale(
            self, renderer: PlotRenderer) -> None:
        self._draw(renderer, self._coloured())
        assert renderer.on_2d.scale is not None
        assert renderer.on_2d.scale.isVisible()

    def test_a_series_whose_screen_follows_the_anode_takes_it_off(
            self, renderer: PlotRenderer) -> None:
        self._draw(renderer, self._coloured())
        self._draw(renderer, self._following_the_anode(), track=True)
        assert not renderer.on_2d.scale.isVisible()

    def test_screens_drawn_as_families_take_it_off(
            self, renderer: PlotRenderer) -> None:
        self._draw(renderer, self._coloured())
        self._draw(renderer, self._coloured(), families=True)
        assert not renderer.on_2d.scale.isVisible()

    def test_it_comes_back_with_curves_it_colours(
            self, renderer: PlotRenderer) -> None:
        self._draw(renderer, self._coloured())
        self._draw(renderer, self._following_the_anode(), track=True)
        self._draw(renderer, self._coloured())
        assert renderer.on_2d.scale.isVisible()


class TestAScanStartForgetsTheLastRun:

    def _with_a_finished_scan(self, window: MainWindow,
                              extra: List[Dict] = ()) -> None:
        _pick_lamp(window, triode=False)
        window.plot_mgr.points = _old_scan() + list(extra)
        window.plot_mgr.invalidate_cache()
        window.plot_mgr.render_all()
        assert window.amp_engine.has_data
        window.srk_label.setText("S: 9.99  R: 9.99  K: 9.99")
        window.quality_label.setText("verdict of the last tube")

    def test_its_srk_and_verdict_leave(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        self._with_a_finished_scan(window)
        _arm(window, monkeypatch)
        window._run_scan()
        window.scan_ctrl.start_scan.assert_called_once()
        lamp = find_lamp(window.lamps, window.lamp_combo.currentText())
        assert window.srk_label.text() == SrkController.format_srk(
            None, None, None, lamp=lamp)
        assert window.quality_label.text() == ""

    def _running_after(self, window: MainWindow,
                       monkeypatch: pytest.MonkeyPatch) -> None:
        """A scan of the lamp FIRST is done; one of SECOND goes on."""
        self._with_a_finished_scan(window)
        tube = window.lamp_combo.currentText()
        window.records.scan = {
            "tube_type": tube, "lamp_id": "FIRST", "mfg_date": "1975-03",
            "name": "first", "points": _old_scan(), "srk": {"s": 9.9}}
        window.lamp_panel.lamp_id_edit.setText("SECOND")
        # measured by hand before this run, of whatever stood in the socket
        window.srk.srk_results = [{"s": 5.0, "r": 5.0, "k": 25.0}]
        _arm(window, monkeypatch)
        window._run_scan()
        window.plot_mgr.points = _old_scan()[:7]
        assert window.plot_mgr.scan_tube_type == tube

    def test_its_record_leaves_with_its_points(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """A report made while the next lamp is scanned named the one
        before, with its settings and its S/R/K."""
        self._running_after(window, monkeypatch)
        assert window.records.record_of(0) is None
        assert window.records.lamp_of_the_scan() == ("SECOND", window.lamp_panel.mfg_date())
        assert window.records.srk_of(0) == ([], None)

    def test_its_verdict_does_not_come_back_while_the_next_goes_on(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        self._running_after(window, monkeypatch)
        own = window.lamp_combo.currentIndex()
        for index in ((own + 1) % window.lamp_combo.count(), own):
            window.lamp_combo.setCurrentIndex(index)
            assert window.quality_label.text() == ""

    @pytest.mark.parametrize("answer", [QMessageBox.Yes, QMessageBox.No])
    def test_a_run_that_failed_keeps_a_record_of_its_own(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
            answer: QMessageBox.StandardButton) -> None:
        """Saved or not, its points stay on the plot — under the name of
        their lamp, also when the next ID is typed."""
        self._running_after(window, monkeypatch)
        monkeypatch.setattr("app.main_window_scan.QMessageBox.question",
                            lambda *a, **k: answer)
        window.srk = MagicMock()
        window._reset_outputs_after_scan = MagicMock()
        window.scan_ctrl.points_of_the_run = window.plot_mgr.scan_points()
        window._on_scan_failed("the port is gone")
        assert window.srk.compute_from_scan.called == (answer == QMessageBox.Yes)
        window.lamp_panel.lamp_id_edit.setText("THIRD")
        assert window.records.lamp_of_the_scan()[0] == "SECOND"
        assert window.records.record_of(0)["scan"]["ua"]["stop"] == window.ua_stop.value()

    def test_the_analysis_is_fed_what_is_left_on_the_plot(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        overlay = _curve(-5.0, 250.0, sid=OVERLAY_SID)
        self._with_a_finished_scan(window, overlay)
        _arm(window, monkeypatch)
        window._run_scan()
        held = window.amp_engine._all_points
        assert {p.get("series_id", 0) for p in held} == {OVERLAY_SID}
        assert len(held) == len(overlay)

    def test_with_nothing_left_the_analysis_is_forgotten(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        self._with_a_finished_scan(window)
        window.amplifier.result = object()
        window.warning_indicator.tell("analysis", ["a warning of the last tube"])
        window.amplifier_tab.clear = MagicMock()
        _arm(window, monkeypatch)
        window._run_scan()
        assert not window.amp_engine.has_data
        assert window.amplifier.result is None
        assert "analysis" not in window.warning_indicator.told
        window.amplifier_tab.clear.assert_called()
        assert window.amp_control_panel.results_label.text() == t(
            "amp.no_data")

    @pytest.mark.parametrize("over", [CURVE_UA, CURVE_UG2])
    def test_the_line_plots_do_not_speak_of_its_voltages(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch, over: str) -> None:
        """A scan at one screen voltage names it in the titles, and curves over
        the screen name the anode: that stood over the curves of the next run.
        The empty plots gave the marker the curves that are gone."""
        def named() -> List[str]:
            return [figure for plot in (shown.widget for shown in window.plot_renderer.lines())
                    for figure in re.findall(r"\d{2,}", plot.getPlotItem().titleLabel.text)]

        screens = (250.0,) if over == CURVE_UA else (200.0, 225.0, 250.0)
        window.curves_y_combo.setCurrentText(CURVE_IA)
        window.curves_x_combo.setCurrentText(over)
        pm = window.plot_mgr
        self._with_a_finished_scan(window)
        pm.points = [dict(p, ug2=screen) for screen in screens for p in _old_scan()]
        pm.set_scan_ug2_track(False)
        pm.refresh_ug2_combos(pm.points)
        pm.invalidate_cache()
        pm.render_all()
        assert set(named()) == {"250"}
        _arm(window, monkeypatch)
        window._run_scan()
        window.conn_mgr.update_io_stats = MagicMock()
        window.scan_in_progress = True
        for screen in (250.0, 150.0):
            for point in _curve(-7.0, screen):
                window._on_point(point)
            window._on_point({"event": SCAN_EVENT_CURVE_DONE, "ug1": -7.0, "ug2": screen})
            assert named() == []
            renderer = window.plot_renderer
            assert renderer.on_transfer.marker._curves == renderer.on_curves.marker._curves == []
            assert not renderer.on_transfer.labels.shown()

    def test_the_working_line_of_the_last_scan_is_not_drawn_again(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        self._with_a_finished_scan(window)
        line = window.working_line
        window.load_line_cb.setChecked(True)
        line._timer.stop()
        line._recompute()
        assert line._labels, "the old scan gave the line no markers"
        _arm(window, monkeypatch)
        window._run_scan()
        assert line._timer.isActive()
        line._timer.stop()
        line._recompute()
        assert line._labels == []
        assert window.load_line_info.text() == t("plot.Wl_no_data")


class TestAScanStartDropsTheLineOfATriodeScan:
    """The twin on a triode, which has no screen level to lose with its
    points."""

    def _triode_scan(self) -> List[Dict]:
        return [{"ua": ua, "ug1": ug1, "series_id": 0,
                 "ia": max(0.05, 0.12 * ua + 6.0 * ug1)}
                for ug1 in (-8.0, -6.0, -4.0, -2.0, 0.0)
                for ua in (50.0, 100.0, 150.0, 200.0, 250.0)]

    def test_the_line_is_recomputed_and_finds_no_data(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        _pick_lamp(window, triode=True)
        window.plot_mgr.points = self._triode_scan()
        window.plot_mgr.invalidate_cache()
        window.plot_mgr.set_scan_ug2_track(True)
        window.plot_mgr.render_all()
        panel = window.amp_control_panel
        panel.ub_spin.setValue(250.0)
        panel.ra_spin.setValue(10.0)
        panel.ug1_spin.setValue(-4.0)
        line = window.working_line
        window.load_line_cb.setChecked(True)
        line._timer.stop()
        line._recompute()
        assert line._labels, "the old scan gave the line no markers"

        _arm(window, monkeypatch)
        window._run_scan()
        window.scan_ctrl.start_scan.assert_called_once()
        line._timer.stop()
        line._recompute()
        assert line._labels == []
        assert window.load_line_info.text() == t("plot.Wl_no_data")


def _polylines(plot: pg.PlotWidget) -> int:
    count = 0
    for item in plot.listDataItems():
        xs = item.getData()[0]
        if xs is not None and len(xs) >= 2:
            count += 1
    return count


def _maps_drawn(window: MainWindow) -> List[str]:
    return sorted(key for key, heat_map in window.plot_mgr.renderer.maps.items()
                  if heat_map.image.image is not None)


def _limits(window: MainWindow, shown: bool) -> None:
    """The limit overlays of the 2D plot — the empty plot used to be
    cleared only when one of them was to be drawn on it."""
    for box in (window.pa_max_cb, window.ua_max_cb, window.ia_max_limit_cb):
        box.setChecked(shown)


class TestAPlotWithoutPointsIsEmptied:

    def _show(self, window: MainWindow, points: List[Dict]) -> None:
        _pick_lamp(window, triode=False)
        window.plot_mgr.points = points
        window.plot_mgr.invalidate_cache()
        window.plot_mgr.set_scan_ug2_track(False)
        window.plot_mgr.refresh_lamp_combos()
        window.plot_mgr.refresh_ug2_combos(points)
        window.plot_mgr.render_all()

    def _tabs(self, window: MainWindow) -> Dict[str, int]:
        renderer = window.plot_mgr.renderer
        return {"2D": _polylines(renderer.plot),
                "transfer": _polylines(renderer.transfer_plot),
                "curves": _polylines(renderer.curves_plot)}

    def test_the_scan_is_drawn_on_every_tab_to_begin_with(
            self, window: MainWindow) -> None:
        _limits(window, shown=False)
        self._show(window, _old_scan())
        assert all(count > 0 for count in self._tabs(window).values())
        assert _maps_drawn(window)

    @pytest.mark.parametrize("limits_shown", [False, True])
    def test_a_scan_start_takes_the_last_scan_off_every_tab(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
            limits_shown: bool) -> None:
        _limits(window, shown=limits_shown)
        self._show(window, _old_scan())
        renderer = window.plot_mgr.renderer
        _arm(window, monkeypatch)
        window._run_scan()
        window.scan_ctrl.start_scan.assert_called_once()
        tabs = self._tabs(window)
        assert tabs["transfer"] == 0 and tabs["curves"] == 0
        assert _maps_drawn(window) == []
        assert renderer.on_2d.by_series == {}
        assert not (renderer.on_2d.scale and renderer.on_2d.scale.isVisible())
        # of the 2D plot only the limit overlays remain, when shown
        assert (tabs["2D"] > 0) is limits_shown

    def test_a_scan_start_leaves_the_overlays_on_every_tab(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        _limits(window, shown=False)
        overlay = [p for ug1 in (-8.0, -6.0)
                   for p in _curve(ug1, 250.0, sid=OVERLAY_SID, scale=0.7)]
        self._show(window, overlay)
        only_the_overlay = self._tabs(window)
        self._show(window, _old_scan() + overlay)
        assert self._tabs(window) != only_the_overlay
        _arm(window, monkeypatch)
        window._run_scan()
        assert self._tabs(window) == only_the_overlay
        assert set(window.plot_mgr.renderer.on_2d.by_series) == {OVERLAY_SID}

    def _series_listed(self, window: MainWindow) -> Dict[str, list]:
        calc = window.lamp_calc_combo
        shown = window.lamp_display_combo._model
        return {
            "calc": [calc.itemData(i) for i in range(calc.count())],
            "display": [shown.item(i).data(Qt.ItemDataRole.UserRole)
                        for i in range(shown.rowCount())],
            "screens": [window.ug2_calc_combo.itemText(i)
                        for i in range(window.ug2_calc_combo.count())],
        }

    def test_a_scan_start_lists_the_series_and_screens_that_are_left(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        _limits(window, shown=False)
        other_screen = 150.0
        overlay = [p for ug1 in (-8.0, -6.0)
                   for p in _curve(ug1, other_screen, sid=OVERLAY_SID)]
        window.plot_mgr.series_labels = {OVERLAY_SID: "another tube"}
        self._show(window, _old_scan() + overlay)
        before = self._series_listed(window)
        assert len(before["calc"]) == 2 and len(before["screens"]) == 2
        _arm(window, monkeypatch)
        window._run_scan()
        assert self._series_listed(window) == {
            "calc": [OVERLAY_SID], "display": [OVERLAY_SID],
            "screens": [f"{other_screen:g}"]}

    def test_a_scan_start_with_nothing_left_lists_nothing(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        _limits(window, shown=False)
        self._show(window, _old_scan())
        _arm(window, monkeypatch)
        window._run_scan()
        assert self._series_listed(window) == {
            "calc": [], "display": [], "screens": []}

    def test_the_2d_plot_alone_is_emptied_the_same_way(
            self, window: MainWindow) -> None:
        _limits(window, shown=False)
        self._show(window, _old_scan())
        window.plot_mgr.points = []
        window.plot_mgr.render_2d_only()
        assert self._tabs(window) == {"2D": 0, "transfer": 0, "curves": 0}

    def test_the_limits_stay_on_the_emptied_plot(
            self, window: MainWindow) -> None:
        _limits(window, shown=False)
        self._show(window, _old_scan())
        window.pa_max_cb.setChecked(True)
        window.plot_mgr.points = []
        window.plot_mgr.render_all()
        tabs = self._tabs(window)
        assert tabs["2D"] > 0
        assert tabs["transfer"] == 0 and tabs["curves"] == 0

    def test_removing_the_last_series_empties_every_tab(
            self, window: MainWindow) -> None:
        _limits(window, shown=False)
        self._show(window, [dict(p, series_id=OVERLAY_SID)
                            for p in _old_scan()])
        window.plot_mgr.clear_series([OVERLAY_SID])
        assert self._tabs(window) == {"2D": 0, "transfer": 0, "curves": 0}
        assert _maps_drawn(window) == []

    def test_the_working_line_comes_back_with_new_data(
            self, window: MainWindow) -> None:
        """Emptying the 2D plot takes the items of the line off it; the
        line has to be told, or it never puts them back."""
        _limits(window, shown=False)
        self._show(window, _old_scan())
        line = window.working_line
        window.load_line_cb.setChecked(True)
        line._timer.stop()
        line._recompute()
        assert line._line_item.scene() is not None
        window.plot_mgr.points = []
        window.plot_mgr.render_all()
        self._show(window, _old_scan())
        line.invalidate()
        line._timer.stop()
        line._recompute()
        assert line._line_item.scene() is not None
        assert len(line._line_item.getData()[0]) >= 2


class TestClearingThePlotForgetsTheAnalysis:
    """The twin of the scan start: every way the data leave."""

    def test_clear_all(self, window: MainWindow) -> None:
        _pick_lamp(window, triode=False)
        window.plot_mgr.points = _old_scan()
        window.plot_mgr.render_all()
        window.amplifier.result = object()
        window.warning_indicator.tell("analysis", ["a warning of the last tube"])
        window.plot_mgr.clear_all()
        assert window.amplifier.result is None
        assert "analysis" not in window.warning_indicator.told


class TestTheZoneOfTheFinishedRun:

    def _points(self) -> List[Dict]:
        return [{"ua": 100.0, "ug1": -1.0, "ia": 5.0, "ug2": 115.0},
                {"ua": 150.0, "ug1": -1.0, "ia": 6.0, "ug2": 165.0}]

    def _run_then_arm_the_next(self, window: MainWindow,
                               monkeypatch: pytest.MonkeyPatch) -> None:
        _pick_lamp(window, triode=False)
        _arm(window, monkeypatch)
        window.ug2_track_radio.setChecked(True)
        window.ug2_offset.setValue(15.0)
        window.ua_stop.setValue(250.0)      # (the screen goes 15 V further)
        window._run_scan()
        window.scan_ctrl.start_scan.assert_called_once()
        # the next run, armed while this one goes on
        window.ug2_sweep_radio.setChecked(True)
        window.ug2_offset.setValue(40.0)

    def test_how_the_screen_was_driven_comes_from_the_run(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        self._run_then_arm_the_next(window, monkeypatch)
        _finish(window, self._points())
        zone = window.srk.compute_from_scan.call_args.args[1]
        assert zone["ug2_track_ua"] is True
        assert zone["ug2_offset"] == 15.0
        assert zone["is_triode"] is False

    def test_its_bounds_are_read_when_the_run_ends(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        self._run_then_arm_the_next(window, monkeypatch)
        window.zone_ua_min.setValue(77.0)
        window.zone_ug1_max.setValue(-0.5)
        _finish(window, self._points())
        zone = window.srk.compute_from_scan.call_args.args[1]
        assert zone["ua_min"] == 77.0
        assert zone["ug1_max"] == -0.5

    def test_the_file_records_the_zone_the_srk_is_computed_in(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        self._run_then_arm_the_next(window, monkeypatch)
        _finish(window, self._points())
        zone, meta = window.srk.compute_from_scan.call_args.args[1:3]
        assert meta["_zone"] == zone
        assert window.records.scan["_zone"] == zone

    def test_a_scan_saved_after_a_failure_takes_the_same_zone(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        self._run_then_arm_the_next(window, monkeypatch)
        window.plot_mgr.points = [dict(p, series_id=0)
                                  for p in self._points()]
        window.srk = MagicMock()
        ctrl = MagicMock()
        ctrl.scan_start_time = None
        ctrl.points_of_the_run = window.plot_mgr.points
        window.scan_ctrl = ctrl
        window._on_scan_failed("the port is gone")
        zone, meta = window.srk.compute_from_scan.call_args.args[1:3]
        assert zone["ug2_track_ua"] is True
        assert zone["ug2_offset"] == 15.0
        assert meta["_zone"] == zone

    def test_the_file_records_the_offset_of_the_run(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        self._run_then_arm_the_next(window, monkeypatch)
        _finish(window, self._points())
        meta = window.srk.compute_from_scan.call_args.args[2]
        assert meta["scan"]["ug2_offset"] == 15.0

    def test_a_triode_run_keeps_its_zone_when_a_pentode_is_picked_next(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        _pick_lamp(window, triode=True)
        _arm(window, monkeypatch)
        window._run_scan()
        _pick_lamp(window, triode=False)
        _finish(window, self._points())
        zone = window.srk.compute_from_scan.call_args.args[1]
        assert zone["is_triode"] is True


class TestTheSrkOfAScanInAZoneBetweenLevels:

    def _computed(self, zone: Dict) -> tuple:
        controller = SrkController()
        labels: List[str] = []
        saved: List[Dict] = []
        controller.label_changed.connect(labels.append)
        controller.measurement_ready.connect(
            lambda measurement, _points: saved.append(measurement))
        controller.compute_from_scan(
            _linear_triode(), zone, {"tube_type": "any"}, is_triode=True)
        return labels[-1], saved[-1]["srk"]

    @staticmethod
    def _count(label: str) -> str:
        """What the line says of the points of its zone."""
        return label.split("\n")[1].split(PARTS_SEPARATOR)[0]

    def _zone(self, ug1_min: float, ug1_max: float) -> Dict:
        return {"ua_min": 92.0, "ua_max": 108.0, "ug1_min": ug1_min,
                "ug1_max": ug1_max, "ug2": 0.0}

    def test_it_is_computed_and_marked_as_widened(
            self, qapp: QApplication) -> None:
        label, srk = self._computed(self._zone(-7.6, -7.2))
        assert srk["s"] == pytest.approx(LINEAR_S_MA_V, rel=0.01)
        assert srk["r"] == pytest.approx(LINEAR_R_KOHM, rel=0.01)
        assert srk["k"] == pytest.approx(LINEAR_S_MA_V * LINEAR_R_KOHM, rel=0.01)
        assert self._count(label) == t("srk.pt_suffix", count=0) + " ~"
        assert t("srk.Centre_outside_scan") not in label

    def test_a_zone_the_scan_does_not_bracket_says_so(
            self, qapp: QApplication) -> None:
        label, srk = self._computed(self._zone(-9.6, -9.2))
        assert srk == {"s": None, "r": None, "k": None}
        assert t("srk.Centre_outside_scan") in label

    def test_a_level_read_just_under_a_bound_is_of_the_zone(
            self, qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
        """Asked for on the bound, the level is read 0.05 V lower, the anode a
        volt lower: the line counted none, and marked its figures as taken
        from around the zone."""
        points = [{**p, "ug1": p["ug1"] - 0.05, "ua": p["ua"] - 1.0} for p in _linear_triode()]
        monkeypatch.setattr(sys.modules[__name__], "_linear_triode", lambda: points)
        zone = dict(self._zone(min(GRID_LEVELS_V), max(GRID_LEVELS_V)),
                    ua_min=min(p["ua"] for p in points) + 1.0)
        label, _srk = self._computed(zone)
        assert self._count(label) == t("srk.pt_suffix", count=len(points))

    def test_a_zone_holding_a_level_is_not_marked(
            self, qapp: QApplication) -> None:
        label, srk = self._computed(self._zone(-8.1, -5.9))
        assert srk["s"] == pytest.approx(LINEAR_S_MA_V, rel=0.01)
        in_zone = len(GRID_LEVELS_V) * 3
        assert self._count(label) == t("srk.pt_suffix", count=in_zone)
