"""The limits on the plots and the dissipation limit of the analysis are
those of the tube whose data are shown.

The lamp selector says what the next run is armed for. The limits were
read from it all the same: a measurement of another tube shown from
Compare was drawn under the selected tube's Pa hyperbola and analysed
against its dissipation limit, and picking a tube for the next scan
rewrote the limit of the scan still on the screen. The tube type is a
property of the series; the limit controls stay those of the tube about
to be scanned — one of them is the protection limit of the scan.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest

import pyqtgraph as pg
from PySide6.QtWidgets import QApplication, QMessageBox

from app.main_window import MainWindow
from app.main_window_settings import DEFAULT_PA_MAX_W
from app.plotting.curve_families import NominalSlope
from app.plotting.overlays import PlaceLimits, ScreenLimit, draw_pa_hyperbola
from i18n_setup import t
from lm19.config import LampConfig, LampNominal
from lm19.constants import TOPOLOGY_TRIODE_CONNECTED
from lm19.plot_style import COLOR_ZONE

pytestmark = [pytest.mark.smoke_ui]

# ── module local constants ──
OVERLAY_SID = 1
OTHER_SID = 2
NOT_A_TUBE = "no such tube in the catalogue"


def _two_tubes(window: MainWindow) -> Tuple[LampConfig, LampConfig]:
    """Two pentodes of the catalogue whose every limit differs — picked
    by what their entries hold."""
    fields = ("pa_max", "pig2_max", "ua_max_limit", "ia_max_limit")
    lamps = [lamp for lamp in window.lamps
             if not lamp.is_triode and lamp.s > 0
             and all(getattr(lamp, f) for f in fields)]
    for one in lamps:
        for other in lamps:
            if all(getattr(one, f) != getattr(other, f) for f in fields) \
                    and one.s != other.s:
                return one, other
    pytest.fail("the catalogue has no two pentodes with all limits apart")


def _select(window: MainWindow, lamp: LampConfig) -> None:
    index = window.lamp_combo.findText(lamp.tube_type)
    assert index >= 0
    window.lamp_combo.setCurrentIndex(index)


def _points(tube: str, sid: int = OVERLAY_SID) -> List[Dict]:
    return [{"ua": ua, "ug1": ug1, "ug2": 250.0, "ig2": 1.0,
             "ia": 0.1 * ua + 2.0 * (ug1 + 12.0), "series_id": sid,
             "lamp_type": tube, "lamp_id": "x"}
            for ug1 in (-9.0, -7.0, -5.0, -3.0)
            for ua in (50.0, 100.0, 150.0, 200.0, 250.0)]


def _tied_points(tube: str, sid: int = OVERLAY_SID) -> List[Dict]:
    """The same tube with its screen on the anode: the screen reads the
    anode voltage at every point."""
    return [dict(point, ug2=point["ua"]) for point in _points(tube, sid)]


def _show(window: MainWindow, tube: str, sid: int = OVERLAY_SID,
          points: Optional[List[Dict]] = None) -> None:
    """Show a measurement of ``tube`` from Compare; with ``points`` — a
    measurement taken with the screen following the anode."""
    window._on_compare_show_main_plot(
        points if points is not None else _points(tube, sid),
        {sid: "shown"}, {}, {sid: points is not None})


def _analyse(window: MainWindow, sid: int) -> None:
    combo = window.amp_control_panel.source_combo
    index = combo.findData(sid)
    assert index >= 0, "the series is not offered for analysis"
    combo.setCurrentIndex(index)
    window.amplifier.update()


def _limit_controls(window: MainWindow) -> Dict[str, float]:
    return {"pa": window.pa_max_input.value(),
            "pg2": window.pg2_max_input.value(),
            "ua": window.ua_max_input.value(),
            "ia": window.ia_max_limit_input.value()}


def _all_limits_on(window: MainWindow) -> None:
    for box in (window.pa_max_cb, window.pg2_max_cb, window.ua_max_cb,
                window.ia_max_limit_cb):
        box.setChecked(True)


class TestTheTubeTypeOfASeries:

    def test_a_series_shown_from_compare_carries_it_in_its_points(
            self, window: MainWindow) -> None:
        _show(window, "EL84")
        assert window.plot_mgr.series_tube_type(OVERLAY_SID) == "EL84"

    def test_a_series_that_is_not_on_the_plot_has_none(
            self, window: MainWindow) -> None:
        _show(window, "EL84")
        assert window.plot_mgr.series_tube_type(OTHER_SID) == ""

    def test_the_current_scan_has_none_before_a_scan(
            self, window: MainWindow) -> None:
        assert window.plot_mgr.series_tube_type(0) == ""

    def test_a_model_is_of_the_tube_it_was_fitted_to(
            self, window: MainWindow) -> None:
        _show(window, "EL84")
        window.plot_mgr.series_model_parents[OTHER_SID] = OVERLAY_SID
        assert window.plot_mgr.series_tube_type(OTHER_SID) == "EL84"

    def test_clearing_the_plot_forgets_the_tube_of_the_scan(
            self, window: MainWindow) -> None:
        window.plot_mgr.scan_tube_type = "EL84"
        window.plot_mgr.clear_all()
        assert window.plot_mgr.series_tube_type(0) == ""


class TestAScanIsStampedWithItsTube:

    def _start(self, window: MainWindow,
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
        window._run_scan()
        window.scan_ctrl.start_scan.assert_called_once()

    def test_the_tube_is_that_of_the_start(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        one, other = _two_tubes(window)
        _select(window, one)
        self._start(window, monkeypatch)
        _select(window, other)             # armed for the next run
        assert window.plot_mgr.series_tube_type(0) == one.tube_type

    def test_the_protection_limit_of_a_scan_is_that_of_its_own_tube(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """The data of another tube on the plots do not reach the limit
        the scan is protected with."""
        one, other = _two_tubes(window)
        _select(window, one)
        _show(window, other.tube_type)
        _analyse(window, OVERLAY_SID)
        self._start(window, monkeypatch)
        settings = window.scan_ctrl.start_scan.call_args.args[1]
        assert settings.pa_max_w == one.pa_max
        assert window.pa_max_input.value() == one.pa_max


class TestTheLimitsDrawnOnThePlots:

    def test_data_of_the_selected_tube_take_the_controls(
            self, window: MainWindow) -> None:
        one, _other = _two_tubes(window)
        _select(window, one)
        _show(window, one.tube_type)
        window.pa_max_input.setValue(one.pa_max + 3.0)   # the user's own
        manager = window.plot_mgr
        assert manager._tube_of_the_data() is None
        assert manager._limit("pa_max_input", "pa_max") == one.pa_max + 3.0
        assert manager._tube_of_limits() is None
        assert manager._nominal_s() == one.s

    def test_data_of_another_tube_take_its_limits(
            self, window: MainWindow) -> None:
        one, other = _two_tubes(window)
        _select(window, one)
        _show(window, other.tube_type)
        manager = window.plot_mgr
        assert manager._tube_of_the_data().tube_type == other.tube_type
        assert manager._limit("pa_max_input", "pa_max") == other.pa_max
        assert manager._limit("pg2_max_input", "pig2_max") == other.pig2_max
        assert manager._limit("ua_max_input", "ua_max_limit") == (
            other.ua_max_limit)
        assert manager._limit("ia_max_limit_input", "ia_max_limit") == (
            other.ia_max_limit)
        assert manager._tube_of_limits() == other.tube_type
        assert manager._nominal_s() == other.s

    def test_a_tube_without_a_current_limit_gets_the_range_of_the_instrument(
            self, window: MainWindow) -> None:
        one, _other = _two_tubes(window)
        bare = next(lamp for lamp in window.lamps if lamp.ia_max_limit is None)
        _select(window, one)
        assert window.ia_max_limit_input.value() == one.ia_max_limit
        _select(window, bare)
        assert window.ia_max_limit_input.value() == bare.limits["ia_max"]

    def test_the_power_limits_are_shown_to_the_digit_of_the_card(
            self, window: MainWindow) -> None:
        for lamp in window.lamps:
            if lamp.pig2_max is None or lamp.is_triode:
                continue
            _select(window, lamp)
            assert window.pg2_max_input.value() == lamp.pig2_max, lamp.tube_type
            assert window.pa_max_input.value() == lamp.pa_max, lamp.tube_type

    def test_the_controls_keep_the_limits_of_the_selected_tube(
            self, window: MainWindow) -> None:
        one, other = _two_tubes(window)
        _select(window, one)
        before = _limit_controls(window)
        _show(window, other.tube_type)
        assert _limit_controls(window) == before
        assert before["pa"] == one.pa_max

    def test_the_nominal_slope_is_that_of_the_connection_of_the_data(
            self, window: MainWindow) -> None:
        """A pentode shown with its screen on the anode has another
        slope than its pentode card says: the line stands at the value
        the card gives for that connection."""
        tied_slope = 2.6
        one, other = _two_tubes(window)
        assert tied_slope not in (one.s, other.s)
        _select(window, one)
        _show(window, other.tube_type, points=_tied_points(other.tube_type))
        manager = window.plot_mgr
        carded = dataclasses.replace(other, triode_connected=LampNominal(
            ua=250.0, ug1=-20.0, ug2=0.0, ia=31.0, ig2=0.0, s=tied_slope,
            r=2.6, k=6.8))
        manager.lamp_of_data = lambda _sid: carded
        assert manager.series_topology(OVERLAY_SID) == (
            TOPOLOGY_TRIODE_CONNECTED)
        assert manager._nominal_s() == tied_slope
        # a card that gives the current of the connection only: no line
        manager.lamp_of_data = lambda _sid: dataclasses.replace(
            carded, triode_connected=dataclasses.replace(
                carded.triode_connected, s=0.0))
        assert manager._nominal_s() is None
        # and a card with no values for the connection: no line either
        manager.lamp_of_data = lambda _sid: dataclasses.replace(
            other, triode_connected=None)
        assert manager._nominal_s() is None

    def test_data_of_the_selected_tube_are_read_by_their_connection_too(
            self, window: MainWindow) -> None:
        """The tube picked for the next run is the tube of the data: the
        slope is still the one of the connection the data were taken
        in, not the pentode's of the control."""
        one, _other = _two_tubes(window)
        _select(window, one)
        _show(window, one.tube_type, points=_tied_points(one.tube_type))
        manager = window.plot_mgr
        assert manager._tube_of_the_data() is None
        nominal = one.nominal_for(TOPOLOGY_TRIODE_CONNECTED)
        expected = nominal.s if nominal is not None and nominal.s > 0 else None
        assert manager._nominal_s() == expected
        assert manager._nominal_s() != one.s

    def test_a_limit_the_catalogue_does_not_give_is_not_drawn(
            self, window: MainWindow) -> None:
        """The control holds the limit of the tube selected: drawn over
        the data of another one it would pass for its own."""
        one, other = _two_tubes(window)
        _select(window, one)
        _show(window, other.tube_type)
        bare = dataclasses.replace(other, pa_max=None, s=0.0)
        window.plot_mgr.lamp_of_data = lambda _sid: bare
        manager = window.plot_mgr
        assert window.pa_max_input.value() == one.pa_max
        assert manager._limit("pa_max_input", "pa_max") == 0.0
        assert manager._nominal_s() is None

    def test_a_tube_of_unknown_type_takes_the_controls(
            self, window: MainWindow) -> None:
        one, _other = _two_tubes(window)
        _select(window, one)
        _show(window, NOT_A_TUBE)
        assert window.plot_mgr._tube_of_the_data() is None
        assert window.plot_mgr._limit("pa_max_input", "pa_max") == one.pa_max

    def test_every_plot_is_handed_the_limits_of_the_data(
            self, window: MainWindow) -> None:
        one, other = _two_tubes(window)
        _select(window, one)
        _all_limits_on(window)
        renderer = window.plot_mgr.renderer
        for name in ("render_plot_2d", "render_pa_map", "render_gm_rp", "render_curves"):
            setattr(renderer, name, MagicMock())
        window.curves_y_combo.setCurrentText("Gm")
        _show(window, other.tube_type)
        drawn = renderer.render_plot_2d.call_args.kwargs["limits"]
        assert drawn.places == {OVERLAY_SID: PlaceLimits(
            other.tube_type, other.pa_max, other.ua_max_limit, other.ia_max_limit)}
        assert drawn.chosen == one.tube_type
        assert drawn.screens == {OVERLAY_SID: ScreenLimit(other.pig2_max, other.tube_type)}
        assert renderer.render_pa_map.call_args.kwargs["pa_max"] == (
            other.pa_max)
        assert renderer.render_pa_map.call_args.kwargs["limits_of"] == other.tube_type
        assert renderer.render_gm_rp.call_args.kwargs["nominal_s"] == other.s
        assert renderer.render_curves.call_args.kwargs["nominal_slopes"] == [
            NominalSlope(other.s, frozenset({OVERLAY_SID}), other.tube_type)]

    @pytest.mark.parametrize("box, limit", [
        ("pa_max_cb", "pa_max"), ("pg2_max_cb", "screens"),
        ("ua_max_cb", "ua_max"), ("ia_max_limit_cb", "ia_max")])
    def test_a_limit_whose_box_is_not_ticked_is_not_drawn(
            self, window: MainWindow, box: str, limit: str) -> None:
        one, _other = _two_tubes(window)
        _select(window, one)
        _all_limits_on(window)
        getattr(window, box).setChecked(False)
        renderer = window.plot_mgr.renderer
        for name in ("render_plot_2d", "render_pa_map"):
            setattr(renderer, name, MagicMock())
        _show(window, one.tube_type)
        drawn = renderer.render_plot_2d.call_args.kwargs["limits"]
        places = drawn.places[OVERLAY_SID]
        asked = {"pa_max": places.pa_max, "screens": drawn.screens, "ua_max": places.ua_max, "ia_max": places.ia_max}
        assert [name for name, value in asked.items() if not value] == [limit]
        assert (renderer.render_pa_map.call_args.kwargs["pa_max"] is None) == (limit == "pa_max")

    def test_on_the_maps_they_are_of_the_series_they_are_drawn_for(
            self, window: MainWindow) -> None:
        one, other = _two_tubes(window)
        _select(window, one)
        both = (_points(one.tube_type, OVERLAY_SID)
                + _points(other.tube_type, OTHER_SID))
        window._on_compare_show_main_plot(
            both, {OVERLAY_SID: "first", OTHER_SID: "second"}, {})
        calc = window.lamp_calc_combo
        calc.setCurrentIndex(calc.findData(OTHER_SID))
        assert window.plot_mgr.calc_series_id() == OTHER_SID
        assert window.plot_mgr._limit("pa_max_input", "pa_max") == (
            other.pa_max)
        calc.setCurrentIndex(calc.findData(OVERLAY_SID))
        assert window.plot_mgr._limit("pa_max_input", "pa_max") == one.pa_max


class TestTheZoneOfTheNextRun:
    """Two dashed lines mark the anode voltages S/R/K will be taken between -
    by the run armed, on the tube chosen for it. Over the curves of another
    tube they were taken for a mark of those."""

    def _marked(self, window: MainWindow) -> List[float]:
        return sorted(item.value() for item in window.plot_renderer.plot.getPlotItem().items
                      if isinstance(item, pg.InfiniteLine) and item.angle == 90
                      and item.pen.color().rgb() == pg.mkColor(COLOR_ZONE).rgb()
                      and item.isVisible())

    def test_goes_where_its_fields_say(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        """The lines stood where they had been until something else drew the
        plot anew. (Only they move: a tick of a field is no reason to draw it.)"""
        one, other = _two_tubes(window)
        _select(window, one)
        _show(window, one.tube_type)
        drawn: List[object] = []
        monkeypatch.setattr(window.plot_mgr.renderer, "render_plot_2d", lambda *a, **k: drawn.append(a))
        window.zone_ua_min.setValue(110.0)
        window.zone_ua_max.setValue(140.0)
        assert self._marked(window) == [110.0, 140.0] and not drawn
        monkeypatch.undo()
        _show(window, other.tube_type)
        window.zone_ua_min.setValue(120.0)
        assert self._marked(window) == []
        window.plot_mgr.clear_all()
        window.zone_ua_min.setValue(130.0)
        assert self._marked(window) == []

    def test_stands_over_the_data_of_its_tube_alone(self, window: MainWindow) -> None:
        one, other = _two_tubes(window)
        _select(window, one)
        zone = [window.zone_ua_min.value(), window.zone_ua_max.value()]
        _show(window, one.tube_type)
        assert self._marked(window) == zone
        _show(window, other.tube_type)
        assert self._marked(window) == []
        # of several tubes while that one is in sight, whichever the maps are of
        window._on_compare_show_main_plot(
            _points(one.tube_type, OVERLAY_SID) + _points(other.tube_type, OTHER_SID),
            {OVERLAY_SID: "first", OTHER_SID: "second"}, {})
        calc = window.lamp_calc_combo
        for sid in (OTHER_SID, OVERLAY_SID):
            calc.setCurrentIndex(calc.findData(sid))
            for ticked, marked in ([OTHER_SID], []), ([OVERLAY_SID], zone), ([OVERLAY_SID, OTHER_SID], zone):
                window.lamp_display_combo.set_checked_values(ticked)
                window.lamp_display_combo.selectionChanged.emit()
                assert self._marked(window) == marked, (sid, ticked)


class TestTheHyperbolaNamesItsTube:

    def _labels(self, plot: pg.PlotWidget) -> List[str]:
        return [item.toPlainText() for item in plot.getPlotItem().items
                if isinstance(item, pg.TextItem)]

    def test_a_limit_of_another_tube_is_labelled_with_it(
            self, qapp: QApplication) -> None:
        plot = pg.PlotWidget()
        plot.setXRange(0.0, 400.0, padding=0)
        plot.setYRange(0.0, 200.0, padding=0)
        draw_pa_hyperbola(plot, 25.0, "EL34")
        (label,) = self._labels(plot)
        assert "Pa_max=25W" in label and "EL34" in label

    def test_the_limit_of_the_control_needs_no_label(
            self, qapp: QApplication) -> None:
        plot = pg.PlotWidget()
        draw_pa_hyperbola(plot, 25.0)
        assert self._labels(plot) == []

    def test_the_2d_plot_of_the_window_carries_it(
            self, window: MainWindow) -> None:
        one, other = _two_tubes(window)
        _select(window, one)
        window.pa_max_cb.setChecked(True)
        _show(window, other.tube_type)
        named = [text for text in self._labels(window.plot_renderer.plot)
                 if other.tube_type in text]
        assert len(named) == 1 and f"Pa_max={other.pa_max:g}W" in named[0]
        _show(window, one.tube_type)
        assert not [text for text in self._labels(window.plot_renderer.plot)
                    if "Pa_max" in text]

    def test_the_label_does_not_move_the_view(
            self, qapp: QApplication) -> None:
        plot = pg.PlotWidget()
        box = plot.getPlotItem().getViewBox()
        plot.setXRange(0.0, 400.0, padding=0)
        plot.setYRange(0.0, 200.0, padding=0)
        draw_pa_hyperbola(plot, 25.0, "EL34")
        (label,) = [item for item in plot.getPlotItem().items
                    if isinstance(item, pg.TextItem)]
        assert label not in box.addedItems


class TestTheLimitOfTheAnalysis:

    def test_a_measurement_of_another_tube_is_analysed_against_its_limit(
            self, window: MainWindow) -> None:
        one, other = _two_tubes(window)
        _select(window, one)
        spin = window.amp_control_panel.pa_max_spin
        assert spin.value() == one.pa_max
        _show(window, other.tube_type)
        _analyse(window, OVERLAY_SID)
        assert spin.value() == other.pa_max
        assert window.amplifier.result.params.pa_max == other.pa_max
        # ... and those that have no field of their own
        asked = window.amp_control_panel.optimizer_constraints()
        assert (asked.pg2_max_w, asked.ua_max_v) == (
            other.pig2_max or 0.0, other.ua_max_limit)

    def test_picking_a_tube_for_the_next_run_leaves_that_limit(
            self, window: MainWindow) -> None:
        one, other = _two_tubes(window)
        _select(window, one)
        _show(window, other.tube_type)
        _analyse(window, OVERLAY_SID)
        third = next(lamp for lamp in window.lamps
                     if lamp.tube_type not in (one.tube_type,
                                               other.tube_type)
                     and lamp.pa_max not in (None, other.pa_max))
        _select(window, third)
        window.amplifier.update()
        assert window.amp_control_panel.pa_max_spin.value() == other.pa_max

    @pytest.mark.parametrize("picked", [
        "a triode", "a pentode of another Pa max", "a pentode of the same Pa max",
        "a tube whose stage is the same"])
    def test_nor_does_it_hand_over_the_rest_of_its_card(
            self, window: MainWindow, picked: str) -> None:
        """What the card holds without a field here: the dissipation of the
        screen, the voltage of the anode, the ranges of the optimizer. Picked
        for the next run, an ECC83 left the screen of an EL84 without a limit."""
        one, other = _two_tubes(window)
        _select(window, one)
        _show(window, other.tube_type)
        _analyse(window, OVERLAY_SID)
        panel = window.amp_control_panel

        def held() -> Tuple[float, ...]:
            asked = panel.optimizer_constraints()
            return (asked.pa_max_w, asked.pg2_max_w, asked.ua_max_v,
                    panel.params_snapshot().pg2_max,
                    panel.optimizer.opt_ub_min_spin.value(), panel.optimizer.opt_ub_max_spin.value(),
                    panel.optimizer.opt_ug2_min_spin.value(), panel.optimizer.opt_ug2_max_spin.value())

        # ... the ranges as the user narrowed them, too
        panel.optimizer.opt_ub_max_spin.setValue(panel.optimizer.opt_ub_max_spin.value() - 20.0)
        panel.optimizer.opt_ug2_max_spin.setValue(panel.optimizer.opt_ug2_max_spin.value() - 30.0)
        before = held()
        assert before[:3] == (other.pa_max, other.pig2_max, other.ua_max_limit)
        apart = [lamp for lamp in window.lamps
                 if (lamp.pig2_max, lamp.ua_max_limit) != (other.pig2_max, other.ua_max_limit)]
        if picked == "a triode":
            third = next(lamp for lamp in apart if lamp.is_triode)
        elif picked == "a pentode of another Pa max":
            third = next(lamp for lamp in apart
                         if not lamp.is_triode and lamp.pa_max != other.pa_max
                         and lamp.tube_type != one.tube_type)
        else:
            # (the one picked, with the limits of nobody)
            third = next(lamp for lamp in apart if lamp.tube_type != one.tube_type)
            spot = window.lamps.index(third)
            same = dict(pa_max=other.pa_max, pig2_max=99.0, ua_max_limit=111.0)
            if picked == "a tube whose stage is the same":
                same.update(ra=panel.ra_spin.value(), ua=panel.ub_spin.value(),
                            ug1=panel.ug1_spin.value())
            third = window.lamps[spot] = dataclasses.replace(third, **same)
        _select(window, third)
        assert held() == before

    def test_the_limit_stays_the_users_to_change(
            self, window: MainWindow) -> None:
        one, other = _two_tubes(window)
        _select(window, one)
        _show(window, other.tube_type)
        _analyse(window, OVERLAY_SID)
        spin = window.amp_control_panel.pa_max_spin
        spin.setValue(other.pa_max + 2.0)
        window.amplifier.update()
        assert spin.value() == other.pa_max + 2.0

    def test_putting_the_limit_in_does_not_start_a_second_analysis(
            self, window: MainWindow) -> None:
        one, other = _two_tubes(window)
        _select(window, one)
        _show(window, other.tube_type)
        combo = window.amp_control_panel.source_combo
        combo.setCurrentIndex(combo.findData(OVERLAY_SID))
        _select(window, one)               # the control is put back
        window.amp_control_panel.pa_max_spin.setValue(one.pa_max)
        window.amplifier.card.held_to = one.tube_type
        analyze = MagicMock(wraps=window.amp_engine.analyze)
        window.amp_engine.analyze = analyze
        window.amplifier.update()
        assert analyze.call_count == 1
        assert analyze.call_args.args[0].pa_max == other.pa_max

    def test_a_tube_without_a_limit_in_the_catalogue_takes_the_default(
            self, window: MainWindow) -> None:
        one, other = _two_tubes(window)
        _select(window, one)
        bare = dataclasses.replace(
            other, pa_max=None, s=0.0, pig2_max=None, ua_max_limit=None,
            ia_max_limit=None)
        window.amplifier.stage.lamp_of_series = lambda _sid: bare
        _show(window, other.tube_type)
        _analyse(window, OVERLAY_SID)
        assert window.amp_control_panel.pa_max_spin.value() == (
            DEFAULT_PA_MAX_W)
        # (what the card does not say holds nothing: not the tube before)
        asked = window.amp_control_panel.optimizer_constraints()
        assert (asked.pg2_max_w, asked.ua_max_v) == (0.0, 0.0)


class TestATubeOfUnknownType:

    def test_it_keeps_the_limit_of_the_selected_tube_and_says_so(
            self, window: MainWindow) -> None:
        one, _other = _two_tubes(window)
        _select(window, one)
        _show(window, NOT_A_TUBE)
        _analyse(window, OVERLAY_SID)
        assert window.amp_control_panel.pa_max_spin.value() == one.pa_max
        # the series by what the lists call it: its lamp and its name
        listed = window.plot_mgr.series_list()[OVERLAY_SID]
        assert listed.endswith("shown") and listed != "shown"
        assert window.warning_indicator.told["limits"] == [t(
            "warnbar.Limits_unknown_tube", series=listed,
            lamp=one.tube_type)]
        assert not window.warning_indicator.isHidden()

    def test_a_known_tube_says_nothing(self, window: MainWindow) -> None:
        one, other = _two_tubes(window)
        _select(window, one)
        _show(window, NOT_A_TUBE)
        _analyse(window, OVERLAY_SID)
        _show(window, other.tube_type)
        _analyse(window, OVERLAY_SID)
        assert "limits" not in window.warning_indicator.told

    def test_the_current_scan_is_not_an_unknown_tube(
            self, window: MainWindow) -> None:
        one, _other = _two_tubes(window)
        _select(window, one)
        window.plot_mgr.points = _points("", sid=0)
        window.plot_mgr.render_all()
        assert "limits" not in window.warning_indicator.told
