"""A curve is called by the grid voltage it was taken at, as the user set it.

A tester holds the grid a few hundredths of a volt below its setting, and the
plots told the setting by the readings: whole volts, halves, quarters. A scan of
an EL84 over the range the window offers for it, by a volt from -12.3 V, was
labelled -12.25, -11.25 ...: voltages nobody had set. The run knows what it set.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set
from unittest.mock import MagicMock

import pyqtgraph as pg
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog

from app.compare_report import compared_measurement, overlay_members
from app.curve_marker import CurveMarker
from app.exports import pictures
from app.working_line import WorkingLineController
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier import KEY_GRID_CATHODE, ResistiveLoadLine, diagnosis_figures, reason_on_curves
from lm19.amplifier.constants import DIST_ERR_BIAS_OUTSIDE, HD_METHOD_5POINT
from lm19.curve_data import CURVE_PA, CURVE_UG1, FIELDS_2D, FIELDS_COMPARE, CurveData
from lm19.constants import SOURCE_MEASUREMENTS, TOPOLOGY_PENTODE
from lm19.label_formats import as_set
from lm19.plotting.grids import (
    GridSteps, called_by_its_setting, grid_level_names, grid_nominals, grid_steps_of, screens_of,
)
from lm19.plotting.grouping import build_curves_2d
from lm19.scan.events import SCAN_EVENT_CURVE_DONE
from tests._plots import asked_labels, lines_of, texts_on
from tests._sim_rig import wait_for
from tests._tubes_to_match import anode_current, compare_tab, measurement

# ── module local constants ──
TUBE = "EL84"
FIRST_V, STEP_V = -12.3, 1.0
SETTINGS_V = tuple(round(FIRST_V + turn * STEP_V, 2) for turn in range(11))
ANODES_V = tuple(range(50, 301, 50))
SCREEN_V = 250.0
RUN = GridSteps(FIRST_V, STEP_V)


def _as_read(ug1: float, turn: int) -> float:
    """What the tester reads for a setting: 0.03 to 0.08 V deeper, by the level
    and by the reading."""
    return round(ug1 - 0.03 - 0.01 * (round(abs(ug1)) % 5) - 0.01 * (turn % 2), 2)


def _scan(settings: Sequence[float] = SETTINGS_V, strength: float = 1.0) -> List[Dict]:
    """What a scan of an EL84 leaves, a curve after another."""
    return [{"ua": float(ua), "ug1": _as_read(ug1, turn), "ug2": SCREEN_V, "ig2": 5.0,
             "uh": 6.3, "ih": 0.76, "ia": anode_current(ua, ug1, SCREEN_V, strength)}
            for ug1 in settings for turn, ua in enumerate(ANODES_V)]


def _record(first: Any = FIRST_V, step: Any = STEP_V) -> Dict:
    return {"scan": {"ug2_mode": TOPOLOGY_PENTODE,
                     "ug1": {"start": first, "stop": SETTINGS_V[-1], "step": step}}}


def _stored(lamp: str, strength: float = 1.0) -> Dict:
    """A row of Compare with the settings of its run in the record."""
    entry = measurement(lamp, _scan(strength=strength))
    entry["data"]["scan"].update(_record()["scan"])
    return entry


def _named(texts: Sequence[str]) -> Set[float]:
    """The grid voltages labels name: a number at the head of each, and the
    screen voltage after it on the first of a level."""
    return {float(text.split("V")[0].split()[0].replace("\N{MINUS SIGN}", "-")) for text in texts}


def _of_the_marker(curves: Sequence[CurveData]) -> Set[float]:
    return {float(curve.extra[CURVE_UG1][0]) for curve in curves}


class TestWhatARunSetTheGridTo:

    def test_is_in_its_record(self) -> None:
        assert grid_steps_of(_record()) == RUN
        # (a range may be written from its end)
        assert grid_steps_of(_record(-2.3, -1.0)) == GridSteps(-2.3, STEP_V)

    @pytest.mark.parametrize("record", [
        None, {}, {"scan": {}}, {"scan": {"ug1": None}}, {"scan": {"ug1": "-12.3"}},
        _record(step=0), _record(first=None), _record(step="a volt")],
        ids=["none", "empty", "no grid", "a null", "a text", "kept by hand", "no start", "words"])
    def test_or_is_not_known(self, record: Optional[Dict]) -> None:
        assert grid_steps_of(record) is None


class TestTheNameOfALevel:

    @pytest.mark.parametrize("first, step", [
        (-12.3, 1.0), (-8.2, 0.5), (-2.1, 0.2), (-1.85, 0.5), (-3.0, 1.0), (-3.0, 0.1)])
    def test_is_the_setting_of_the_run(self, first: float, step: float) -> None:
        """(By a tenth of a volt a level reads as near to the setting of the next
        one as to its own.)"""
        settings = [round(first + turn * step, 2) for turn in range(4)]
        points = _scan(settings)
        names = grid_level_names(points, grid_nominals(points), GridSteps(first, step))
        assert sorted(names.values()) == pytest.approx(settings)

    def test_a_grid_that_stood_elsewhere_is_called_by_its_readings(self) -> None:
        """Three tenths of a volt off: that is no reading of the setting."""
        points = [dict(p, ug1=round(p["ug1"] - 0.3, 2)) for p in _scan()]
        names = grid_level_names(points, grid_nominals(points), RUN)
        assert not set(names.values()) & set(SETTINGS_V)
        for level, name in names.items():
            assert name == pytest.approx(level, abs=0.1)

    def test_two_levels_are_not_called_by_one_setting(self) -> None:
        """Points of two runs in one file, the second by a tenth of a volt."""
        points = [{"ua": 100.0, "ug1": ug1, "ia": 5.0} for ug1 in (-3.1, -3.0, -2.9)]
        names = grid_level_names(points, [-3.1, -3.0, -2.9], GridSteps(-3.0, 1.0))
        assert sorted(names.values()) == pytest.approx([-3.1, -3.0, -2.9])


class TestTheFrameOfTheMarker:

    @staticmethod
    def _said(curves: Sequence[CurveData], fields: Dict) -> str:
        plot = pg.PlotWidget()
        marker = CurveMarker(plot, fields=fields)
        marker.set_curves(curves)
        curve = curves[0]
        return " ".join(marker._said_of(float(curve.x[1]), float(curve.y[1]), curve))

    @pytest.mark.parametrize("fields", [FIELDS_2D, FIELDS_COMPARE], ids=["the 2D plot", "Compare"])
    def test_calls_a_level_as_its_curve_is_called(self, qapp: QApplication, fields: Dict) -> None:
        """At the end of the curve "-1.25", and "Ug1: -1.2" in the frame."""
        points = _scan((-1.75, -1.25, -0.75))
        curves = build_curves_2d(points, grid_steps={0: GridSteps(-1.75, 0.5)})
        for curve, name in zip(curves, ("-1.75", "-1.25", "-0.75")):
            assert f"Ug1: {name} V".replace("-", "\N{MINUS SIGN}") in self._said([curve], fields)
        assert "Ug2: 250 V" in self._said(curves, fields)

    def test_says_no_screen_voltage_of_a_tube_without_one(self, qapp: QApplication) -> None:
        points = [{**{name: value for name, value in p.items() if name != "ig2"}, "ug2": 0.4} for p in _scan((-4.0, -2.0))]
        assert "Ug2" not in self._said(build_curves_2d(points, track_sids={0}), FIELDS_2D)


class TestTheCurrentScan:

    @pytest.fixture
    def running(self, window: Any) -> Any:
        """A scan started by its button, without an instrument."""
        window.lamp_combo.setCurrentIndex(window.lamp_combo.findText(TUBE))
        for name, value in (("ug1_start", FIRST_V), ("ug1_stop", SETTINGS_V[-1]), ("ug1_step", STEP_V)):
            getattr(window, name).setValue(value)
        client = MagicMock()
        client.is_open.return_value = True
        client.stats.return_value = (0, 0, 0.0)
        window.conn_mgr._client = client
        window.preheat_enabled.setChecked(True)
        window.scan_ctrl.start_scan = MagicMock()
        window._run_scan()
        assert window.scan_ctrl.start_scan.call_count == 1
        return window

    @staticmethod
    def _measure(window: Any, settings: Sequence[float]) -> None:
        for ug1 in settings:
            for point in _scan([ug1]):
                window._on_point(point)
            window._on_point({"event": SCAN_EVENT_CURVE_DONE, "ug1": ug1, "ug2": SCREEN_V})

    def test_is_called_by_its_settings_as_it_goes(self, running: Any) -> None:
        self._measure(running, SETTINGS_V[:4])
        plots = running.plot_renderer
        on_the_plot = [label.textItem.toPlainText() for label in texts_on(plots.plot)]
        assert _named(on_the_plot) == set(SETTINGS_V[:4])
        assert _of_the_marker(plots.on_2d.curves) == set(SETTINGS_V[:4])

    def test_so_is_a_crossing_of_the_stage_on_it(self, running: Any) -> None:
        self._measure(running, SETTINGS_V[:6])
        running.load_line_cb.setChecked(True)
        line = running.amplifier.working_line
        wait_for(lambda: len(line._crossing_labels) > 2)
        assert {label.toPlainText() for label in line._crossing_labels} <= {
            f"\N{MINUS SIGN}{-ug1:g}V" for ug1 in SETTINGS_V[:6]}

    def test_and_when_it_is_over(self, running: Any) -> None:
        """Whole, after the plots were cleared under it."""
        running.plot_mgr.clear_all()
        assert running.plot_mgr.scan_grid_steps is None
        running.scan_in_progress = False
        running._stamp_the_finished_scan(running.run_labels.record, running._scan_run_ctx)
        assert running.plot_mgr.series.scan_screens == screens_of(running.run_labels.record) is not None
        running.plot_mgr.points = [dict(p, series_id=0) for p in _scan()]
        running.curves_y_combo.setCurrentText(CURVE_PA)
        running.plot_mgr.invalidate_cache()
        running.plot_mgr.render_all()
        self._is_called_by_its_settings(running)

    @staticmethod
    def _is_called_by_its_settings(window: Any) -> None:
        plots = window.plot_renderer
        for plot in (plots.plot, plots.curves_plot):
            named = _named([label.text for label in asked_labels(plot)])
            assert named and named <= set(SETTINGS_V)
        # (over the Curves plot the marker reads what the tester has read)
        assert _of_the_marker(plots.on_2d.curves) == set(SETTINGS_V)

    def test_a_measurement_shown_beside_it_by_its_own(self, window: Any) -> None:
        window._on_compare_show_main_plot(
            [dict(p, series_id=1, lamp_type=TUBE, lamp_id="L1") for p in _scan()],
            {1: "L1"}, {}, {1: False}, {1: _record()})
        window.curves_y_combo.setCurrentText(CURVE_PA)
        self._is_called_by_its_settings(window)


class TestTheWorkingLine:

    def test_a_crossing_is_called_as_the_curve_it_is_on(self, window: Any) -> None:
        """On the curve "-8" stood "-8.1V", on "-4" "-4.1V"."""
        settings = [float(ug1) for ug1 in range(-12, -1)]
        window._on_compare_show_main_plot(
            [dict(p, series_id=1, lamp_type=TUBE, lamp_id="L1") for p in _scan(settings)],
            {1: "L1"}, {}, {1: False}, {1: _record(settings[0], 1.0)})
        window.load_line_cb.setChecked(True)
        line = window.amplifier.working_line
        wait_for(lambda: len(line._crossing_labels) > 3)
        curves = {f"\N{MINUS SIGN}{-ug1:g}V" for ug1 in settings}
        assert {label.toPlainText() for label in line._crossing_labels} <= curves
        # ... and with another tube chosen for the next run, which draws nothing anew
        window.lamp_combo.setCurrentText("ECC83")
        first = line._crossing_labels[0]
        window.amp_control_panel.ug1_spin.stepUp()
        wait_for(lambda: bool(line._crossing_labels) and line._crossing_labels[0] is not first)
        assert {label.toPlainText() for label in line._crossing_labels} <= curves
        # ... and with its curves out of the plot, which was drawn without them
        window.lamp_display_combo.set_all_checked(False)
        window.plot_mgr.render_line_plots()
        first = line._crossing_labels[0]
        window.amp_control_panel.ug1_spin.stepUp()
        wait_for(lambda: bool(line._crossing_labels) and line._crossing_labels[0] is not first)
        assert not lines_of(window.plot_renderer, window.plot_renderer.plot).curves
        assert [window.plot_renderer.name_on_2d(1, volts) for volts in (-8.06, -8.5)] == [-8.0, None]
        assert {label.toPlainText() for label in line._crossing_labels} <= curves

    @pytest.mark.parametrize("point, curve, text", [
        ({"ug1": -8.06}, -8.0, "\N{MINUS SIGN}8V"), ({"ug1": -6.31}, -6.25, "\N{MINUS SIGN}6.25V"),
        ({"ug1": 4.62, KEY_GRID_CATHODE: -3.04}, -3.0, "4.6V\ngk \N{MINUS SIGN}3V"),
        ({"ug1": -8.06, KEY_GRID_CATHODE: -8.06}, None, "-8.1V")])
    def test_the_drive_of_a_stage_whose_cathode_moves_is_no_curve(
            self, point: Dict, curve: Optional[float], text: str) -> None:
        assert WorkingLineController._marker_text(point, curve) == text


def test_the_levels_a_reason_names_are_called_as_they_were_set() -> None:
    """"The line crosses -12.1 ... -8.1 V" beside the curves -12 ... -8. (A drive
    that is no level stays what it is.)"""
    points = _scan([-12.0, -11.0, -10.0, -9.0, -8.0])
    crossed = [{"ug1": ug1} for ug1 in (-12.06, -10.03, -8.07)]
    said = diagnosis_figures(DIST_ERR_BIAS_OUTSIDE, crossed, -7.3, measured=points)
    assert said == {"lo": -12.0, "hi": -8.0, "bias": -7.3}
    assert called_by_its_setting(points)(33.3) == 33.3 and called_by_its_setting([])(-8.06) == -8.06


def test_the_record_of_the_run_comes_before_its_readings(window, monkeypatch) -> None:
    """"-10.4" in the reason beside a curve that is "-10.3": in the panel, in the
    sweep of the loads."""
    points = [dict(p, series_id=0) for p in _scan()]
    assert called_by_its_setting(points)(-8.37) not in SETTINGS_V       # (the readings alone do not tell)
    plots, panel = window.plot_mgr, window.amp_control_panel
    plots.points, plots.scan_grid_steps = points, RUN
    plots.refresh_ug2_combos(points)
    plots.refresh_lamp_combos()
    for field, value in ((panel.ub_spin, 300.0), (panel.ra_spin, 5.0), (panel.ug1_spin, -1.0)):
        field.setValue(value)
    plots.render_all()
    source = window.amplifier.result.per_source[SOURCE_MEASUREMENTS]
    named = source.dist_error_params
    assert source.dist_error == DIST_ERR_BIAS_OUTSIDE and {named["lo"], named["hi"]} <= set(SETTINGS_V)
    told: List[str] = []
    monkeypatch.setattr("app.ra_sweep_dialog.QMessageBox.warning", lambda _parent, _title, text: told.append(text))
    window.amplifier.show_load_sweep()
    assert len(told) == 1 and as_set(named["hi"]) in told[0]


def test_nor_are_they_the_drive_of_a_follower() -> None:
    """"-2 V is outside the grid levels the load line crosses, -176.1 ... -118.5"
    over a scan from -5 to 0 V: that is how far the cathode takes the drive."""
    levels = [-5.0, -4.5, -4.0, -3.5]
    crossed = [{"ug1": 48.0 * level + 60.0, "ugk": level - 0.05} for level in levels]
    said = diagnosis_figures(DIST_ERR_BIAS_OUTSIDE, crossed, -2.0, measured=_scan(levels))
    assert said == {"lo": -5.0, "hi": -3.5, "bias": -2.0}


def test_so_does_the_sweep_of_the_loads() -> None:
    """... where it has nothing to draw: its reason is found on the points."""
    settings = [-12.0, -11.0, -10.0, -9.0, -8.0]
    code, named = reason_on_curves(_scan(settings), ResistiveLoadLine(300.0, 5.0), -7.3, ug2_filter=SCREEN_V)
    assert code == DIST_ERR_BIAS_OUTSIDE and named["hi"] == -8.0 and named["lo"] in settings


def test_the_analysis_names_them_so() -> None:
    settings = [-12.0, -11.0, -10.0, -9.0, -8.0]
    engine = AmplifierEngine()
    engine.set_data([dict(p, series_id=0) for p in _scan(settings)], series_labels={}, srk=None, is_triode=False)
    source = engine.analyze(AmpParams(
        ub=300.0, ra=5.0, ug1_bias=-7.3, ug2_filter=SCREEN_V, series_id=0, hd_method=HD_METHOD_5POINT,
        sources=[SOURCE_MEASUREMENTS])).per_source[SOURCE_MEASUREMENTS]
    assert source.dist_error == DIST_ERR_BIAS_OUTSIDE
    named = source.dist_error_params
    assert named["hi"] == -8.0 and named["lo"] in settings and named["lo"] < named["hi"]


class TestTheDocumentsOfCompare:
    """Each draws its curves for itself: beside "-12.3 ... -2.3 V, by 1 V" their
    pictures said -12.25, -11.25."""

    @pytest.fixture
    def called(self, monkeypatch: pytest.MonkeyPatch) -> List[Set[float]]:
        """What the curves of each picture are called."""
        names: List[Set[float]] = []
        was = pictures._label_the_ends
        monkeypatch.setattr(pictures, "_label_the_ends", lambda widget, asks, *how: (
            names.append(_named([ask.text for ask in asks])), was(widget, asks, *how))[1])
        return names

    def test_the_curves_of_one(self, called: List[Set[float]]) -> None:
        entry = _stored("L1")
        compare_tab([entry]).exports._curves_pictured(entry, entry["points"], TOPOLOGY_PENTODE)
        assert called == [set(SETTINGS_V)]

    def test_those_of_several_on_one_plot(self, called: List[Set[float]]) -> None:
        members = overlay_members([compared_measurement(_stored(lamp), None, TOPOLOGY_PENTODE)
                                   for lamp in ("L1", "L2")])
        pictures.render_group_overlay_pixmap(members)
        assert called == [set(SETTINGS_V)]


class TestCompare:

    def test_the_plot_and_its_marker(self) -> None:
        tab = compare_tab([_stored("L1")])
        tab.table.item(0, 0).setCheckState(Qt.CheckState.Checked)
        assert _named([label.text for label in asked_labels(tab.curves.plot)]) == set(SETTINGS_V)
        assert _of_the_marker(tab.curves.marker._curves) == set(SETTINGS_V)

    def test_the_difference_of_two(self, monkeypatch: pytest.MonkeyPatch) -> None:
        opened: List[QDialog] = []
        monkeypatch.setattr(QDialog, "exec", lambda dialog: opened.append(dialog) or 0)
        tab = compare_tab([_stored("L1"), _stored("L2", strength=0.9)])
        for row in (0, 1):
            tab.table.item(row, 0).setCheckState(Qt.CheckState.Checked)
        tab._show_matching()
        plots = opened[0].findChildren(pg.PlotWidget)
        assert len(plots) == 2
        for plot in plots:
            named = _named([label.text for label in asked_labels(plot)])
            assert len(named) > 5 and named <= set(SETTINGS_V)
