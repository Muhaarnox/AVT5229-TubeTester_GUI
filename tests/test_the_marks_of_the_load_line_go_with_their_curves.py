"""The marks of the load line on the 2D plot name the curves they stand on.

"-9V" stands where the line meets the curve taken at -9 V - at the screen voltage
the stage is computed at. With that level hidden and another left in sight the
marks stayed where they were, and named curves that go elsewhere. A mark is asked
here of the curves in sight: is there one of its name under it. The curves are
those the stage was computed on: of a model fitted to a lamp its own, and of a
lamp whose screen stood a few volts off those of its own level.
"""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtWidgets import QDialog
from pytestqt.qtbot import QtBot

from app import model_dialog
from app.main_window import MainWindow
from app.plotting.line_plot import SeriesShown
from app.working_line import WorkingLineController
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier.constants import CIRCUIT_PP
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS, UG2_CLUSTER_THR
from lm19.label_formats import MINUS_SIGN
from lm19.tube_model_base import ScanGrid
from lm19.tube_sim import load_model, quick_pentode, quick_triode
from tests._plots import line_renderer, texts_on
from tests._real_data import EL84_SOVTEK_L1_PENT, EL84_SOVTEK_L2_PENT, real_points

# ── module local constants ──
ONE, OTHER = 1, 2
RECORDS = {ONE: EL84_SOVTEK_L1_PENT, OTHER: EL84_SOVTEK_L2_PENT}
# So near to a curve a mark stands on it: a tester reads the grid a few hundredths
# of a volt off what it was set to, and a model is taken at what it read.
ON_A_CURVE = 0.04
_NAME = re.compile(rf"^([{MINUS_SIGN}-]?[\d.]+)V$")


def _marks(plot: pg.PlotWidget) -> List[Tuple[float, float, float]]:
    """The marks in sight: the grid voltage each names, its place."""
    (crossings,) = [item for item in plot.getPlotItem().listDataItems() if item.opts["symbol"] == "d"]
    uas, ias = crossings.getData()
    if not crossings.isVisible() or uas is None:
        assert not [label for label in texts_on(plot) if label.isVisible() and _NAME.match(label.toPlainText())]
        return []
    names = {(round(label.pos().x(), 3), round(label.pos().y(), 3)): float(
        _NAME.match(label.toPlainText()).group(1).replace(MINUS_SIGN, "-"))
        for label in texts_on(plot) if label.isVisible() and _NAME.match(label.toPlainText())}
    return [(names[place], *place) for ua, ia in zip(uas.tolist(), ias.tolist())
            if (place := (round(ua, 3), round(ia, 3))) in names]


def _stands_on_a_curve_in_sight(window: MainWindow, name: float, ua: float, ia: float) -> bool:
    levels = window.ug2_display_combo.checked_values()
    for sid in window.lamp_display_combo.checked_values():
        for level in levels:
            curve = sorted((p["ua"], p["ia"]) for p in window.plot_mgr.points
                           if p["series_id"] == sid and abs(p["ug2"] - level) <= UG2_CLUSTER_THR
                           and abs(p["ug1"] - name) < 0.3)
            if curve and curve[0][0] <= ua <= curve[-1][0] \
                    and np.interp(ua, *zip(*curve)) == pytest.approx(ia, rel=ON_A_CURVE):
                return True
    return False


def _show(window: MainWindow, qtbot: QtBot, screens_apart: float = 0.0) -> MainWindow:
    """Two lamps on the plots and the load line of the first over them; the screen
    of the other stood so many volts lower."""
    points = [dict(p, series_id=sid, lamp_type="EL84", lamp_id=f"L{sid}",
                   ug2=p["ug2"] - screens_apart * (sid == OTHER))
              for sid, name in RECORDS.items() for p in real_points(name) if p["ug2"] > 180.0]
    window.lamp_combo.setCurrentText("EL84")
    window._on_compare_show_main_plot(points, {ONE: "one", OTHER: "other"}, {}, {ONE: False, OTHER: False})
    window.load_line_cb.setChecked(True)
    qtbot.waitUntil(lambda: len(_marks(window.plot)) > 2, timeout=5000)
    return window


@pytest.fixture
def line(window: MainWindow, qtbot: QtBot) -> MainWindow:
    return _show(window, qtbot)


def _all_stand(window: MainWindow) -> bool:
    marks = _marks(window.plot)
    return len(marks) > 2 and all(_stands_on_a_curve_in_sight(window, *mark) for mark in marks)


def _leave(window: MainWindow, *levels: float) -> None:
    window.ug2_display_combo.set_checked_values(list(levels), tol=UG2_CLUSTER_THR)
    window.ug2_display_combo.selectionChanged.emit()


def _leave_the_lamps(window: MainWindow, *sids: int) -> None:
    window.lamp_display_combo.set_checked_values(list(sids))
    window.lamp_display_combo.selectionChanged.emit()


def _the_line(window: MainWindow) -> Optional[np.ndarray]:
    (item,) = [item for item in window.plot.getPlotItem().listDataItems() if item.opts["pen"] is not None
               and pg.mkPen(item.opts["pen"]).style() == pg.QtCore.Qt.PenStyle.DashDotLine]
    return item.getData()[0] if item.isVisible() else None


@pytest.mark.smoke_ui
class TestInTheWindow:

    def test_each_mark_stands_on_the_curve_it_names(self, line: MainWindow) -> None:
        for mark in _marks(line.plot):
            assert _stands_on_a_curve_in_sight(line, *mark), mark

    def test_with_their_level_hidden_they_are_gone_and_the_line_is_not(self, line: MainWindow) -> None:
        level = line.ug2_calc_combo.currentData()
        others = [v for v in line.ug2_display_combo.all_values() if abs(v - level) > UG2_CLUSTER_THR]
        before = _marks(line.plot)
        _leave(line, *others)
        assert _marks(line.plot) == [] and len(_the_line(line)) >= 2
        # ... and stay so when the plot is drawn anew, or another view is taken
        line.plot_mgr.render_all()
        line.plot.setXRange(50.0, 200.0)
        assert _marks(line.plot) == [] and len(_the_line(line)) >= 2
        line.plot_renderer.apply_ua_axis(0.0, 300.0)
        _leave(line, level)
        assert _marks(line.plot) == before

    def test_with_their_lamp_hidden_they_are_gone(self, line: MainWindow) -> None:
        """The other lamp has curves of the same names at the same level, and
        they go elsewhere."""
        assert line.working_line.view is not None
        _leave_the_lamps(line, OTHER)
        assert _marks(line.plot) == []
        _leave_the_lamps(line, ONE)
        assert _all_stand(line)

    def test_a_stage_computed_at_the_level_in_sight_has_its_marks(self, line: MainWindow, qtbot: QtBot) -> None:
        level = min(line.ug2_display_combo.all_values())
        assert abs(level - line.ug2_calc_combo.currentData()) > 30.0
        _leave(line, level)
        assert _marks(line.plot) == []
        line.ug2_calc_combo.setCurrentIndex(line.ug2_calc_combo.findData(
            min((line.ug2_calc_combo.itemData(n) for n in range(line.ug2_calc_combo.count())),
                key=lambda volts: abs(volts - level))))
        qtbot.waitUntil(lambda: _all_stand(line), timeout=5000)

    def test_those_of_a_model_go_with_the_curves_of_the_model(
            self, line: MainWindow, qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> None:
        """The stage is computed on it, and its curves run beside the measured
        ones: on those the marks would stand beside the curves they name."""
        model = load_model("EL84")

        class _Dialog:
            """The window of the fits, with a model ready."""

            def __init__(self, *_args: object, **_asked: object) -> None:
                pass

            def exec(self) -> QDialog.DialogCode:
                return QDialog.DialogCode.Accepted

            def results_multi(self) -> List[Tuple[object, ScanGrid, str]]:
                return [(model, ScanGrid((0.0, 300.0, 10.0), (-12.0, 0.0, 1.0), (200.0, 250.0, 50.0)), "a model")]

        monkeypatch.setattr(model_dialog, "ModelDialog", _Dialog)
        line._show_model_dialog()
        (of_the_model,) = line.plot_mgr.series_models
        sources = line.amp_control_panel.data_source_combo
        of_curves, *fitted = [sources.itemData(row) for row in range(sources.count())]
        assert of_curves == SOURCE_MEASUREMENTS and fitted
        for computed_on, stands_on, beside in ((fitted, of_the_model, ONE), ([of_curves], ONE, of_the_model)):
            sources.set_checked_values(computed_on)
            sources.selectionChanged.emit()
            _leave_the_lamps(line, stands_on)
            qtbot.waitUntil(lambda: _all_stand(line), timeout=5000)
            _leave_the_lamps(line, beside)
            assert _marks(line.plot) == []

    def test_those_of_a_level_beside_the_one_asked_for_go_with_it(self, window: MainWindow, qtbot: QtBot) -> None:
        """The stage is asked for at 249 V, and its lamp was taken at 245: the
        list has both, and the marks stand on the curves at 245."""
        _show(window, qtbot, screens_apart=4.0)
        panel = window.amp_control_panel
        panel.source_combo.setCurrentIndex(panel.source_combo.findData(OTHER))
        window.ug2_calc_combo.setCurrentIndex(window.ug2_calc_combo.count() - 1)
        at_245, at_249 = sorted(window.ug2_display_combo.all_values())[-2:]
        assert at_249 - at_245 == pytest.approx(4.0, abs=0.5) and panel.selected_series_id() == OTHER
        _leave(window, at_245)
        qtbot.waitUntil(lambda: _all_stand(window), timeout=5000)
        _leave(window, at_249)
        assert _marks(window.plot) == []


class TestWhoseCurvesTheyAre:

    def test_of_the_series_a_stage_may_stand_on_the_first_with_curves_there_is_asked(self) -> None:
        """A model is computed at levels of its own, and between them the lamp it
        is fitted to has the only curves."""
        a_model = 9
        model, _points = quick_pentode("EL84")
        grid = ScanGrid((0.0, 300.0, 50.0), (-12.0, 0.0, 4.0), (200.0, 250.0, 50.0))
        points = [*(dict(p, series_id=ONE) for p in real_points(EL84_SOVTEK_L1_PENT)),
                  *(dict(p, series_id=a_model) for p in model.generate_scan(grid))]
        renderer = line_renderer()
        renderer.render_plot_2d(points, SeriesShown(ids=(ONE, a_model), models={a_model}),
                                models={a_model: model}, grids={a_model: grid})
        for level, stands_on in ((200.0, a_model), (225.0, ONE), (250.0, a_model)):
            for left in (ONE, a_model):
                renderer.set_sid_visibility({left})
                assert renderer.keeps_curves((a_model, ONE), level) is (left == stands_on), (level, left)
        # one hidden with its level is hidden, though its lamp is in sight
        renderer.set_ug2_visibility([225.0], UG2_CLUSTER_THR)
        assert not renderer.keeps_curves((a_model, ONE), 250.0)

    def test_the_line_of_a_model_meets_its_curves_and_after_them_those_of_its_lamp(self) -> None:
        a_model = 9
        model, points = quick_pentode("EL84")
        engine = AmplifierEngine()
        engine.set_data([dict(p, series_id=sid) for sid in (ONE, a_model) for p in points], series_labels={}, srk=None,
                        is_triode=False, series_models={a_model: model}, series_model_parents={a_model: ONE})
        stage = AmpParams(ub=250.0, ra=5.0, ug1_bias=-7.0, half_swing=3.0, ug2_filter=250.0, series_id=ONE)
        for sources, series_id, met in (([MODEL_TYPE_KOREN], ONE, (a_model, ONE)), ([SOURCE_MEASUREMENTS], ONE, (ONE,)),
                                        ([SOURCE_MEASUREMENTS], a_model, (a_model,))):
            assert engine.series_crossed(replace(stage, sources=sources, series_id=series_id)) == met

    def test_those_of_a_triode_have_no_level_and_are_the_first_all_the_same(self) -> None:
        a_model = 9
        model, points = quick_triode("12AU7")
        renderer = line_renderer()
        renderer.render_plot_2d(
            [dict(p, series_id=sid) for sid in (ONE, a_model) for p in points],
            SeriesShown(ids=(ONE, a_model), models={a_model}, following={ONE, a_model}), models={a_model: model})
        for left in (ONE, a_model):
            renderer.set_sid_visibility({left})
            assert renderer.keeps_curves((a_model, ONE), None) is (left == a_model)
            assert renderer.keeps_curves((ONE,), None) is (left == ONE)
            # (a model that is not on the plot has no curves to stand on)
            assert renderer.keeps_curves((OTHER, ONE), None) is (left == ONE)

    @staticmethod
    def _shown(params: AmpParams, qtbot: QtBot, in_sight: bool) -> Tuple[WorkingLineController, List[Tuple]]:
        model, points = quick_pentode("EL84")
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None, is_triode=False, series_models={0: model})
        plot = pg.PlotWidget()
        qtbot.addWidget(plot)
        asked: List[Tuple] = []

        def of(series: Sequence[int], level: Optional[float]) -> bool:
            asked.append((tuple(series), level))
            return in_sight

        controller = WorkingLineController(plot, engine, lambda: params, in_sight=of)
        controller.set_visible(True)
        qtbot.waitUntil(lambda: controller.view is not None, timeout=5000)
        assert controller.view.intersections
        return controller, asked

    @pytest.mark.parametrize("in_sight", [True, False])
    def test_the_lists_are_asked_of_the_series_and_the_level_of_the_stage(self, qtbot: QtBot, in_sight: bool) -> None:
        params = AmpParams(ub=250.0, ra=5.0, ug1_bias=-7.0, half_swing=3.0, ug2_filter=250.0, series_id=None)
        controller, asked = self._shown(params, qtbot, in_sight)
        assert set(asked) == {((0,), 250.0)}
        assert controller._isect_item.isVisible() is in_sight

    def test_a_stage_with_curves_of_its_own_keeps_its_marks(self, qtbot: QtBot) -> None:
        """The screen of a pair on the windings goes with its anode: the marks
        stand on the dashed curves drawn with the line, not on measured ones."""
        params: Dict[str, object] = dict(ub=300.0, ug1_bias=-7.0, half_swing=3.0, circuit=CIRCUIT_PP, pp_raa=8.0,
                                         ug2_filter=250.0, series_id=0)
        controller, _asked = self._shown(AmpParams(**params, ul_tap=0.35), qtbot, in_sight=False)
        assert controller.view.model_family and controller._isect_item.isVisible()
        controller, _asked = self._shown(AmpParams(**params), qtbot, in_sight=False)
        assert not controller.view.model_family and not controller._isect_item.isVisible()
