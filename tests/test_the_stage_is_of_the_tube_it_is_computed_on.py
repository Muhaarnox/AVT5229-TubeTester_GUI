"""The stage on the amplifier panel is of the tube it is computed on.

The lamp selector says what the next run is armed for. Choosing a tube there
wrote the point of its card — supply, load, bias — into a stage that was being
computed on the measurement of another one: its THD changed or was gone, and
the report and the schematic went out already so. The card goes to the stage
when there is nothing to compute it on. And what is drawn beside the stage goes
over with it: the limits of the tube, on every plot they stand on. A load the card
has put there leaves with the card: few cards give one, and the 1.6 kOhm of a
GU-29 stood under every tube chosen after it.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock

import pytest
import pyqtgraph as pg
from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QMessageBox

from app.main_window import MainWindow
from lm19.amplifier.constants import CIRCUIT_SE
from lm19.config import LampConfig, find_lamp
from lm19.curve_data import CURVE_PA
from tests._fixtures import make_triode_points

# (each opens the window and walks through a scan or two of it)
pytestmark = [pytest.mark.smoke_ui, pytest.mark.timeout(40)]

# ── module local constants ──
TRIODE, PENTODE, NEXT = "ECC82", "EL84", "ECC83"
# tubes whose cards name the load of their stage
LOADED, LOADED_TOO = "GU-29", "EL86"
# a stage of the triode no card gives
STAGE = {"ub": 230.0, "ra": 22.0, "ug1": -6.5}


def _measured(tube: str, sid: int, ia: float = 1.0) -> List[Dict]:
    return [dict(p, ia=round(p["ia"] * ia, 4), lamp_type=tube, lamp_id=f"L{sid}")
            for p in make_triode_points(n_ug1=10, series_id=sid)]


def _show(window: MainWindow, *tubes: str) -> None:
    """Measurements shown from Compare, numbered from one."""
    numbered = dict(enumerate(tubes, start=1))
    window._on_compare_show_main_plot(
        [p for sid, tube in numbered.items() for p in _measured(tube, sid)],
        {sid: f"of {tube}" for sid, tube in numbered.items()}, {}, {}, {})


def _select(window: MainWindow, tube: str) -> LampConfig:
    index = window.lamp_combo.findText(tube)
    assert index >= 0, tube
    window.lamp_combo.setCurrentIndex(index)
    return find_lamp(window.lamps, tube)


def _point(window: MainWindow) -> Dict[str, float]:
    panel = window.amp_control_panel
    return {"ub": panel.ub_spin.value(), "ra": panel.ra_spin.value(),
            "ug1": panel.ug1_spin.value()}


def _set_the_stage(window: MainWindow) -> None:
    panel = window.amp_control_panel
    with QSignalBlocker(panel):         # (one analysis, of the whole of it)
        panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(CIRCUIT_SE))
        for name, value in STAGE.items():
            getattr(panel, f"{name}_spin").setValue(value)
    panel.settings_changed.emit()
    assert _point(window) == STAGE


def _of_the_card(lamp: LampConfig) -> Dict[str, float]:
    return {"ub": lamp.ua, "ug1": lamp.ug1}


def _bare_point(window: MainWindow) -> Dict[str, float]:
    """The point without the load: not every card gives one."""
    point = _point(window)
    del point["ra"]
    return point


@pytest.fixture
def stage(window: MainWindow) -> MainWindow:
    """A stage of the triode set by hand, with figures."""
    _select(window, TRIODE)
    _show(window, TRIODE)
    _set_the_stage(window)
    assert window.amplifier.result.per_source
    return window


def _figures(window: MainWindow) -> Tuple[float, str]:
    dist = next(iter(window.amplifier.result.per_source.values())).dist
    return dist["thd"], window.amp_control_panel.results_label.text()


class TestATubeChosenForTheNextRun:

    @pytest.mark.parametrize("tube", [PENTODE, NEXT, "6S19P", TRIODE])
    def test_it_leaves_the_stage_and_its_figures(self, stage, tube: str) -> None:
        before, held = _figures(stage), stage.amp_control_panel.params_snapshot()
        _select(stage, NEXT)
        _select(stage, tube)
        stage.amp_control_panel.settings_changed.emit()
        assert _point(stage) == STAGE
        assert stage.amp_control_panel.params_snapshot() == held
        assert _figures(stage) == before

    def test_whichever_of_the_cards(self, stage, monkeypatch) -> None:
        # (every card redraws the plots with its limits: not looked at here)
        for drawing in ("render_2d_only", "render_2d_and_pa"):
            monkeypatch.setattr(stage.plot_mgr, drawing, lambda: None)
        held = stage.amp_control_panel.params_snapshot()
        moved = []
        for index in range(stage.lamp_combo.count()):
            stage.lamp_combo.setCurrentIndex(index)
            if stage.amp_control_panel.params_snapshot() != held:
                moved.append(stage.lamp_combo.currentText())
        assert stage.lamp_combo.count() > 50 and moved == []

    def test_the_run_is_armed_with_its_card_all_the_same(self, stage) -> None:
        lamp = _select(stage, PENTODE)
        assert stage.pa_max_input.value() == lamp.pa_max
        assert stage.ua_stop.value() == lamp.ranges["ua"].max

    def test_the_screen_voltage_offered_stays_that_of_the_stage(self, window) -> None:
        """... where a model asks for one the data do not hold."""
        lamp, armed = (find_lamp(window.lamps, tube) for tube in (PENTODE, "EL34"))
        assert armed.ug2 != lamp.ug2
        _show(window, PENTODE)
        _select(window, armed.tube_type)
        window.amp_control_panel.settings_changed.emit()
        assert window.amplifier.result.params.lamp_ug2_default == lamp.ug2

    def test_without_data_its_card_is_the_stage(self, window) -> None:
        for tube in (PENTODE, NEXT, TRIODE):
            lamp = _select(window, tube)
            assert _bare_point(window) == _of_the_card(lamp)
            assert window.amp_control_panel.pa_max_spin.value() == lamp.pa_max


class TestTheLoadOfACard:

    def test_it_leaves_with_its_card(self, window) -> None:
        stood = _point(window)["ra"]
        loads = {}
        for tube in (LOADED, PENTODE, NEXT, LOADED_TOO, LOADED, TRIODE):
            lamp = _select(window, tube)
            loads[tube] = lamp.ra
            assert _point(window)["ra"] == (lamp.ra or stood), tube
        # (the scene: two cards with a load of their own, the others without)
        assert len({stood, loads[LOADED], loads[LOADED_TOO]}) == 3
        assert not any(loads[tube] for tube in (PENTODE, NEXT, TRIODE))

    def test_a_load_the_user_has_set_stays(self, window) -> None:
        _select(window, LOADED)
        window.amp_control_panel.ra_spin.setValue(STAGE["ra"])
        for tube in (PENTODE, LOADED_TOO, NEXT):
            lamp = _select(window, tube)
            assert _point(window)["ra"] == (lamp.ra or STAGE["ra"]), tube


class TestTheCardThatWaited:

    def test_it_comes_when_the_data_are_gone(self, stage) -> None:
        lamp = _select(stage, PENTODE)
        assert _point(stage) == STAGE
        stage.plot_mgr.clear_all()
        assert _bare_point(stage) == _of_the_card(lamp)
        assert stage.amp_control_panel.pa_max_spin.value() == lamp.pa_max

    def test_a_stage_no_tube_was_chosen_over_stays(self, stage) -> None:
        """Cleared to show it again: the stage is the user's."""
        stage.plot_mgr.clear_all()
        assert _point(stage) == STAGE

    def test_the_tube_of_the_stage_chosen_back_brings_nothing(self, stage) -> None:
        _select(stage, PENTODE)
        _select(stage, TRIODE)
        stage.plot_mgr.clear_all()
        assert _point(stage) == STAGE

    def test_it_comes_again_to_a_stage_that_was_of_another_since(self, window) -> None:
        """The measurement of the triode has made the stage the triode's."""
        lamp = _select(window, PENTODE)
        _show(window, TRIODE)
        _set_the_stage(window)
        _select(window, NEXT)
        _select(window, PENTODE)
        window.plot_mgr.clear_all()
        assert _bare_point(window) == _of_the_card(lamp)

    def test_a_tube_analysed_meanwhile_waits_no_more(self, stage) -> None:
        """The stage is its own by then, as the user has set it."""
        _select(stage, PENTODE)
        _show(stage, PENTODE)
        _set_the_stage(stage)
        stage.plot_mgr.clear_all()
        assert _point(stage) == STAGE

    def test_it_comes_once(self, stage) -> None:
        """What the user sets after it stays."""
        _select(stage, PENTODE)
        stage.plot_mgr.clear_all()
        _set_the_stage(stage)
        stage.plot_mgr.render_all()
        assert _point(stage) == STAGE


def _scan_starts(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    client = MagicMock()
    client.is_open.return_value = True
    window.conn_mgr._client = client
    window.scan_ctrl.start_scan = MagicMock()
    window.preheat_enabled.setChecked(True)
    if window.uh_input.value() <= 0 and window.ih_input.value() <= 0:
        window.uh_input.setValue(6.3)
    monkeypatch.setattr("app.main_window_scan.QMessageBox.question",
                        lambda *_a, **_k: QMessageBox.Yes)
    window._emergency_lock = False
    window._run_scan()
    window.scan_ctrl.start_scan.assert_called_once()


@pytest.fixture
def after_a_scan(window: MainWindow) -> MainWindow:
    """The scan of a triode on the plots, and its stage set by hand."""
    _select(window, TRIODE)
    window.plot_mgr.scan_tube_type = TRIODE
    window.plot_mgr.points = [
        {key: value for key, value in p.items() if not key.startswith("lamp")}
        for p in _measured(TRIODE, 0)]
    window.plot_mgr.refresh_lamp_combos()
    window.plot_mgr.render_all()
    _set_the_stage(window)
    return window


class TestTheScanOfAnotherTube:

    def test_the_stage_takes_its_card_when_it_starts(self, after_a_scan, monkeypatch) -> None:
        window = after_a_scan
        lamp = _select(window, NEXT)
        assert _point(window) == STAGE
        _scan_starts(window, monkeypatch)
        assert _bare_point(window) == _of_the_card(lamp)
        assert window.amp_control_panel.pa_max_spin.value() == lamp.pa_max

    def test_the_same_tube_again_keeps_the_stage(self, after_a_scan, monkeypatch) -> None:
        _scan_starts(after_a_scan, monkeypatch)
        assert _point(after_a_scan) == STAGE

    def test_a_tube_chosen_while_it_runs_waits_for_its_data(self, after_a_scan,
                                                            monkeypatch) -> None:
        """The stage is of the tube being scanned; it has no data yet."""
        window = after_a_scan
        lamp = _select(window, NEXT)
        _scan_starts(window, monkeypatch)
        pentode = _select(window, PENTODE)
        window.amp_control_panel.settings_changed.emit()
        assert _bare_point(window) == _of_the_card(lamp)
        window.scan_ctrl.scan_in_progress = False
        window.plot_mgr.clear_all()
        assert _bare_point(window) == _of_the_card(pentode)


class TestAMeasurementBesideTheScan:
    """A new scan takes the points of the last one off, and a measurement
    shown from Compare is all that is left until it has some of its own."""

    @staticmethod
    def _stand_on(window: MainWindow) -> Tuple[Any, Any]:
        return window.amp_control_panel.selected_series_id(), window.lamp_calc_combo.currentData()

    @staticmethod
    def _points_come(window: MainWindow, tube: str) -> None:
        plots = window.plot_mgr
        plots.points = plots.points + [
            {key: value for key, value in p.items() if not key.startswith("lamp")} for p in _measured(tube, 0)]
        plots.refresh_lamp_combos()
        plots.render_all()

    @pytest.fixture
    def beside(self, after_a_scan: MainWindow, monkeypatch: pytest.MonkeyPatch) -> MainWindow:
        """A pentode shown beside the scan of a triode; the next scan has
        begun."""
        window = after_a_scan
        window.plot_mgr.points = window.plot_mgr.points + _measured(PENTODE, 1)
        window.plot_mgr.series_labels = {1: "shown"}
        window.plot_mgr.refresh_lamp_combos()
        window.plot_mgr.render_all()
        assert self._stand_on(window) == (0, 0)
        _scan_starts(window, monkeypatch)
        assert self._stand_on(window) == (1, 1)
        return window

    def test_the_stage_goes_back_to_the_scan(self, beside: MainWindow) -> None:
        """It stayed on the pentode without a word."""
        self._points_come(beside, TRIODE)
        assert self._stand_on(beside) == (0, 0)
        assert beside.amplifier.result.params.series_id == 0

    def test_not_from_a_measurement_chosen_since(self, beside: MainWindow) -> None:
        """... another one, and that one again."""
        window = beside
        window.plot_mgr.points = window.plot_mgr.points + _measured(NEXT, 2)
        window.plot_mgr.series_labels = {1: "shown", 2: "another"}
        window.plot_mgr.refresh_lamp_combos()
        window.plot_mgr.render_all()
        source = window.amp_control_panel.source_combo
        for sid in (2, 1):
            source.setCurrentIndex(source.findData(sid))
        self._points_come(window, TRIODE)
        assert self._stand_on(window) == (1, 1)

    def test_nor_with_the_plots_cleared_since(self, beside: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        """What is shown on empty plots is what the user looks at."""
        beside.scan_ctrl.scan_in_progress = False
        beside.plot_mgr.clear_all()
        _show(beside, PENTODE)
        self._points_come(beside, TRIODE)
        assert self._stand_on(beside) == (1, 1)


def _hyperbola(plot: pg.PlotWidget) -> List[str]:
    return [item.toPlainText() for item in plot.getPlotItem().items
            if isinstance(item, pg.TextItem) and "Pa_max" in item.toPlainText()]


@pytest.fixture
def two_tubes(window: MainWindow) -> MainWindow:
    """A triode and a pentode shown, a third tube armed, the limits drawn."""
    _select(window, NEXT)
    window.pa_max_cb.setChecked(True)
    _show(window, TRIODE, PENTODE)
    return window


def _names(window: MainWindow, tube: str) -> bool:
    """The hyperbola of the map is that of ``tube``, by its limit and by its name;
    on the 2D plot, where the curves of both are, each has its own."""
    def named(plot: pg.PlotWidget, *tubes: str) -> bool:
        labels = _hyperbola(plot)
        return len(labels) == len(tubes) and all(
            any(label.endswith(one) and f"{find_lamp(window.lamps, one).pa_max:g}W" in label for label in labels)
            for one in tubes)

    renderer = window.plot_renderer
    return named(renderer.maps[CURVE_PA].plot, tube) and named(renderer.plot, TRIODE, PENTODE)


class TestTheLimitsGoWithTheirTube:

    def test_with_the_series_of_calculation(self, two_tubes) -> None:
        """That of the map. (The 2D plot had the hyperbola of that tube alone, over
        the curves of the other one.)"""
        assert _names(two_tubes, TRIODE)
        combo = two_tubes.lamp_calc_combo
        for tube, sid in ((PENTODE, 2), (TRIODE, 1)):
            combo.setCurrentIndex(combo.findData(sid))
            assert _names(two_tubes, tube)

    def test_with_the_source_of_the_stage(self, two_tubes) -> None:
        window = two_tubes
        source = window.amp_control_panel.source_combo
        source.setCurrentIndex(source.findData(2))
        assert window.lamp_calc_combo.currentData() == 2
        assert _names(window, PENTODE)
        lamp = find_lamp(window.lamps, PENTODE)
        asked = window.amp_control_panel.optimizer_constraints()
        assert (asked.pa_max_w, asked.pg2_max_w, asked.ua_max_v) == (
            lamp.pa_max, lamp.pig2_max, lamp.ua_max_limit)
        assert window.amplifier.report.title(window.amplifier.result.params).startswith(PENTODE)

    def test_the_series_of_calculation_does_not_move_the_stage(self, two_tubes) -> None:
        combo = two_tubes.lamp_calc_combo
        combo.setCurrentIndex(combo.findData(2))
        assert two_tubes.amp_control_panel.selected_series_id() == 1

    def test_filling_the_lists_anew_moves_neither(self, two_tubes) -> None:
        combo = two_tubes.lamp_calc_combo
        combo.setCurrentIndex(combo.findData(2))
        two_tubes.plot_mgr.render_all()
        assert combo.currentData() == 2
        assert two_tubes.amp_control_panel.selected_series_id() == 1


class TestAMeasurementOfNobodyKnowsWhat:
    """Its type is in no catalogue: the limits are those of the tube chosen,
    and are said to be."""

    @pytest.fixture
    def unknown(self, window: MainWindow) -> MainWindow:
        _select(window, TRIODE)
        _show(window, "no such tube")
        _set_the_stage(window)
        return window

    def test_the_limits_go_with_the_choice_the_point_does_not(self, unknown) -> None:
        lamp = _select(unknown, PENTODE)
        assert _point(unknown) == STAGE
        assert unknown.amp_control_panel.pa_max_spin.value() == lamp.pa_max
        # (and the figures are judged by them at once)
        assert unknown.amplifier.result.params.pa_max == lamp.pa_max

    def test_the_card_comes_with_the_data_gone(self, unknown) -> None:
        lamp = _select(unknown, PENTODE)
        unknown.plot_mgr.clear_all()
        assert _bare_point(unknown) == _of_the_card(lamp)
