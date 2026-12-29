"""The fields and the buttons of the optimizer say what a run takes of them.

The supplies it tries were filled in from the limit of the card alone: of a
6S19P, which works at 90 V, from 130 V on, and every point of the run was over
its Pa max — with the advice to change the supply of the stage, which the run
does not look at. The range of the screen took values and changed nothing of a
run on measured curves; the button of the Pareto plot stayed pressed over a plot
of something else; a click on a load plot with nothing on it set the load.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Callable, Dict, List, Tuple

import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication

from app.amp_control_panel import AmpControlPanel
from app.main_window import MainWindow
from app.optimize_worker import OptimizeWorker
from i18n_setup import t
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    OPT_TARGET_MAX_POUT,
    TAP_SWEEP_OFF,
    TAP_SWEEP_PRESETS,
)
from lm19.config import find_lamp, load_lamps
from lm19.constants import MODEL_TYPE_KOREN
from lm19.optimizer import (
    OptimizerConstraints,
    OptimizerResult,
    OptPoint,
    optimize_measurements,
    optimize_model,
)
from lm19.tube_sim import ScanGrid, load_model
from tests._main_window import lines_drawn

# (a window, and a run of the optimizer in some)
pytestmark = pytest.mark.timeout(60)

SCREENS = (150.0, 200.0, 250.0)


@pytest.fixture
def panel(qapp: QApplication) -> AmpControlPanel:
    return AmpControlPanel()


def _show(window: MainWindow, points: List[Dict]) -> AmpControlPanel:
    """The points on the plots and in the analysis, as a scan leaves them."""
    panel = window.amp_control_panel
    panel.hd_method_combo.setCurrentIndex(
        panel.hd_method_combo.findData(HD_METHOD_5POINT))
    plots = window.plot_mgr
    plots.points = [{**p, "series_id": 0} for p in points]
    plots.refresh_lamp_combos()
    plots.refresh_ug2_combos(plots.points)
    plots.invalidate_cache()
    plots.render_all()
    return panel


def _choose(combo: object, data: object) -> None:
    combo.setCurrentIndex(combo.findData(data))


def _pentode() -> List[Dict]:
    return load_model("EL84").generate_scan(ScanGrid(
        ua=(20, 300, 20), ug1=(-14, -2, 2), ug2=(150, 250, 50), uh=6.3, ih=0.76))


def _tied() -> List[Dict]:
    """The same tube with its screen on the anode."""
    return load_model("EL84").generate_scan(ScanGrid(
        ua=(20, 300, 20), ug1=(-14, -2, 2), ug2=None, ug2_track_ua=True,
        uh=6.3, ih=0.76))


def _triode(tube: str = "12AU7", lowest: float = -14.0) -> List[Dict]:
    return load_model(tube).generate_scan(ScanGrid(
        ua=(20, 200, 10), ug1=(lowest, 0, 2), ug2=None, uh=6.3, ih=0.3))


# ── the supplies ──────────────────────────────────────────────────────

class TestTheSuppliesItTries:

    @staticmethod
    def _range(panel: AmpControlPanel) -> Tuple[float, float]:
        return panel.optimizer.opt_ub_min_spin.value(), panel.optimizer.opt_ub_max_spin.value()

    def test_hold_the_voltage_every_tube_of_the_catalogue_works_at(
            self, panel: AmpControlPanel) -> None:
        lamps = load_lamps()
        assert len(lamps) >= 50
        missed = {}
        for lamp in lamps:
            panel.take_the_card(lamp)
            low, high = self._range(panel)
            works_at = [nominal.ua for nominal in (lamp, lamp.triode_connected)
                        if nominal is not None]
            if not low < high or not all(low <= ua <= high for ua in works_at):
                missed[lamp.tube_type] = (works_at, low, high)
        assert missed == {}

    def test_a_card_of_the_user_as_well(self, panel: AmpControlPanel) -> None:
        """Whatever it says: a voltage above the usual range, or none."""
        lamp = find_lamp(load_lamps(), "6S19P")
        panel.take_the_card(dataclasses.replace(lamp, ua=420.0, ua_max_limit=450.0))
        low, high = self._range(panel)
        assert low < 420.0 <= high
        panel.take_the_card(dataclasses.replace(lamp, ua=0.0))
        low, high = self._range(panel)
        assert 50.0 < low < high <= lamp.ua_max_limit

    def _run(self, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
             ) -> AmpControlPanel:
        """The optimizer over a scan of a 6S19P with the ranges its card gave:
        a transformer, the most power."""
        monkeypatch.setattr(OptimizeWorker, "start", lambda self: self.run())
        real = AmpControlPanel.optimizer_constraints
        monkeypatch.setattr(
            AmpControlPanel, "optimizer_constraints",
            lambda self: dataclasses.replace(
                real(self), ub_steps=3, ra_steps=5, ug1_steps=7, swing_steps=2))
        window.lamp_combo.setCurrentIndex(window.lamp_combo.findText("6S19P"))
        panel = _show(window, _triode("6S19P", lowest=-24.0))
        panel.optimizer.setChecked(True)
        _choose(panel.circuit_combo, CIRCUIT_SE_XFMR)
        _choose(panel.optimizer.opt_target_combo, OPT_TARGET_MAX_POUT)
        panel.optimizer.opt_run_btn.click()
        return panel

    def test_a_tube_of_low_voltage_has_a_stage(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        panel = self._run(window, monkeypatch)
        lamp = find_lamp(window.lamps, "6S19P")
        assert self._range(panel)[0] <= lamp.ua == 90.0
        best = window.amplifier.optimizer.result.best
        assert best.valid and best.pa_mw <= 1000.0 * panel.pa_max_spin.value()
        assert best.ub < 130.0, "where the range began before"

    def test_a_refusal_names_the_supplies_it_tried(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        """... those of the run, and not the supply of the stage."""
        monkeypatch.setattr(AmpControlPanel, "take_the_card", lambda self, lamp: None)
        panel = window.amp_control_panel
        panel.optimizer.opt_ub_max_spin.setValue(230.0)
        panel.optimizer.opt_ub_min_spin.setValue(210.0)
        panel.ub_spin.setValue(77.0)
        panel.pa_max_spin.setValue(0.5)
        self._run(window, monkeypatch)
        told = panel.optimizer.opt_status_label.text()
        assert window.amplifier.optimizer.result is None
        # (what else hindered the run is told below it)
        assert told.split("<br>")[0] == t("amp.opt_err_no_points_within_constraints", ub="210–230")
        assert "210–230" in told and "77" not in told


# ── the range of the screen ───────────────────────────────────────────

class TestTheRangeOfTheScreen:

    @staticmethod
    def _state(panel: AmpControlPanel) -> str:
        """The key of what the two fields say of themselves; "" — they act."""
        fields = (panel.optimizer.opt_ug2_min_spin, panel.optimizer.opt_ug2_max_spin)
        (enabled,) = {spin.isEnabled() for spin in fields}
        (tip,) = {spin.toolTip() for spin in fields}
        if enabled:
            assert tip == t("amp.opt_ug2_range_tip")
            return ""
        (key,) = [key for key in (
            "no_screen_tip", "opt_ug2_range_pair_tip", "opt_ug2_range_curves_tip",
            "opt_ug2_range_tied_tip") if t(f"amp.{key}") == tip]
        return key

    @staticmethod
    def _fit_a_model(window: MainWindow) -> None:
        """A model of the series on the plots, ticked as the source."""
        plots = window.plot_mgr
        plots.series_models[1] = load_model("EL84")
        plots.series_model_parents[1] = 0
        plots.series_labels[1] = "a fit"
        plots.points = plots.points + [
            {**p, "series_id": 1} for p in _pentode()[:20]]
        plots.render_all()
        panel = window.amp_control_panel
        panel.data_source_combo.set_checked_values([MODEL_TYPE_KOREN])
        panel.settings_changed.emit()
        assert panel._selected_sources() == [MODEL_TYPE_KOREN]

    @pytest.mark.parametrize("points, state", [
        (_pentode, "opt_ug2_range_curves_tip"),
        (_tied, "opt_ug2_range_tied_tip"),
        (_triode, "no_screen_tip"),
    ], ids=["a pentode", "its screen on the anode", "a triode"])
    def test_does_not_act_on_measured_curves(
            self, window: MainWindow, points: Callable[[], List[Dict]],
            state: str) -> None:
        panel = _show(window, points())
        panel.optimizer.setChecked(True)
        assert self._state(panel) == state
        # the other fields of the section do
        assert panel.optimizer.opt_ub_min_spin.isEnabled() and panel.optimizer.opt_pout_min_spin.isEnabled()

    def test_acts_for_a_run_on_a_model(self, window: MainWindow) -> None:
        """... which there is with a range of the supply: the fields follow
        the section being opened and that range being closed."""
        panel = _show(window, _pentode())
        self._fit_a_model(window)
        panel.optimizer.setChecked(True)
        assert self._state(panel) == ""
        on_a_model = panel.opt_mode_label.text()
        top = panel.optimizer.opt_ub_max_spin.value()
        panel.optimizer.opt_ub_max_spin.setValue(panel.optimizer.opt_ub_min_spin.value())
        assert self._state(panel) == "opt_ug2_range_curves_tip"
        assert panel.opt_mode_label.text() != on_a_model
        panel.optimizer.opt_ub_max_spin.setValue(top)
        assert self._state(panel) == ""
        assert panel.opt_mode_label.text() == on_a_model
        _choose(panel.circuit_combo, CIRCUIT_PP)
        assert self._state(panel) == "opt_ug2_range_pair_tip"
        _choose(panel.circuit_combo, CIRCUIT_SE)
        assert self._state(panel) == ""

    def test_the_run_agrees(self) -> None:
        """On the curves two ranges give one result, on a model two."""
        asked = [OptimizerConstraints(
            hd_method=HD_METHOD_5POINT, pa_max_w=12.0, ug1_range=(-12.0, -4.0),
            ra_range=(3.0, 9.0), ub_range=(220.0, 300.0), ug2_range=screens,
            ug2_levels=list(SCREENS), ub_steps=2, ra_steps=3, ug1_steps=5,
            swing_steps=2) for screens in ((140.0, 160.0), (240.0, 260.0))]
        on_curves = [optimize_measurements(_pentode(), 250.0, c, ug2_values=list(SCREENS))
                     for c in asked]
        assert on_curves[0].best == on_curves[1].best
        on_a_model = [optimize_model(load_model("EL84"), c, ug2=250.0) for c in asked]
        assert [r.best.ug2 for r in on_a_model] == [150.0, 250.0]


class TestTheScreenSettingsOfATriode:

    def test_hand_nothing_to_the_run(self, panel: AmpControlPanel) -> None:
        """Greyed out with what a pentode left in them: a tap that made a
        run six times as long and a resistor it warned of were no settings
        of this tube."""
        _choose(panel.circuit_combo, CIRCUIT_PP)
        panel.windings.ul_tap_spin.setValue(43.0)
        _choose(panel.sweeps.ul_sweep_mode_combo, TAP_SWEEP_PRESETS)
        panel.screen_resistor_spin.setValue(4.7)
        of_a_pentode = panel.optimizer_constraints()
        assert (of_a_pentode.ul_tap_mode, of_a_pentode.ul_tap_manual,
                of_a_pentode.screen_resistor) == (TAP_SWEEP_PRESETS, 0.43, 4.7)
        panel.set_stage_has_screen(False)
        of_a_triode = panel.optimizer_constraints()
        assert (of_a_triode.ul_tap_mode, of_a_triode.ul_tap_manual,
                of_a_triode.screen_resistor) == (TAP_SWEEP_OFF, 0.0, 0.0)


# ── the plots of the tab ──────────────────────────────────────────────

class TestTheButtonOfThePareto:

    @staticmethod
    def _result() -> OptimizerResult:
        point = OptPoint(
            ub=250.0, ug2=0.0, ug1=-6.0, ra=47.0, thd=2.0, hd2=2.0, hd3=0.1,
            pout_mw=30.0, pa_mw=700.0, ia_0=4.0, ua_0=150.0, amp_class="A",
            max_swing=6.0, half_swing=4.0)
        return OptimizerResult(grid_points=[point], pareto_front=[point], best=point)

    def test_does_not_stay_pressed_over_nothing(self, window: MainWindow) -> None:
        panel, stack = window.amp_control_panel, window.amplifier_tab._left_stack
        panel.optimizer.setChecked(True)
        panel.optimizer.set_status("what the run before said")
        panel.optimizer.opt_pareto_btn.click()
        assert not panel.optimizer.opt_pareto_btn.isChecked() and stack.currentIndex() == 0
        assert lines_drawn(panel.optimizer.opt_status_label) == [
            "what the run before said",
            t("amp.opt_no_pareto_yet", run=panel.optimizer.opt_run_btn.text())]

    def test_goes_over_to_a_front_and_back(self, window: MainWindow) -> None:
        panel, stack = window.amp_control_panel, window.amplifier_tab._left_stack
        panel.optimizer.setChecked(True)
        window.amplifier_tab.render_pareto(self._result())
        window.amplifier_tab.clear_pareto()
        said = panel.optimizer.opt_status_label.text()
        panel.optimizer.opt_pareto_btn.click()
        assert panel.optimizer.opt_pareto_btn.isChecked() and stack.currentIndex() == 1
        panel.optimizer.opt_pareto_btn.click()
        assert not panel.optimizer.opt_pareto_btn.isChecked() and stack.currentIndex() == 0
        assert panel.optimizer.opt_status_label.text() == said


class TestAClickOnTheLoadPlot:

    @staticmethod
    def _click(window: MainWindow) -> float:
        """In the middle of the plot; the load the plot has there."""
        view = window.amplifier_tab.hd_ra_plot.getViewBox()
        place = view.sceneBoundingRect().center()
        window.amplifier_tab.hd_ra_plot.scene().sigMouseClicked.emit(SimpleNamespace(
            button=lambda: Qt.MouseButton.LeftButton,
            scenePos=lambda: QPointF(place)))
        return view.mapSceneToView(place).x()

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_PP, CIRCUIT_CF])
    def test_with_nothing_on_it_sets_nothing(
            self, window: MainWindow, circuit: str) -> None:
        panel = window.amp_control_panel
        _choose(panel.circuit_combo, circuit)
        load = panel.windings.load_field
        before = load.value()
        assert not window.amplifier_tab.hd_ra_plot.rows
        assert self._click(window) != pytest.approx(before, abs=0.01)
        assert load.value() == before

    def test_with_the_curves_on_it_takes_the_load(self, window: MainWindow) -> None:
        panel = _show(window, _triode())
        panel.ug1_spin.setValue(-6.0)
        panel.ra_spin.setValue(47.0)
        assert window.amplifier_tab.hd_ra_plot.rows
        there = self._click(window)
        assert there > 0 and panel.ra_spin.value() == pytest.approx(there, abs=0.006)
