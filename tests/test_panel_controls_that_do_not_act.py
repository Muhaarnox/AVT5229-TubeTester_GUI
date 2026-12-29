"""A control that does not act says so.

The anode-load field of a single tube took values for a push-pull pair
and a cathode follower, the screen settings took them for a triode —
and none of them changed the analysis. The mode line of the optimizer
said "fitted model" whenever some model existed, whatever the run was
computed on; the "min THD" target handed out a stage of milliwatts
without a word; a new run began with the last phase of the one before.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Dict, List, Tuple
from unittest.mock import MagicMock

import pytest

from PySide6.QtWidgets import QApplication

import app.optimize_worker as optimize_worker
import lm19.optimizer as optimizer
from app.amp_control_panel import AmpControlPanel
from app.main_window import MainWindow
from i18n_setup import t
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    CIRCUITS,
    HD_METHOD_5POINT,
    HD_METHOD_AUTO,
    OPT_TARGET_BALANCED,
    OPT_TARGET_MAX_POUT,
    UNTRUSTED_NOT_SOLVED,
)
from lm19.constants import SOURCE_MEASUREMENTS
from lm19.optimizer import (
    OPT_TARGET_MIN_THD,
    OPT_WARN_MIN_THD_NO_POWER_FLOOR,
    OptimizerConstraints,
    OptPoint,
)
from lm19.tube_sim import quick_triode
from tests._idle_workers import idle

pytestmark = [pytest.mark.smoke_ui]

UB = 300.0
UG2_SCAN = 250.0


@pytest.fixture
def panel(qapp: QApplication) -> AmpControlPanel:
    return AmpControlPanel()


@pytest.fixture(scope="module")
def triode() -> Tuple[object, List[Dict]]:
    return quick_triode("12AU7")


def _set_circuit(panel: AmpControlPanel, circuit: str) -> None:
    combo = panel.circuit_combo
    combo.setCurrentIndex(combo.findData(circuit))


def _figures(data: Tuple[object, List[Dict]], is_triode: bool,
             params: AmpParams) -> Dict:
    model, points = data
    engine = AmplifierEngine()
    engine.set_data(points, series_labels={}, srk=None, is_triode=is_triode,
                    series_models={0: model})
    result = engine.analyze(params)
    source = result.per_source[SOURCE_MEASUREMENTS]
    dist = result.pp_dist if params.circuit == CIRCUIT_PP else source.dist
    assert dist is not None
    return {"thd": dist["thd"], "pout": dist["pout_mw"],
            "swing": len(source.sweep_amp), "load": len(source.sweep_ra),
            "warnings": sorted(w["code"] for w in source.warnings)}


# ── the anode load of a single tube ───────────────────────────────────

class TestTheAnodeLoadField:

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_it_is_enabled_where_it_is_the_load_of_the_stage(
            self, panel: AmpControlPanel, circuit: str) -> None:
        _set_circuit(panel, circuit)
        acts = panel.windings.load_field is panel.ra_spin
        assert panel.ra_spin.isEnabled() is acts
        assert panel.ra_spin.toolTip() == t(
            "amp.ra_tip" if acts else "amp.ra_not_used_tip")

    def test_it_comes_back_with_the_circuit(
            self, panel: AmpControlPanel) -> None:
        _set_circuit(panel, CIRCUIT_PP)
        assert not panel.ra_spin.isEnabled()
        _set_circuit(panel, CIRCUIT_SE_XFMR)
        assert panel.ra_spin.isEnabled()
        assert panel.ra_spin.toolTip() == t("amp.ra_tip")

    @pytest.mark.parametrize("circuit, acts", [
        (CIRCUIT_SE, True), (CIRCUIT_SE_XFMR, True),
        (CIRCUIT_CF, False), (CIRCUIT_PP, False)])
    def test_the_analysis_agrees(
            self, el84: Tuple[object, List[Dict]], circuit: str,
            acts: bool) -> None:
        """The field is greyed out exactly where the engine does not
        read it."""
        base = AmpParams(
            circuit=circuit, ub=UB, ug1_bias=-8.0, half_swing=3.0, ra=5.0,
            ug2_filter=UG2_SCAN, hd_method=HD_METHOD_AUTO, series_id=0,
            sources=[SOURCE_MEASUREMENTS], pa_max=12.0)
        other = copy.copy(base)
        other.ra = 20.0
        same = _figures(el84, False, base) == _figures(el84, False, other)
        assert same is not acts


# ── the settings of a screen grid ─────────────────────────────────────

class TestTheClassARowIsOfAPairAlone:

    def _row(self, panel: AmpControlPanel) -> List:
        return [panel.optimizer.opt_class_a_label, panel.optimizer.opt_class_a_mode_combo,
                panel.optimizer.opt_class_a_value_spin]

    def test_a_panel_just_built_does_not_show_it(
            self, panel: AmpControlPanel) -> None:
        """The panel starts with a single tube and with the optimizer
        group collapsed — which hides every row: the row is looked at
        in the group opened, next to a row that is always there."""
        assert panel.circuit_combo.currentData() != CIRCUIT_PP
        panel.optimizer.setChecked(True)
        assert not panel.optimizer.opt_thd_max_spin.isHidden()
        for widget in self._row(panel):
            assert widget.isHidden()

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_it_follows_the_circuit(
            self, panel: AmpControlPanel, circuit: str) -> None:
        panel.optimizer.setChecked(True)
        _set_circuit(panel, CIRCUIT_PP)
        _set_circuit(panel, circuit)
        for widget in self._row(panel):
            assert widget.isHidden() is (circuit != CIRCUIT_PP)

    @pytest.mark.parametrize("circuit", [CIRCUIT_PP, CIRCUIT_SE])
    def test_a_circuit_chosen_with_the_group_collapsed(
            self, panel: AmpControlPanel, circuit: str) -> None:
        """Nothing shows up in a collapsed group, and the group opens
        in the state of the circuit chosen meanwhile."""
        panel.optimizer.setChecked(True)
        _set_circuit(panel, CIRCUIT_SE if circuit == CIRCUIT_PP
                     else CIRCUIT_PP)
        panel.optimizer.setChecked(False)
        _set_circuit(panel, circuit)
        for widget in self._row(panel) + [panel.optimizer.opt_thd_max_spin]:
            assert widget.isHidden()
        panel.optimizer.setChecked(True)
        assert not panel.optimizer.opt_thd_max_spin.isHidden()
        for widget in self._row(panel):
            assert widget.isHidden() is (circuit != CIRCUIT_PP)

    def test_a_panel_just_built_has_its_load_field_in_order(
            self, panel: AmpControlPanel) -> None:
        assert panel.ra_spin.isEnabled()
        assert panel.ra_spin.toolTip() == t("amp.ra_tip")


class TestTheSettingsOfAScreen:

    def test_a_triode_has_them_greyed_out_and_told_why(
            self, panel: AmpControlPanel) -> None:
        settings = panel._screen_settings()
        assert len(settings) >= 10
        before = {widget: widget.toolTip() for widget in settings}
        assert all(tip and tip != t("amp.no_screen_tip")
                   for tip in before.values())
        panel.set_stage_has_screen(False)
        for widget in settings:
            assert not widget.isEnabled(), widget.toolTip()
            assert widget.toolTip() == t("amp.no_screen_tip")
        panel.set_stage_has_screen(True)
        for widget in settings:
            assert widget.toolTip() == before[widget]
        assert panel.windings.ul_tap_spin.isEnabled()
        assert panel.screen_resistor_spin.isEnabled()

    def test_the_screen_range_stays_under_its_group(
            self, panel: AmpControlPanel) -> None:
        """The ranges act only with the group ticked: a tube with a
        screen does not enable its range in a group that is not, and a
        group that gets ticked does not enable the range of a triode."""
        group, field = panel.optimizer, panel.optimizer.opt_ug2_min_spin
        assert not group.isChecked() and not field.isEnabled()
        panel.set_stage_has_screen(False)
        panel.set_stage_has_screen(True)
        assert not field.isEnabled()
        group.setChecked(True)
        assert field.isEnabled() and panel.optimizer.opt_ub_min_spin.isEnabled()
        panel.set_stage_has_screen(False)
        assert not field.isEnabled() and panel.optimizer.opt_ub_min_spin.isEnabled()
        group.setChecked(False)
        group.setChecked(True)
        assert not field.isEnabled() and panel.optimizer.opt_ub_min_spin.isEnabled()
        panel.set_stage_has_screen(True)
        assert field.isEnabled()

    def test_they_are_the_tap_the_resistor_the_sweep_and_the_range(
            self, panel: AmpControlPanel) -> None:
        """What a triode has no use for, named one by one: the screen
        tap, the screen resistor with its supply and capacitor, the
        sweep of taps of the optimizer and its screen range."""
        named = [panel.windings.ul_tap_spin, panel.screen_resistor_spin,
                 panel.screen_supply_spin, panel.screen_bypass_cb,
                 panel.sweeps.ul_sweep_mode_combo, panel.sweeps.ul_sweep_min_spin,
                 panel.sweeps.ul_sweep_max_spin, panel.sweeps.ul_sweep_steps_spin,
                 panel.optimizer.opt_ug2_min_spin, panel.optimizer.opt_ug2_max_spin]
        named += list(panel.sweeps.ul_preset_cbs.values())
        assert panel.sweeps.ul_preset_cbs
        assert set(panel._screen_settings()) == set(named)

    def test_the_fields_behind_the_resistor_keep_their_own_rule(
            self, panel: AmpControlPanel) -> None:
        """Supply and capacitor act only with a resistor: a tube with a
        screen does not enable them by itself."""
        assert panel.screen_resistor_spin.value() == 0.0
        assert not panel.screen_supply_spin.isEnabled()
        panel.set_stage_has_screen(False)
        panel.set_stage_has_screen(True)
        assert not panel.screen_supply_spin.isEnabled()
        assert not panel.screen_bypass_cb.isEnabled()

    def test_told_twice_it_keeps_the_real_tooltips(
            self, panel: AmpControlPanel) -> None:
        real = panel.windings.ul_tap_spin.toolTip()
        panel.set_stage_has_screen(False)
        panel.set_stage_has_screen(False)
        panel.set_stage_has_screen(True)
        assert panel.windings.ul_tap_spin.toolTip() == real

    def test_other_settings_stay(self, panel: AmpControlPanel) -> None:
        panel.optimizer.setChecked(True)
        panel.set_stage_has_screen(False)
        for widget in (panel.ub_spin, panel.ug1_spin, panel.swing_spin,
                       panel.windings.cathode_winding_spin, panel.optimizer.opt_ub_min_spin):
            assert widget.isEnabled()

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE_XFMR, CIRCUIT_PP])
    @pytest.mark.parametrize("setting", [
        {"ul_tap": 0.43},
        {"screen_resistor": 22.0},
        {"screen_resistor": 22.0, "screen_supply": 200.0},
        {"screen_resistor": 22.0, "screen_bypass": True},
    ], ids=["tap", "resistor", "supply", "capacitor"])
    def test_the_analysis_of_a_triode_agrees(
            self, triode: Tuple[object, List[Dict]], circuit: str,
            setting: Dict) -> None:
        """They are greyed out because they change nothing there."""
        base = AmpParams(
            circuit=circuit, ub=250.0, ug1_bias=-6.0, half_swing=3.0,
            ra=20.0, pp_raa=40.0, hd_method=HD_METHOD_AUTO, series_id=0,
            sources=[SOURCE_MEASUREMENTS], pa_max=3.0)
        other = copy.copy(base)
        for field, value in setting.items():
            setattr(other, field, value)
        assert _figures(triode, True, base) == _figures(triode, True, other)


class TestTheScreenRangeOfAPair:
    """A pair is optimized at ONE screen voltage — the level the
    analysis stands on. Its range fields took values and swept nothing:
    they are greyed out and say so, and the run is handed no range."""

    @staticmethod
    def _fields(panel: AmpControlPanel) -> List[object]:
        return [panel.optimizer.opt_ug2_min_spin, panel.optimizer.opt_ug2_max_spin]

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_the_fields_act_where_the_run_sweeps_the_screen(
            self, panel: AmpControlPanel, circuit: str) -> None:
        panel.optimizer.setChecked(True)
        _set_circuit(panel, circuit)
        acts = circuit != CIRCUIT_PP
        for spin in self._fields(panel):
            assert spin.isEnabled() is acts
            assert spin.toolTip() == t(
                "amp.opt_ug2_range_tip" if acts
                else "amp.opt_ug2_range_pair_tip")
        # the supply range of the same group is swept for a pair too
        assert panel.optimizer.opt_ub_min_spin.isEnabled()

    def test_leaving_the_pair_brings_them_back(
            self, panel: AmpControlPanel) -> None:
        panel.optimizer.setChecked(True)
        _set_circuit(panel, CIRCUIT_PP)
        _set_circuit(panel, CIRCUIT_SE_XFMR)
        for spin in self._fields(panel):
            assert spin.isEnabled()
            assert spin.toolTip() == t("amp.opt_ug2_range_tip")

    def test_a_triode_pair_is_told_it_is_a_triode(
            self, panel: AmpControlPanel) -> None:
        """Two reasons, each said when it is the case, and neither
        left behind when it is over."""
        panel.optimizer.setChecked(True)
        _set_circuit(panel, CIRCUIT_PP)
        panel.set_stage_has_screen(False)
        for spin in self._fields(panel):
            assert not spin.isEnabled()
            assert spin.toolTip() == t("amp.no_screen_tip")
        panel.set_stage_has_screen(True)
        for spin in self._fields(panel):
            assert not spin.isEnabled()
            assert spin.toolTip() == t("amp.opt_ug2_range_pair_tip")
        _set_circuit(panel, CIRCUIT_SE)
        for spin in self._fields(panel):
            assert spin.isEnabled()
            assert spin.toolTip() == t("amp.opt_ug2_range_tip")

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_the_run_of_a_pair_is_handed_no_screen_range(
            self, panel: AmpControlPanel, circuit: str) -> None:
        panel.optimizer.setChecked(True)
        panel.optimizer.opt_ug2_min_spin.setValue(160.0)
        panel.optimizer.opt_ug2_max_spin.setValue(280.0)
        panel.optimizer.opt_ub_min_spin.setValue(260.0)
        panel.optimizer.opt_ub_max_spin.setValue(340.0)
        _set_circuit(panel, circuit)
        constraints = panel.optimizer_constraints()
        assert constraints.ug2_range == (
            None if circuit == CIRCUIT_PP else (160.0, 280.0))
        assert constraints.ub_range == (260.0, 340.0)

# ── the window ────────────────────────────────────────────────────────

def _shown(window: MainWindow, points: List[Dict]) -> None:
    window.plot_mgr.points = [{**p, "series_id": 0} for p in points]
    window.plot_mgr.invalidate_cache()
    window.plot_mgr.render_all()


class TestTheWindowTellsThePanelWhatIsAnalysed:

    def test_a_triode_on_the_plots(
            self, window: MainWindow,
            triode: Tuple[object, List[Dict]]) -> None:
        window.amp_control_panel.optimizer.setChecked(True)
        _shown(window, triode[1])
        assert not window.amp_control_panel.windings.ul_tap_spin.isEnabled()
        assert not window.amp_control_panel.optimizer.opt_ug2_max_spin.isEnabled()
        assert window.amp_control_panel.optimizer.opt_ub_max_spin.isEnabled()

    def test_a_pentode_after_it(
            self, window: MainWindow, triode: Tuple[object, List[Dict]],
            el84: Tuple[object, List[Dict]]) -> None:
        window.amp_control_panel.optimizer.setChecked(True)
        _shown(window, triode[1])
        _shown(window, el84[1])
        assert window.amp_control_panel.windings.ul_tap_spin.isEnabled()
        # the range of the screen waits for a model to sweep it on, and for a
        # screen no longer
        assert (window.amp_control_panel.optimizer.opt_ug2_max_spin.toolTip()
                == t("amp.opt_ug2_range_curves_tip"))

    def test_the_engine_is_asked_about_the_stage_on_the_panel(
            self, window: MainWindow,
            el84: Tuple[object, List[Dict]]) -> None:
        _shown(window, el84[1])
        asked: List[AmpParams] = []
        window.amp_engine.has_its_own_screen = lambda params: (
            asked.append(params) or False)
        told = MagicMock()
        window.amp_control_panel.set_stage_has_screen = told
        window.amplifier.update()
        assert asked and asked[-1].circuit == (
            window.amp_control_panel.params_snapshot().circuit)
        told.assert_called_with(False, why_not="amp.no_screen_tip")

    def test_the_engine_reads_it_off_the_series(
            self, triode: Tuple[object, List[Dict]],
            el84: Tuple[object, List[Dict]]) -> None:
        engine = AmplifierEngine()
        engine.set_data(el84[1], is_triode=True)     # the flag says triode
        assert engine.has_screen(AmpParams(series_id=0))
        engine.set_data(triode[1], is_triode=False)  # the flag says pentode
        assert not engine.has_screen(AmpParams(series_id=0))


# A worker that never runs; it keeps what it was started with.
_Worker = idle(optimize_worker.OptimizeWorker)


class TestTheModeLineSaysWhatTheRunIsComputedOn:

    def _mode(self, window: MainWindow) -> str:
        return window.amp_control_panel.opt_mode_label.text()

    def _with_model(self, window: MainWindow,
                    el84: Tuple[object, List[Dict]]) -> None:
        _shown(window, el84[1])
        window.amp_engine._series_models = {0: el84[0]}
        window.amplifier.update()

    def _runs_on_model(self, window: MainWindow,
                       monkeypatch: pytest.MonkeyPatch) -> bool:
        monkeypatch.setattr(optimize_worker, "OptimizeWorker", _Worker)
        _Worker.started_with = {}      # nothing of a run of another test
        window.amplifier.optimizer.run()
        assert _Worker.started_with, "the optimizer was not started"
        return bool(_Worker.started_with["use_model_path"])

    def test_no_model_measured_curves(
            self, window: MainWindow,
            el84: Tuple[object, List[Dict]]) -> None:
        _shown(window, el84[1])
        assert self._mode(window) == t("amp.opt_mode_measurements")

    def test_a_model_alone_does_not_make_it_a_model_run(
            self, window: MainWindow, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch) -> None:
        """Without a supply range the run goes over the curves."""
        self._with_model(window, el84)
        assert not window.amp_control_panel.optimizer.isChecked()
        assert self._mode(window) == t("amp.opt_mode_measurements")
        assert not self._runs_on_model(window, monkeypatch)

    def test_a_supply_range_without_a_model_is_swept_on_the_curves(
            self, window: MainWindow, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch) -> None:
        _shown(window, el84[1])
        window.amp_control_panel.optimizer.setChecked(True)
        window.amplifier.update()
        assert self._mode(window) == t("amp.opt_mode_measurements")
        assert not self._runs_on_model(window, monkeypatch)

    def test_a_model_and_a_supply_range(
            self, window: MainWindow, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch) -> None:
        self._with_model(window, el84)
        panel = window.amp_control_panel
        # (a range that holds the screen level the tube was measured at)
        panel.optimizer.opt_ug2_min_spin.setValue(200.0)
        panel.optimizer.opt_ug2_max_spin.setValue(300.0)
        panel.optimizer.setChecked(True)
        window.amplifier.update()
        assert self._mode(window) == t("amp.opt_mode_model")
        assert self._runs_on_model(window, monkeypatch)
        # one that holds none is swept all the same, and the line says so: it
        # promised "the measured levels inside its range"
        panel.optimizer.opt_ug2_max_spin.setValue(220.0)
        assert self._mode(window) == t("amp.opt_mode_model_ug2_range")
        assert _Worker.started_with["constraints"].ug2_levels == [250.0]

    def test_a_pair_on_its_model(
            self, window: MainWindow,
            el84: Tuple[object, List[Dict]]) -> None:
        self._with_model(window, el84)
        _set_circuit(window.amp_control_panel, CIRCUIT_PP)
        assert self._mode(window) == t("amp.opt_mode_pair_model")

    def test_a_pair_with_a_method_of_the_curves(
            self, window: MainWindow,
            el84: Tuple[object, List[Dict]]) -> None:
        self._with_model(window, el84)
        panel = window.amp_control_panel
        _set_circuit(panel, CIRCUIT_PP)
        panel.hd_method_combo.setCurrentIndex(
            panel.hd_method_combo.findData(HD_METHOD_5POINT))
        assert self._mode(window) == t("amp.opt_mode_pair_curves")

    def test_a_pair_without_a_model(
            self, window: MainWindow,
            el84: Tuple[object, List[Dict]]) -> None:
        _shown(window, el84[1])
        _set_circuit(window.amp_control_panel, CIRCUIT_PP)
        assert self._mode(window) == t("amp.opt_mode_pair_curves")

    def test_a_pair_of_two_different_tubes(
            self, window: MainWindow,
            el84: Tuple[object, List[Dict]]) -> None:
        self._with_model(window, el84)
        panel = window.amp_control_panel
        _set_circuit(panel, CIRCUIT_PP)
        panel.pp_matched_check.setChecked(False)
        window.amplifier.update()
        assert self._mode(window) == t("amp.opt_mode_pair_curves")

    def test_the_lines_differ(self) -> None:
        names = ("measurements", "model", "model_one_ub", "pair_model", "pair_curves")
        assert len({t(f"amp.opt_mode_{name}") for name in names}) == len(names)

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS - {CIRCUIT_PP}))
    @pytest.mark.parametrize("fitted", [True, False])
    def test_at_one_supply_it_names_what_gives_the_figures(
            self, window: MainWindow, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch, circuit: str, fitted: bool) -> None:
        """It said "measurements" of a transformer stage and of a follower with
        every point of them off the model. The run is asked itself here."""
        (self._with_model if fitted else lambda shown, tube: _shown(shown, tube[1]))(window, el84)
        _set_circuit(window.amp_control_panel, circuit)
        window.amplifier.update()
        assert not self._runs_on_model(window, monkeypatch)     # (no range of the supply)
        asked = _Worker.started_with
        put_together = []
        for name in ("TubeOnModel", "TubeOnCurves"):
            built = getattr(optimizer, name)
            monkeypatch.setattr(optimizer, name, lambda *given, of=built, called=name: (
                put_together.append(called), of(*given))[1])
        optimizer.optimize_measurements(
            asked["points"], asked["ub"], dataclasses.replace(
                asked["constraints"], ra_range=(4.0, 6.0), ug1_steps=3, ra_steps=3, swing_steps=3),
            ug2_filter=asked["ug2_filter"], ug2_values=asked["ug2_values"], model=asked["model"])
        on_the_model = put_together == ["TubeOnModel"]
        assert self._mode(window) == t("amp.opt_mode_model_one_ub" if on_the_model else "amp.opt_mode_measurements")
        assert on_the_model is (fitted and circuit in (CIRCUIT_SE_XFMR, CIRCUIT_CF))


class TestANewRunStartsClean:

    def test_the_bar_does_not_show_the_last_phase(
            self, panel: AmpControlPanel) -> None:
        panel.optimizer.set_running(True)
        panel.optimizer.set_progress(100, "Done")
        panel.optimizer.set_running(False)
        panel.optimizer.set_running(True)
        assert "Done" not in panel.optimizer.opt_progress.format()
        assert panel.optimizer.opt_progress.value() == 0


# ── the target that hands out milliwatts ──────────────────────────────

def _point(thd: float, pout_mw: float, valid: bool = True) -> OptPoint:
    return OptPoint(ub=UB, ug2=0.0, ug1=-6.0, ra=5.0, thd=thd, hd2=thd,
                    hd3=0.0, pout_mw=pout_mw, pa_mw=3000.0, ia_0=10.0,
                    ua_0=250.0, amp_class="A", max_swing=3.0,
                    half_swing=1.0, valid=valid)


def _at_another_swing(_point: OptPoint, _half_swing: float) -> OptPoint:
    raise AssertionError("a run any figure does for takes no point anew")


class TestTheLeastDistortionWithNoPowerAskedFor:

    POINTS = [_point(0.02, 30.0), _point(1.5, 2500.0)]

    def _warnings(self, **constraints: object) -> List[str]:
        return optimizer._build_result(
            list(self.POINTS), OptimizerConstraints(**constraints),
            _at_another_swing).warnings

    def test_is_told(self) -> None:
        assert OptimizerConstraints().target == OPT_TARGET_MIN_THD
        assert self._warnings() == [OPT_WARN_MIN_THD_NO_POWER_FLOOR]

    def test_a_power_floor_makes_it_a_question_with_an_answer(self) -> None:
        assert OPT_WARN_MIN_THD_NO_POWER_FLOOR not in self._warnings(
            pout_min_w=1.0)

    @pytest.mark.parametrize("target", [OPT_TARGET_MAX_POUT, OPT_TARGET_BALANCED])
    def test_another_target_is_not_degenerate(self, target: str) -> None:
        assert OPT_WARN_MIN_THD_NO_POWER_FLOOR not in self._warnings(
            target=target)

    def test_a_run_without_a_result_has_nothing_to_explain(self) -> None:
        result = optimizer._build_result(
            [_point(1.0, 500.0, valid=False)], OptimizerConstraints(),
            _at_another_swing)
        assert result.best is None and result.error
        assert OPT_WARN_MIN_THD_NO_POWER_FLOOR not in result.warnings

    def test_it_is_told_with_the_points_left_out_too(self) -> None:
        untrusted = _point(0.001, 10.0)
        untrusted.untrusted = UNTRUSTED_NOT_SOLVED
        untrusted.valid = False
        result = optimizer._build_result(
            list(self.POINTS) + [untrusted], OptimizerConstraints(),
            _at_another_swing)
        assert OPT_WARN_MIN_THD_NO_POWER_FLOOR in result.warnings
        assert len(result.warnings) == 2

    def test_the_status_shows_it(self) -> None:
        text = t(f"amp.opt_warn_{OPT_WARN_MIN_THD_NO_POWER_FLOOR}")
        assert not text.startswith("amp.")
