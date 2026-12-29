"""The tools of the panel take the stage the analysis computes.

The stage on the panel is put together by the window: the snapshot of the
panel holds no screen level — the level lives in the list of the window,
and the voltage a user gives a series whose points read none in the state
of the window. A tool that took the snapshot alone computed another
stage: Auto Q and the optimizer ran a pentode model at a screen of 0 V
beside a panel computed at the voltage given (THD 42.87 %, Pout 0; Auto Q
left the bias as it was without a word), the line of the optimizer's mode
read the list, and the exported schematic left the screen to the middle
level of the scan. They take the stage by the recipe of the window
(``StageOfThePanel``) and the screen of the model by the rule of the
engine (``AmplifierEngine.model_screen``); with no voltage to run a model
with a screen at, a tool refuses and says why.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest

import app.main_window as main_window
import app.optimize_worker as optimize_worker
import app.plots_export as plots_export
from app.amplifier_controller import AmplifierController
from i18n_setup import t
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier.constants import (
    CIRCUIT_CF, CIRCUIT_PP, CIRCUIT_SE, CIRCUIT_SE_XFMR, HD_METHOD_DFT,
)
from lm19.constants import (
    MIN_VALID_UG2_V, MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS, TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)
from lm19.label_formats import as_set
from lm19.optimizer import OptimizerConstraints
from tests._main_window import exports_of, idle_renderer, window_of_tools

pytestmark = pytest.mark.usefixtures("qapp")


# ── module local constants ──
EL84_UB = 300.0
EL84_RA = 5.0
# the screen voltage a user gives a series whose points read none, and a
# screen level of the list of the window — both other than any level a
# rule of its own would take
GIVEN_UG2 = 300.0
SCREEN_LEVEL = 250.0
# the screen level of another series shown beside the one analysed
OTHER_SCREEN_LEVEL = 200.0
# screen readings of a series: some of a channel that read no screen
# (zeros), the rest at two levels — the middle of all of them is a zero,
# the middle of the screen readings is not
SCREEN_READINGS = (0.0, 0.0, 0.0, 200.0, 250.0)
SCREEN_MIDDLE = 225.0
# a screen "voltage" no screen stands at
BELOW_A_SCREEN = 0.5 * MIN_VALID_UG2_V


def _points(el84: Tuple[object, List[Dict]], with_screen: bool) -> List[Dict]:
    """The curves of EL84; ``with_screen`` False — points that read no
    screen."""
    _model, points = el84
    if not with_screen:
        points = [{key: value for key, value in point.items()
                   if key not in ("ug2", "ig2")} for point in points]
    return [dict(point, series_id=0) for point in points]


def _stage(el84: Tuple[object, List[Dict]], **kw: Any) -> AmpParams:
    """EL84 on its model fitted to the series, as the panel holds it."""
    levels = [point["ug1"] for point in el84[1]]
    params: Dict[str, Any] = dict(
        circuit=CIRCUIT_SE, ub=EL84_UB, ra=EL84_RA,
        ug1_bias=(min(levels) + max(levels)) / 2.0, half_swing=0.0,
        hd_method=HD_METHOD_DFT, series_id=0, sources=[MODEL_TYPE_KOREN])
    params.update(kw)
    return AmpParams(**params)


def _host(el84: Tuple[object, List[Dict]], params: AmpParams, with_screen: bool,
          level: Optional[float] = None,
          given: Optional[float] = None) -> AmplifierController:
    """The tab of a window with EL84 and its model on the plots; ``level`` — the
    screen level of the list of the window, ``given`` — the voltage the
    user gave the analysis of the series."""
    points = _points(el84, with_screen)
    engine = AmplifierEngine()
    engine.set_data(points, series_labels={}, srk=None,
                    is_triode=False, series_models={1: el84[0]},
                    series_model_parents={1: 0})
    host = window_of_tools(
        engine, params, screen=level,
        plots=SimpleNamespace(points=points, renderer=idle_renderer()))
    if given is not None:
        host.stage.take_the_voltage_given(given, params.series_id)
    return host


def _said(monkeypatch: pytest.MonkeyPatch) -> Dict[str, str]:
    said: Dict[str, str] = {}
    monkeypatch.setattr(main_window.QMessageBox, "warning",
                        lambda parent, title, text: said.update(
                            title=title, text=text))
    return said


def _screens_of_the_stage(monkeypatch: pytest.MonkeyPatch,
                          host: AmplifierController) -> List[float]:
    """The screen voltages the engine is asked to build the stage model
    at."""
    screens: List[float] = []
    real = host.stage.engine.stage_model

    def stage_model(params: AmpParams, model: Any, ug2: float) -> Any:
        screens.append(ug2)
        return real(params, model, ug2)

    monkeypatch.setattr(host.stage.engine, "stage_model", stage_model)
    return screens


class TestTheScreenOfTheModel:
    """``model_screen`` — one rule for the analysis and the tools."""

    @staticmethod
    def _model(topology: str) -> SimpleNamespace:
        return SimpleNamespace(topology=topology)

    @staticmethod
    def _readings(values: Tuple[float, ...]) -> List[Dict]:
        return [{"ua": 100.0, "ug1": -5.0, "ia": 10.0, "ug2": value}
                for value in values]

    def test_the_level_asked_for(self, el84) -> None:
        params = _stage(el84, ug2_filter=SCREEN_LEVEL)
        assert AmplifierEngine.model_screen(
            params, self._readings(SCREEN_READINGS),
            self._model(TOPOLOGY_PENTODE)) == SCREEN_LEVEL

    def test_else_the_middle_of_the_screen_readings(self, el84) -> None:
        """Readings of a channel that read no screen are left out: with
        them the middle was a screen of 0 V."""
        assert AmplifierEngine.model_screen(
            _stage(el84), self._readings(SCREEN_READINGS),
            self._model(TOPOLOGY_PENTODE)) == SCREEN_MIDDLE

    def test_no_screen_readings_no_voltage(self, el84) -> None:
        assert AmplifierEngine.model_screen(
            _stage(el84), _points(el84, with_screen=False),
            self._model(TOPOLOGY_PENTODE)) is None

    @pytest.mark.parametrize("asked", [0.0, BELOW_A_SCREEN])
    def test_a_level_no_screen_stands_at_is_none(
            self, el84, asked: float) -> None:
        assert AmplifierEngine.model_screen(
            _stage(el84, ug2_filter=asked), self._readings(SCREEN_READINGS),
            self._model(TOPOLOGY_PENTODE)) is None

    @pytest.mark.parametrize("asked, screen", [(None, 0.0),
                                               (SCREEN_LEVEL, SCREEN_LEVEL),
                                               (0.0, 0.0)])
    def test_a_triode_model(self, el84, asked: Optional[float],
                            screen: float) -> None:
        """A triode has no screen to run: no voltage is asked of it, and a
        level asked is taken as it is, one no screen stands at too."""
        assert AmplifierEngine.model_screen(
            _stage(el84, ug2_filter=asked), _points(el84, with_screen=False),
            self._model(TOPOLOGY_TRIODE)) == screen


class TestAutoQ:

    FOUND = {"ug1": -6.4, "thd": 1.0}

    def _run(self, monkeypatch: pytest.MonkeyPatch, host: AmplifierController,
             found: Optional[Dict[str, float]] = FOUND) -> List[AmpParams]:
        """The stage the engine is asked for; it is answered by ``found``."""
        asked: List[AmpParams] = []
        monkeypatch.setattr(host.stage.engine, "bias_of_least_distortion",
                            lambda params: asked.append(params) or found)
        host.auto_q()
        return asked

    def test_it_runs_the_model_at_the_voltage_given(
            self, monkeypatch, el84) -> None:
        host = _host(el84, _stage(el84), with_screen=False,
                     given=GIVEN_UG2)
        (asked,) = self._run(monkeypatch, host)
        assert asked.ug2_filter == GIVEN_UG2
        monkeypatch.undo()
        screens = _screens_of_the_stage(monkeypatch, host)
        host.auto_q()
        assert set(screens) == {GIVEN_UG2}
        # the snapshot of the panel stays as it was
        assert host.panel.params_snapshot().ug2_filter is None

    def test_it_runs_at_the_screen_level_of_the_window(
            self, monkeypatch, el84) -> None:
        host = _host(el84, _stage(el84), with_screen=True,
                     level=SCREEN_LEVEL)
        (asked,) = self._run(monkeypatch, host)
        assert asked.ug2_filter == SCREEN_LEVEL

    def test_the_bias_found_is_set_under_the_limit_of_the_panel(
            self, monkeypatch, el84) -> None:
        host = _host(el84, _stage(el84, pa_max=9.5),
                     with_screen=True, level=SCREEN_LEVEL)
        (asked,) = self._run(monkeypatch, host)
        assert asked.pa_max == 9.5 and asked.pg2_max == 0.0
        host.panel.ug1_spin.setValue.assert_called_once_with(-6.4)

    def test_the_screen_is_held_to_the_limit_of_its_card(
            self, monkeypatch, el84) -> None:
        host = _host(el84, _stage(el84, pa_max=9.5, pg2_max=1.8),
                     with_screen=True, level=SCREEN_LEVEL)
        assert self._run(monkeypatch, host)[0].pg2_max == 1.8
        said = _said(monkeypatch)
        self._run(monkeypatch, host, found=None)
        assert said["text"] == t("msg.Auto_q_none_with_a_screen", pa="9.5", pg2="1.8")
        assert "9.5" in said["text"] and "1.8" in said["text"]

    def test_of_two_tubes_the_limits_of_both_are_named(self, monkeypatch, el84) -> None:
        host = _host(el84, _stage(el84, pa_max=25.0, pg2_max=8.0, pa_max_b=12.0, pg2_max_b=2.0),
                     with_screen=True, level=SCREEN_LEVEL)
        said = _said(monkeypatch)
        self._run(monkeypatch, host, found=None)
        assert said["text"] == t("msg.Auto_q_none_with_a_screen", pa="25 / 12", pg2="8 / 2")

    def test_no_bias_found_is_said(self, monkeypatch, el84, caplog) -> None:
        host = _host(el84, _stage(el84, pa_max=9.5),
                     with_screen=True, level=SCREEN_LEVEL)
        said = _said(monkeypatch)
        self._run(monkeypatch, host, found=None)
        assert said == {"title": t("amp.auto_q"),
                        "text": t("msg.Auto_q_none", pa="9.5")}
        assert "Auto Q: at no bias" in caplog.text
        host.panel.ug1_spin.setValue.assert_not_called()

    def test_without_a_voltage_it_refuses_and_says_why(
            self, monkeypatch, el84) -> None:
        host = _host(el84, _stage(el84), with_screen=False)
        said = _said(monkeypatch)
        asked = self._run(monkeypatch, host)
        assert said == {"title": t("amp.auto_q"),
                        "text": t("amp.Needs_Ug2_cancelled")}
        assert asked == []
        host.panel.ug1_spin.setValue.assert_not_called()


class TestTheOptimizer:

    def _run(self, monkeypatch: pytest.MonkeyPatch,
             host: AmplifierController) -> MagicMock:
        worker = MagicMock()
        monkeypatch.setattr(optimize_worker, "OptimizeWorker", worker)
        host.optimizer.run()
        return worker

    def test_it_runs_at_the_voltage_given(self, monkeypatch, el84) -> None:
        host = _host(el84, _stage(el84), with_screen=False,
                     given=GIVEN_UG2)
        worker = self._run(monkeypatch, host)
        assert worker.call_args.kwargs["ug2_filter"] == GIVEN_UG2
        assert worker.call_args.kwargs["model"] is not None

    def test_it_runs_at_the_screen_level_of_the_window(
            self, monkeypatch, el84) -> None:
        host = _host(el84, _stage(el84), with_screen=True,
                     level=SCREEN_LEVEL)
        worker = self._run(monkeypatch, host)
        assert worker.call_args.kwargs["ug2_filter"] == SCREEN_LEVEL

    def test_without_a_voltage_it_refuses_and_says_why(
            self, monkeypatch, el84) -> None:
        host = _host(el84, _stage(el84), with_screen=False)
        worker = self._run(monkeypatch, host)
        worker.assert_not_called()
        host.panel.optimizer.set_status.assert_called_with(
            t("amp.Needs_Ug2_cancelled"))

    def test_the_line_of_its_mode_builds_the_stage_at_the_level_of_the_stage(
            self, monkeypatch, el84) -> None:
        params = _stage(el84, circuit=CIRCUIT_PP, pp_matched=True,
                        ug2_filter=GIVEN_UG2)
        host = _host(el84, params, with_screen=False)
        screens = _screens_of_the_stage(monkeypatch, host)
        host.optimizer.mode_key(params)
        assert screens == [GIVEN_UG2]

    @pytest.mark.parametrize("with_screen, levels", [(True, [SCREEN_LEVEL]),
                                                     (False, None)])
    def test_it_sweeps_the_screen_levels_of_the_series(
            self, monkeypatch, el84, with_screen: bool,
            levels: Optional[List[float]]) -> None:
        """The levels its mode line names, by one rule."""
        host = _host(el84, _stage(el84), with_screen=with_screen,
                     level=SCREEN_LEVEL if with_screen else None,
                     given=None if with_screen else GIVEN_UG2)
        worker = self._run(monkeypatch, host)
        assert worker.call_args.kwargs["ug2_values"] == levels

    @pytest.mark.parametrize("series_id, level", [(0, SCREEN_LEVEL),
                                                  (1, OTHER_SCREEN_LEVEL)])
    def test_the_levels_are_those_of_the_series_analysed(self, el84, series_id: int,
                                                         level: float) -> None:
        """A series shown beside the one analysed is not swept: its levels
        are of another tube."""
        params = _stage(el84, series_id=series_id)
        host = _host(el84, params, with_screen=True)
        scan = _points(el84, with_screen=True)
        shown = [dict(point, ug2=OTHER_SCREEN_LEVEL, series_id=1)
                 for point in scan]
        host.stage.engine.set_data(scan + shown, series_labels={1: "shown"},
                                   srk=None, is_triode=False)
        assert host.stage.screen_levels(params) == [level]


class TestTheLineOfTheOptimizersMode:
    """The line says where the screen of a run stands — by the rule the
    run takes it by: the screen levels of the series; else the level of
    the stage, where the data or the model have a screen; else none. It
    said "Ug2 from data" of a series without screen readings run at the
    voltage the user gave."""

    @staticmethod
    def _key(monkeypatch: pytest.MonkeyPatch, el84, *, with_screen: bool,
             model: str, ub_swept: bool, ug2_range: bool,
             level: Optional[float] = None,
             given: Optional[float] = None, circuit: str = CIRCUIT_SE) -> str:
        sources = ([SOURCE_MEASUREMENTS] if model == "none"
                   else [MODEL_TYPE_KOREN])
        host = _host(el84, _stage(el84, sources=sources),
                     with_screen=with_screen, level=level, given=given)
        if model == TOPOLOGY_TRIODE:
            monkeypatch.setattr(host.stage, "model",
                                lambda params: SimpleNamespace(
                                    topology=TOPOLOGY_TRIODE))
        host.panel.optimizer_constraints.return_value = (
            OptimizerConstraints(
                circuit=circuit,
                ub_range=(EL84_UB - 50.0, EL84_UB + 50.0) if ub_swept else None,
                ug2_range=(200.0, 300.0) if ug2_range else None))
        return host.optimizer.mode_key(host.stage.as_analysed())

    @pytest.mark.parametrize("scene, key", [
        # on the measured curves
        (dict(with_screen=True, model=MODEL_TYPE_KOREN, ub_swept=False,
              ug2_range=False, level=SCREEN_LEVEL),
         "amp.opt_mode_measurements"),
        # every level of the list: the run sweeps the levels all the same
        (dict(with_screen=True, model=MODEL_TYPE_KOREN, ub_swept=False,
              ug2_range=False),
         "amp.opt_mode_measurements"),
        (dict(with_screen=False, model=MODEL_TYPE_KOREN, ub_swept=False,
              ug2_range=False, given=GIVEN_UG2),
         "amp.opt_mode_measurements_ug2_fixed"),
        (dict(with_screen=False, model=MODEL_TYPE_KOREN, ub_swept=False,
              ug2_range=False),
         "amp.opt_mode_measurements_no_screen"),
        (dict(with_screen=False, model="none", ub_swept=False,
              ug2_range=False, given=GIVEN_UG2),
         "amp.opt_mode_measurements_no_screen"),
        # on the model
        (dict(with_screen=True, model=MODEL_TYPE_KOREN, ub_swept=True,
              ug2_range=True, level=SCREEN_LEVEL),
         "amp.opt_mode_model"),
        (dict(with_screen=True, model=MODEL_TYPE_KOREN, ub_swept=True,
              ug2_range=False, level=SCREEN_LEVEL),
         "amp.opt_mode_model_ug2_fixed"),
        # ... which sweeps no range of a screen the data have no level of
        (dict(with_screen=False, model=MODEL_TYPE_KOREN, ub_swept=True,
              ug2_range=True, given=GIVEN_UG2),
         "amp.opt_mode_model_ug2_fixed"),
        (dict(with_screen=False, model=MODEL_TYPE_KOREN, ub_swept=True,
              ug2_range=False, given=GIVEN_UG2),
         "amp.opt_mode_model_ug2_fixed"),
        (dict(with_screen=False, model=MODEL_TYPE_KOREN, ub_swept=True,
              ug2_range=True),
         "amp.opt_mode_model_no_screen"),
        (dict(with_screen=True, model=TOPOLOGY_TRIODE, ub_swept=True,
              ug2_range=True, level=SCREEN_LEVEL),
         "amp.opt_mode_model_no_screen"),
        # ... at the one supply of the stage, whose bias sets the line of its load
        *[(dict(scene, circuit=circuit), key) for circuit in (CIRCUIT_SE_XFMR, CIRCUIT_CF) for scene, key in (
            (dict(with_screen=True, model=MODEL_TYPE_KOREN, ub_swept=False,
                  ug2_range=False, level=SCREEN_LEVEL),
             "amp.opt_mode_model_one_ub"),
            (dict(with_screen=False, model=MODEL_TYPE_KOREN, ub_swept=False,
                  ug2_range=False, given=GIVEN_UG2),
             "amp.opt_mode_model_one_ub_ug2_fixed"),
            (dict(with_screen=False, model=MODEL_TYPE_KOREN, ub_swept=False,
                  ug2_range=False),
             "amp.opt_mode_model_one_ub_no_screen"),
            (dict(with_screen=True, model=TOPOLOGY_TRIODE, ub_swept=False,
                  ug2_range=False, level=SCREEN_LEVEL),
             "amp.opt_mode_model_one_ub_no_screen"),
            (dict(with_screen=True, model=MODEL_TYPE_KOREN, ub_swept=True,
                  ug2_range=True, level=SCREEN_LEVEL),
             "amp.opt_mode_model"),
            (dict(with_screen=True, model="none", ub_swept=False,
                  ug2_range=False, level=SCREEN_LEVEL),
             "amp.opt_mode_measurements"))],
    ])
    def test_the_line_of_each_run(self, monkeypatch, el84,
                                  scene: Dict[str, Any], key: str) -> None:
        assert self._key(monkeypatch, el84, **scene) == key

    @pytest.mark.parametrize("ending, with_screen, given, tip", [
        ("", True, None, "amp.opt_ug2_range_curves_tip"),
        ("_ug2_fixed", False, GIVEN_UG2, "amp.opt_ug2_range_tied_tip"),
        ("_no_screen", False, None, "amp.no_screen_tip")])
    @pytest.mark.parametrize("of, circuit", [("measurements", CIRCUIT_SE), ("model_one_ub", CIRCUIT_CF)])
    def test_the_range_of_the_screen_says_why_it_does_not_act(
            self, monkeypatch, el84, of: str, circuit: str, ending: str, with_screen: bool, given, tip: str) -> None:
        """A run at one supply goes over the measured levels, whatever gives its
        figures, and leaves the range alone."""
        host = _host(el84, _stage(el84, sources=[MODEL_TYPE_KOREN]), with_screen=with_screen, level=None, given=given)
        host.panel.optimizer_constraints.return_value = OptimizerConstraints(circuit=circuit)
        host.optimizer.tell_the_mode(host.stage.as_analysed())
        (key,), told = host.panel.set_optimizer_mode.call_args
        assert key == f"amp.opt_mode_{of}{ending}"
        assert told["screen_range_off"] == (tip if with_screen or given or not host.stage.engine.has_screen(
            host.stage.as_analysed()) else "amp.opt_ug2_range_tied_tip")

    def test_the_panel_names_the_voltage(self, qapp) -> None:
        from app.amp_control_panel import AmpControlPanel
        panel = AmpControlPanel()
        try:
            panel.set_optimizer_mode("amp.opt_mode_measurements_ug2_fixed",
                                     ug2="300")
            assert panel.opt_mode_label.text() == t(
                "amp.opt_mode_measurements_ug2_fixed", ug2="300")
            assert "300" in panel.opt_mode_label.text()
        finally:
            panel.deleteLater()

    def test_the_window_hands_the_panel_the_voltage_of_the_stage(self, monkeypatch,
                                                                 window) -> None:
        window.amp_engine.set_data(
            [{"ua": 10.0 * (i + 1), "ug1": -2.0 * j, "ia": 0.5 * i + j,
              "ug2": SCREEN_LEVEL, "series_id": 0}
             for i in range(20) for j in range(6)],
            series_labels={}, srk=None, is_triode=False,
            series_models=None)
        monkeypatch.setattr(window.amplifier.stage, "level_of_the_list",
                            lambda: SCREEN_LEVEL)
        asked: List[Dict[str, Any]] = []
        monkeypatch.setattr(window.amp_control_panel, "set_optimizer_mode",
                            lambda key, **values: asked.append(values))
        window.amp_control_panel.settings_changed.emit()
        assert asked and asked[-1]["ug2"] == as_set(SCREEN_LEVEL)


class TestTheSourceOfTheExportedSchematic:
    """The schematic is of the stage the panel analyses: the dialog lists
    the current scan and stands on the series of the panel — unsaved, the
    scan had no label of its own and was left out, and with one series
    shown from Compare the export fitted that one."""

    def test_the_series_of_the_plots_hold_the_scan(self, window) -> None:
        manager = window.plot_mgr
        manager.points = (
            [{"ua": 100.0, "ug1": -2.0, "ia": 5.0, "series_id": 0}]
            + [{"ua": 100.0, "ug1": -2.0, "ia": 6.0, "series_id": 1}])
        manager.series_labels = {1: "shown"}
        assert set(manager.series_list()) == {0, 1}

    @pytest.mark.parametrize("chosen", [0, 1])
    def test_the_dialog_stands_on_the_series_given(
            self, qapp, chosen: int) -> None:
        from app.export_manager import SpiceExportDialog
        dialog = SpiceExportDialog(series_labels={0: "scan", 1: "shown"},
                                   source_sid=chosen)
        try:
            assert dialog.source_sid() == chosen
            assert not dialog.pp_tube_a_combo.isHidden()
        finally:
            dialog.deleteLater()

    def test_the_export_hands_the_dialog_its_series(self, monkeypatch) -> None:
        import app.exports.spice as spice
        given: Dict[str, Any] = {}

        class Dialog:
            def __init__(self, parent: Any = None, **kwargs: Any) -> None:
                given.update(kwargs)

            def exec(self) -> int:
                return int(spice.QDialog.DialogCode.Rejected.value)

        monkeypatch.setattr(spice, "SpiceExportDialog", Dialog)
        listed = {0: "scan", 1: "shown"}
        spice.export_spice(
            parent=None, points=[{"ua": 100.0, "ug1": -2.0, "ia": 5.0}],
            tube_type="EL84", series_labels=listed, source_sid=1)
        assert given["series_labels"] == listed
        assert given["source_sid"] == 1

    @pytest.mark.parametrize("series_id, source", [(1, 1), (None, 0)])
    def test_the_window_hands_the_series_of_the_panel(
            self, monkeypatch, el84, series_id: Optional[int],
            source: int) -> None:
        host = _host(el84, _stage(el84, series_id=series_id),
                     with_screen=True, level=SCREEN_LEVEL)
        exports = exports_of(host.stage.plots, stage=host.stage)
        listed = {0: "scan", 1: "shown"}
        host.stage.plots.series_topology = lambda sid: TOPOLOGY_PENTODE
        host.stage.plots.series_tube_type = lambda sid: "EL84"
        host.stage.plots.series_labels = {1: "shown"}
        host.stage.plots.series_list = lambda: listed
        host.stage.plots.series_models = {}
        host.stage.plots.series_model_parents = {}
        monkeypatch.setattr(host.stage, "half_swing", lambda params: None)
        exported: Dict[str, Any] = {}
        monkeypatch.setattr(plots_export, "export_spice",
                            lambda **kwargs: exported.update(kwargs))
        exports.spice()
        assert exported["series_labels"] == listed
        assert exported["source_sid"] == source


class TestTheExportedSchematic:

    def test_it_is_of_the_stage_the_window_analyses(
            self, monkeypatch, el84) -> None:
        host = _host(el84, _stage(el84), with_screen=True,
                     level=SCREEN_LEVEL)
        exports = exports_of(host.stage.plots, stage=host.stage)
        host.stage.plots.series_topology = lambda sid: TOPOLOGY_PENTODE
        host.stage.plots.series_tube_type = lambda sid: "EL84"
        host.stage.plots.series_labels = {}
        host.stage.plots.series_list = lambda: {}
        host.stage.plots.series_models = {}
        host.stage.plots.series_model_parents = {}
        asked: List[AmpParams] = []
        monkeypatch.setattr(host.stage, "half_swing",
                            lambda params: asked.append(params))
        real = plots_export.amp_schematic_params
        monkeypatch.setattr(plots_export, "amp_schematic_params",
                            lambda params, *found: asked.append(params)
                            or real(params, *found))
        exported: Dict[str, Any] = {}
        monkeypatch.setattr(plots_export, "export_spice",
                            lambda **kwargs: exported.update(kwargs))
        exports.spice()
        assert [params.ug2_filter for params in asked] == [SCREEN_LEVEL] * 2
        assert exported["amp_params"].ug2 == SCREEN_LEVEL
