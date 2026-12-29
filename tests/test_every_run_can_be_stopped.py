"""A run that stands the tube under voltage can be stopped, and stops when its
heater is.

"Stop" did nothing to an S/R/K measurement, and after a scan it was grey while
one went on: ten repeats of a sweep are minutes under voltage, with the
emergency stop for the only way out. And "Stop" of the preheat, pressed in the
middle of a scan, took the outputs off and left the scan going: it put 300 V
on the tube again, whose heater was going out.
"""
from __future__ import annotations

import ast
import time
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple
from unittest.mock import MagicMock, patch

import pytest
from PySide6.QtWidgets import QMessageBox

from app.hw_ownership import (
    HW_BUSY_HEALTH,
    HW_BUSY_LABEL_KEYS,
    HW_BUSY_PREHEAT,
    HW_BUSY_SCAN,
    HW_BUSY_SRK,
)
from app.main_window import MainWindow
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.config import find_lamp, load_lamps
from lm19.constants import TOPOLOGY_PENTODE
from lm19.health import run_health_test
from lm19.health_refs import REFERENCE_KIND_DATASHEET
from lm19.health_tester import HealthRun, Stands
from lm19.protocol import encode_ug1
from lm19.safe_reset import ALL_OUTPUTS, HV_OUTPUTS, outputs_to_reset
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from tests._fake_device import HoldsWhatItIsTold
from tests._sim_rig import open_link, time_passes, wait_for, window_on_a_tester
from tests._source_cache import files, tree

# (every dialog that only tells)

pytestmark = pytest.mark.smoke_ui


@pytest.fixture
def tester(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> Iterator[SimulatorSession]:
    for kind in ("critical", "warning", "information"):
        monkeypatch.setattr(QMessageBox, kind, staticmethod(lambda *_a, **_k: None))
    with window_on_a_tester(window) as session:
        yield session


def _at_rest(session: SimulatorSession) -> bool:
    return all(session.device._setpoint[name] == 0 for name in ("Ua", "Ug2"))


def _over(window: MainWindow, session: SimulatorSession) -> bool:
    """Nobody drives the tester, and the reset the run asked for has run."""
    return window._hw_busy_reason() is None and _at_rest(session)


class TestAnSRKMeasurement:

    def test_is_stopped_by_the_stop_button_of_a_scan(
            self, window: MainWindow, tester: SimulatorSession) -> None:
        window.srk_repeats.setValue(50)
        window._measure_srk()
        assert window._hw_busy_reason() == HW_BUSY_SRK
        assert window.stop_btn.isEnabled() and not window.measure_srk_btn.isEnabled()
        wait_for(lambda: tester.device._setpoint["Ua"] > 0)
        window.stop_btn.click()
        wait_for(lambda: _over(window, tester))
        assert tester.device._setpoint["Uh"] == 63
        assert t("srk.Stopped") in window.srk_label.text()
        assert window.stop_btn.isEnabled() and window.measure_srk_btn.isEnabled()
        assert window.srk.srk_results == []

    def test_the_one_after_a_scan(self, window: MainWindow) -> None:
        """The scan is over for the window, and its stop button was grey."""
        window.srk.measure_btn_enabled.emit(False)
        assert window.stop_btn.isEnabled()
        worker = window.srk.worker = MagicMock()
        window.scan_ctrl.stop_scan = MagicMock()
        window._stop_scan()
        worker.stop.assert_called_once_with()
        window.scan_ctrl.stop_scan.assert_not_called()
        window.srk.worker = None

    def test_a_scan_is_stopped_as_ever(self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        """... with the worker of an S/R/K long over standing beside it."""
        monkeypatch.setattr(window, "_hw_busy_reason", lambda exclude="": HW_BUSY_SCAN)
        window.srk.worker = MagicMock(isRunning=lambda: False)
        window.scan_ctrl.stop_scan = MagicMock()
        window._stop_scan()
        window.srk.worker.stop.assert_not_called()
        window.scan_ctrl.stop_scan.assert_called_once_with()
        window.srk.worker = None

    @pytest.mark.parametrize("busy", sorted(HW_BUSY_LABEL_KEYS) + [None])
    def test_nobody_takes_the_stop_button_away(self, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
                                               busy: Optional[str]) -> None:
        """Grey after a scan, it could not stop the Health test that came
        next, though its hint says that it does."""
        monkeypatch.setattr(window, "_hw_busy_reason", lambda exclude="": busy)
        for tell in (window._set_write_controls_locked, window.srk.measure_btn_enabled.emit):
            for state in (True, False):
                tell(state)
                assert window.stop_btn.isEnabled() and window.preheat_stop_btn.isEnabled()


class TestAHealthTest:

    def test_is_stopped_by_the_stop_button_of_the_window(
            self, window: MainWindow, tester: SimulatorSession, monkeypatch: pytest.MonkeyPatch) -> None:
        """The button was there to be pressed, and did nothing."""
        health = window.health_tab
        health.tube_combo.setCurrentText("EL84")
        health.run.auto_preheat_cb.setChecked(False)
        health.run.quick_btn.click()
        wait_for(lambda: tester.device._setpoint["Ua"] > 0)
        assert window._hw_busy_reason() == HW_BUSY_HEALTH and window.stop_btn.isEnabled()
        window.stop_btn.click()
        wait_for(lambda: _over(window, tester))
        assert tester.device._setpoint["Uh"] == 63          # (its heater stays on)
        wait_for(lambda: health.run.progress_label.text() == t("health.Stopped_keep_heater"))
        assert health.run.quick_btn.isEnabled() and health.result.measurement is None

    def test_and_so_is_one_that_waits_for_its_preheat(
            self, window: MainWindow, tester: SimulatorSession) -> None:
        """It began by itself eight seconds after the button: 250 V."""
        health = window.health_tab
        health.tube_combo.setCurrentText("EL84")
        health.run.auto_preheat_cb.setChecked(True)
        window.preheat_enabled.setChecked(True)
        for name in ("Uh", "Ih"):          # (a cold tube: it is heated first)
            tester.device.set_raw(name, 0)
        tester.device.advance(60.0)
        health.run.quick_btn.click()
        assert health.waits_for_its_preheat
        assert window._hw_busy_reason() == HW_BUSY_PREHEAT and window.stop_btn.isEnabled()
        window.stop_btn.click()
        assert not health.waits_for_its_preheat
        wait_for(lambda: health.run.progress_label.text() == t("health.Stopped_keep_heater"))
        health.run._look_at_the_preheat()               # (as its timer would)
        assert tester.device._setpoint["Ua"] == 0 and health.run.worker is None

    @pytest.mark.parametrize("measures", [False, True], ids=["waits for its preheat", "measures"])
    def test_an_emergency_stop_over_it_holds_its_button(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple], measures: bool) -> None:
        """The stop ends the test, and the end of a test opened the button: so
        did its thread that ended a moment later, and the plan judged anew."""
        health = window.health_tab
        health.tube_combo.setCurrentText("EL84")
        health.run.auto_preheat_cb.setChecked(not measures)
        window.preheat_enabled.setChecked(True)
        if not measures:                    # (a cold tube: it is heated first)
            for name in ("Uh", "Ih"):
                tester.device.set_raw(name, 0)
            tester.device.advance(60.0)
        health.run.quick_btn.click()
        wait_for(lambda: tester.device._setpoint["Ua"] > 0 if measures else health.waits_for_its_preheat)
        window._on_reset_all_clicked()
        wait_for(lambda: not health.waits_for_its_preheat and health.run.worker is None
                 and window._hw_busy_reason() is None)
        assert not health.run.quick_btn.isEnabled()
        health.plan.ug1_target.setValue(-8.0)
        assert not health.run.quick_btn.isEnabled()
        # ... till the tester is connected anew
        window._end_the_emergency()
        window._set_write_controls_locked(False)
        assert health.run.quick_btn.isEnabled()

    def test_a_scan_goes_before_it(self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        stopped: List[str] = []
        monkeypatch.setattr(window.health_tab, "_stop_keep_heater", lambda: stopped.append("health"))
        window.scan_ctrl.stop_scan = lambda: stopped.append("scan")
        for busy in (HW_BUSY_SCAN, HW_BUSY_HEALTH):
            monkeypatch.setattr(window, "_hw_busy_reason", lambda exclude="", busy=busy: busy)
            window._stop_scan()
        assert stopped == ["scan", "health"]

    def test_with_nothing_to_stop_it_says_which_button_takes_a_voltage_off(self, window: MainWindow) -> None:
        window.scan_ctrl.stop_scan = MagicMock()
        window._stop_scan()
        window.scan_ctrl.stop_scan.assert_not_called()
        assert window.status_label.text() == t("conn.Nothing_to_stop", button=t("conn.Reset_all"))


class TestTheHeaterStoppedUnderARun:

    def _start(self, window: MainWindow, tester: SimulatorSession, run: str) -> None:
        if run == HW_BUSY_SRK:
            window.srk_repeats.setValue(50)
            window._measure_srk()
        else:
            for name, value in (("ua_start", 50), ("ua_stop", 250), ("ua_step", 10), ("ug1_start", -14),
                                ("ug1_stop", -8), ("ug1_step", 2), ("ug2_start", 200), ("ug2_stop", 200)):
                getattr(window, name).setValue(value)
            window._run_scan()
        wait_for(lambda: tester.device._setpoint["Ua"] > 0)
        assert window._hw_busy_reason() == run

    @pytest.mark.parametrize("run", [HW_BUSY_SCAN, HW_BUSY_SRK])
    def test_ends_it_and_nothing_comes_back(self, window: MainWindow, tester: SimulatorSession, run: str) -> None:
        self._start(window, tester, run)
        told: List[tuple] = []
        take = tester.device.set_raw
        tester.device.set_raw = lambda channel, raw: (told.append((channel, raw)), take(channel, raw))[1]
        window.preheat_stop_btn.click()
        wait_for(lambda: _over(window, tester) and tester.device._setpoint["Uh"] == 0)
        off = told.index(("Uh", 0))                     # the heater goes last
        assert all(raw == 0 for channel, raw in told[off:] if channel != "Ug1")
        assert not window._heater_goes_with_the_run

    def test_nor_does_one_of_the_next_session_take_it(self, window: MainWindow) -> None:
        """"Just disconnect" over the run that was to take the heater with it:
        the S/R/K of the next connection switched a heater off."""
        window._heater_goes_with_the_run = True
        window._on_disconnected()
        assert not window._heater_goes_with_the_run

    @pytest.mark.parametrize("run", [HW_BUSY_SCAN, HW_BUSY_SRK])
    @pytest.mark.parametrize("button, uh", [("stop_btn", 63), ("stop_all_btn", 0)])
    def test_the_stop_of_the_health_tab_is_that_of_the_run(
            self, window: MainWindow, tester: SimulatorSession, run: str, button: str, uh: int) -> None:
        """It took the outputs off under a scan that went on: 0 V for the better
        part of a second, and 250 again."""
        self._start(window, tester, run)
        getattr(window.health_tab.run, button).click()
        wait_for(lambda: _over(window, tester) and tester.device._setpoint["Uh"] == uh)
        time_passes(1.0, lambda: tester.device._setpoint["Ua"] == 0 and window._hw_busy_reason() is None)
        if run == HW_BUSY_SRK:
            # (and no failure of it, for the outputs taken off under it)
            assert t("srk.Stopped") in window.srk_label.text()

    def test_the_next_run_keeps_its_heater(self, window: MainWindow, tester: SimulatorSession) -> None:
        self._start(window, tester, HW_BUSY_SCAN)
        window.preheat_stop_btn.click()
        wait_for(lambda: _over(window, tester) and tester.device._setpoint["Uh"] == 0)
        tester.device.set_raw("Uh", 63)
        asked: List[Any] = []
        window.scan_ctrl.reset_outputs = lambda _client, heater, order=None: asked.append(
            outputs_to_reset(heater, order))
        window._reset_outputs_after_scan(reset_heater=False)
        assert asked == [HV_OUTPUTS]

    def test_a_health_test_is_stopped_by_its_own_tab(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        """It brings the heater back by itself while it winds down: the stop
        of the tab that turns the heater off knows that."""
        monkeypatch.setattr(window, "_hw_busy_reason", lambda exclude="": HW_BUSY_HEALTH)
        stopped, asked = [], []
        monkeypatch.setattr(window.health_tab, "_stop_and_heater_off", lambda: stopped.append(True))
        window.scan_ctrl.reset_outputs = lambda _client, heater, order=None: asked.append(heater)
        window.conn_mgr._client = HoldsWhatItIsTold()
        window._stop_preheat()
        window.conn_mgr._client = None
        assert stopped == [True] and asked == []

    def test_with_nobody_measuring_the_outputs_go_at_once(self, window: MainWindow) -> None:
        asked: List[Any] = []
        window.scan_ctrl.reset_outputs = lambda _client, heater, order=None: asked.append(
            outputs_to_reset(heater, order))
        window.conn_mgr._client = HoldsWhatItIsTold()
        window._stop_preheat()
        window.conn_mgr._client = None
        assert asked == [ALL_OUTPUTS]


# ── the parts of a run ─────────────────────────────────────────────────

# where the runs live: what the window calls on its own thread has no stop
RUNS = (*files("lm19"), "app/workers.py", "app/srk_widget.py")


def _heard_at(modules: Dict[str, ast.Module]) -> Dict[str, Optional[int]]:
    """Every function that can be told to stop (a callback, not the end of a
    range), and the place of it among the arguments; None: by name alone."""
    heard: Dict[str, Optional[int]] = {}
    for module in modules.values():
        for function in (f for f in ast.walk(module) if isinstance(f, ast.FunctionDef)):
            placed = [*function.args.posonlyargs, *function.args.args]
            for arg in (*placed, *function.args.kwonlyargs):
                if arg.arg == "stop" and "Callable" in ast.unparse(arg.annotation or ast.Constant("")):
                    heard[function.name] = placed.index(arg) if arg in placed else None
    heard.pop("__init__", None)
    return heard


def _left_deaf(modules: Dict[str, ast.Module]) -> Set[Tuple[str, str, str]]:
    """The calls that do not hand the stop on: module, who calls, whom."""
    heard = _heard_at(modules)
    deaf: Set[Tuple[str, str, str]] = set()
    for rel, module in modules.items():
        for function in (f for f in ast.walk(module) if isinstance(f, ast.FunctionDef)):
            for call in (c for c in ast.walk(function) if isinstance(c, ast.Call)):
                name = getattr(call.func, "id", getattr(call.func, "attr", ""))
                if name not in heard:
                    continue
                at = heard[name]
                given = [k.value for k in call.keywords if k.arg == "stop"] + (
                    call.args[at:at + 1] if at is not None else [])
                if not given or ast.unparse(given[0]) == "None":
                    deaf.add((rel, function.name, name))
    return deaf


class TestWhoeverCanBeStoppedIsHandedTheStop:
    """By whoever calls it. The half second in which a Health test brought the
    anode and the screen back was deaf to the emergency stop: the 250 V it had
    taken off came back for two."""

    def test_by_everybody(self) -> None:
        assert _left_deaf({rel: tree(rel) for rel in RUNS}) == set()

    def test_a_health_test_hears_it_while_its_grid_closes(self) -> None:
        """Five seconds of its beginning over a tube left at its point by hand:
        "Stop" held the window for two, and the port could not be closed. (The
        bias that shuts the tube at the end is not to be cut short.)"""
        asked: List[Any] = []
        cfg, calibration = AppConfig(), CalibrationData()
        for as_it_begins in (True, False):
            tester = HoldsWhatItIsTold()
            run = HealthRun(tester, cfg, calibration, find_lamp(load_lamps(), "EL84"), "L1", TOPOLOGY_PENTODE,
                            Stands(ua=0.0, ug1=-7.3, ug2=0.0), None, lambda: False)
            with patch("lm19.health_tester._set_param_with_settle", side_effect=lambda *a, **k: (
                    asked.append(k["stop"]), -24.0)[1]):
                run.lock_the_grid(as_it_begins=as_it_begins)
            assert (asked[-1] is run.stop) is as_it_begins and (asked[-1] is None) is not as_it_begins

    def test_the_whole_test_ends_with_it(self) -> None:
        session, lamp = SimulatorSession(), find_lamp(load_lamps(), "EL84")
        with virtual_timebase(session) as clock:
            link = open_link(session, "EL84", "L1")
            for name, value in (("Ug1", encode_ug1(-7.3)), ("Ua", 250), ("Ug2", 250)):
                session.device.set_raw(name, value)
            time.sleep(5.0)
            began = clock.now
            with pytest.raises(RuntimeError):
                run_health_test(link, lamp, AppConfig(), CalibrationData(), "L1", "", REFERENCE_KIND_DATASHEET,
                                stop=lambda: clock.now > began + 1.5)
            # (what is under way when it is told goes to its end: an exchange or two)
            assert clock.now - began < 2.5

    def test_the_parts_are_found(self) -> None:
        heard = _heard_at({rel: tree(rel) for rel in RUNS})
        assert {"run_scan", "run_health_test", "measure_srk", "fit_zone_to_limits", "_heater_it_stands_on",
                "_set_an_with_readback", "_set_param_with_settle", "put_on_anode", "command_heater"} <= set(heard)
        assert "_frange" not in heard

    @pytest.mark.parametrize("call, deaf", [
        ("part(a, stop)", False), ("part(a, stop=stop)", False), ("part(a, lambda: self.over)", False),
        ("part(a)", True), ("part(a, None)", True), ("part(a, stop=None)", True),
        ("named(stop=stop)", False), ("named()", True)])
    def test_a_call_without_it_is_seen(self, call: str, deaf: bool) -> None:
        module = ast.parse(
            "def part(a, stop: Optional[Callable[[], bool]] = None): pass\n"
            "def named(*, stop: Optional[Callable[[], bool]] = None): pass\n"
            f"def run(a, stop):\n    {call}\n")
        assert bool(_left_deaf({"m": module})) is deaf
