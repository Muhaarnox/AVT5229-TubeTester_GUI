"""Runs from the button of the user to their end: the window, the thread of the
run and the tester, nothing between them replaced.

Each of these ways was tried by its pieces: what a thread says was handed to
the window by the test, a timer was called by its name. A connection lost
between two pieces that work was seen by none -- and it is the protection of a
Health test that ends with the voltages taken off.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List

import pytest

from app import health_run, workers
from app.hw_ownership import HW_BUSY_HEALTH, HW_BUSY_PREHEAT, HW_BUSY_SCAN, HW_BUSY_SRK
from app.main_window import MainWindow
from i18n_setup import t
from lm19.scan import runner
from lm19.scan.exceptions import PROTECTION_OF_THE_ANODE
from lm19.simulator.session import SimulatorSession
from lm19.simulator.tube import SpecimenSpec
from lm19.simulator.faults import COMM_FAULT_SILENCE, FaultInjection, UNTIL_CLEARED
from tests._at_the_window import (
    AT_REST, Questions, says_yes_after, stands, start_a_scan, start_a_short_scan,
)
from tests._sim_rig import wait_for, warm_up

pytestmark = pytest.mark.smoke_ui

TUBE = "EL84"
# How long a run may take to its end.
OVER_WITHIN_S = 20.0


def _start_srk(window: MainWindow) -> None:
    window.srk_repeats.setValue(50)
    window._measure_srk()


def _start_health(window: MainWindow) -> None:
    health = window.health_tab
    health.tube_combo.setCurrentText(TUBE)
    health.run.auto_preheat_cb.setChecked(False)
    health.run.quick_btn.click()


# (each until the tube is under voltage)
START: Dict[str, Callable[[MainWindow], None]] = {
    HW_BUSY_SCAN: start_a_scan, HW_BUSY_SRK: _start_srk, HW_BUSY_HEALTH: _start_health}


def _start(window: MainWindow, session: SimulatorSession, run: str) -> None:
    START[run](window)
    wait_for(lambda: stands(session)["Ua"] > 0)
    assert window._hw_busy_reason() == run


def _only_information(told: List[tuple]) -> List[tuple]:
    return [text for text in told if text[0] != "information"]


class TestTheVoltagesGoOffWithTheRun:
    """The window takes them off when it hears that a run has ended. Busy with its
    plots it heard of it six seconds later, and an EL84 stood at the last point
    of its scan meanwhile, at 13.6 W of 12."""

    THREAD: Dict[str, Callable[[MainWindow], workers.BaseWorker]] = {
        HW_BUSY_SCAN: lambda window: window.scan_ctrl.scan_worker, HW_BUSY_SRK: lambda window: window.srk.worker,
        HW_BUSY_HEALTH: lambda window: window.health_tab.worker}

    def _hears_nothing_till_it_is_over(self, window: MainWindow, tester: SimulatorSession, run: str) -> None:
        # (the loop of the window stands still for as long as that)
        assert self.THREAD[run](window).wait(int(1000 * OVER_WITHIN_S))
        assert (stands(tester)["Ua"], stands(tester)["Ug2"]) == (0, 0) and stands(tester)["Uh"] > 0
        assert window._hw_busy_reason() == run, "a run begun now would be under the reset this end asks for"

    @pytest.mark.timeout(2 * OVER_WITHIN_S)
    @pytest.mark.parametrize("run", START)
    def test_of_one_told_to_stop(self, window: MainWindow, tester: SimulatorSession, told: List[tuple], run: str) -> None:
        _start(window, tester, run)
        self.THREAD[run](window).stop()
        self._hears_nothing_till_it_is_over(window, tester, run)
        if run == HW_BUSY_HEALTH:
            window.stop_btn.click()     # (such a thread says nothing: it is the tab that knows)
        wait_for(lambda: window._hw_busy_reason() is None, OVER_WITHIN_S)

    @pytest.mark.timeout(2 * OVER_WITHIN_S)
    @pytest.mark.parametrize("fails", [False, True], ids=["to its last point", "broken off"])
    def test_of_a_scan(self, window: MainWindow, tester: SimulatorSession, told: List[tuple],
                       monkeypatch: pytest.MonkeyPatch, fails: bool) -> None:
        if fails:
            monkeypatch.setattr(runner._Run, "sum_up", lambda *_a: 1 / 0)
            says_yes_after(monkeypatch, lambda: None)       # (its points are kept)
        start_a_short_scan(window)
        self._hears_nothing_till_it_is_over(window, tester, HW_BUSY_SCAN)
        wait_for(lambda: window._hw_busy_reason() is None, OVER_WITHIN_S)


class TestAProtectionOfAHealthTest:

    def test_reaches_the_window_and_takes_the_voltages_off(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple],
            monkeypatch: pytest.MonkeyPatch) -> None:
        shown: List[Any] = []
        monkeypatch.setattr(health_run, "show_health_protection_dialog",
                            lambda _parent, payload: shown.append(payload))
        tester.insert(TUBE, SpecimenSpec("strong", gm_scale=2.5))
        warm_up(tester)
        window.warm_up.has_stood(*window._heater_fields(), 3600.0)
        _start_health(window)
        wait_for(lambda: bool(shown) or bool(told), OVER_WITHIN_S)
        assert [payload.kind for payload in shown] == [PROTECTION_OF_THE_ANODE] and told == []
        wait_for(lambda: window._hw_busy_reason() is None and stands(tester)["Ua"] == 0)
        assert stands(tester) == {**AT_REST, "Uh": 63}
        assert window.health_tab.run.quick_btn.isEnabled() and window.health_tab.result.measurement is None


class TestAHealthTestOfAColdTube:

    @pytest.mark.timeout(40)        # (the wait is on the clock of the wall)
    def test_warms_it_first_and_begins_by_itself(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple],
            monkeypatch: pytest.MonkeyPatch) -> None:
        """Its button is pressed once: the end of the warm-up is said by another
        thread, and it is a timer of the tab that begins the test then."""
        for name, seconds in (("_PREHEAT_RAMP_MIN_S", 0), ("_PREHEAT_RAMP_STEP_S", 0.05), ("_PREHEAT_COUNTDOWN_S", 0.05)):
            monkeypatch.setattr(workers, name, seconds)
        for heater in ("Uh", "Ih"):
            tester.device.set_raw(heater, 0)
        tester.device.advance(60.0)
        window.preheat_enabled.setChecked(True)
        window.preheat_seconds.setValue(window.preheat_seconds.minimum())
        health = window.health_tab
        health.tube_combo.setCurrentText(TUBE)
        health.run.auto_preheat_cb.setChecked(True)
        health.run.quick_btn.click()
        assert window._hw_busy_reason() == HW_BUSY_PREHEAT and health.waits_for_its_preheat
        wait_for(lambda: stands(tester)["Ua"] > 0, OVER_WITHIN_S)
        assert window._hw_busy_reason() == HW_BUSY_HEALTH and not health.waits_for_its_preheat
        assert stands(tester)["Uh"] == 63 and told == []


class TestStopAndDisconnect:

    @pytest.mark.parametrize("run, heater, uh", [
        *((run, "conn.Disconnect_heater_on", 63) for run in START),
        (HW_BUSY_SCAN, "conn.Heater_off_and_disconnect", 0)])
    def test_the_port_closes_by_itself_when_the_run_is_over(
            self, window: MainWindow, tester: SimulatorSession, questions: Questions, told: List[tuple],
            run: str, heater: str, uh: int) -> None:
        """... and the outputs are off: a timer asks for the end of the run.
        Of its heater the user is asked."""
        _start(window, tester, run)
        questions.answer = (t("conn.Busy_stop_disconnect"), t(heater))
        window._toggle_connection()
        assert window.conn_mgr.is_connected
        wait_for(lambda: not window.conn_mgr.is_connected, OVER_WITHIN_S)
        assert stands(tester) == {**AT_REST, "Uh": uh} and len(questions.asked) == 2
        assert _only_information(told) == [] and window.outputs_warning_label.isHidden()


class TestJustDisconnect:
    """The question says that the tester stays at its last point. Over a line
    that is silent, the end of a Health test waited for answers that did not
    come: the port stayed open, 250 V stood on the tube, and the top line was
    empty."""

    @pytest.mark.parametrize("silent", [True, False], ids=["a silent line", "a good one"])
    @pytest.mark.parametrize("run", START)
    def test_the_port_is_let_go_and_what_stays_on_is_named(
            self, window: MainWindow, tester: SimulatorSession, questions: Questions, told: List[tuple],
            run: str, silent: bool) -> None:
        _start(window, tester, run)
        if silent:
            tester.set_faults(FaultInjection(comm_fault=COMM_FAULT_SILENCE, comm_remaining=UNTIL_CLEARED))
        questions.answer = t("conn.Disconnect_only")
        window._toggle_connection()
        assert not window.conn_mgr.is_connected and stands(tester)["Ua"] > 0
        assert window.status_label.text() == t("conn.Disconnected")
        assert "Ua" in window.outputs_warning_label.text() and window.outputs_warning_label.isVisibleTo(window)


class TestTheEmergencyStop:

    @pytest.mark.parametrize("points", [2, 7, 19])
    def test_in_the_middle_of_a_curve_keeps_no_point_of_a_tube_that_is_off(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple], points: int) -> None:
        """The outputs go off on the thread of the window while the samples of
        a point are read on the other."""
        start_a_scan(window, points)
        window._on_reset_all_clicked()
        assert (stands(tester)["Ua"], stands(tester)["Ug2"]) == (0, 0)
        wait_for(lambda: not window._a_run_still_writes() and not window._second_pass_timer.isActive(), OVER_WITHIN_S)
        assert stands(tester) == {**AT_REST, "Uh": 0}
        kept = window.plot_mgr.scan_points()
        assert len(kept) >= points
        assert min(point["ua"] for point in kept) >= 48.0 and min(point["ug2"] for point in kept) >= 198.0
        assert _only_information(told) == []
        assert window.status_label.text() == t("conn.Emergency_stop")


class TestOneRunAfterAnother:
    """Stopped, and the next one started at once."""

    @pytest.mark.parametrize("first, second", [
        (HW_BUSY_HEALTH, HW_BUSY_SCAN), (HW_BUSY_SRK, HW_BUSY_SCAN), (HW_BUSY_SCAN, HW_BUSY_SRK),
        (HW_BUSY_SCAN, HW_BUSY_HEALTH)])
    def test_the_second_can_be_stopped_too(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple], first: str, second: str) -> None:
        for run in (first, second):
            _start(window, tester, run)
            assert window.stop_btn.isEnabled(), run
            window.stop_btn.click()
            wait_for(lambda: window._hw_busy_reason() is None and stands(tester)["Ua"] == 0, OVER_WITHIN_S)
            assert stands(tester) == {**AT_REST, "Uh": 63}
        assert _only_information(told) == []
