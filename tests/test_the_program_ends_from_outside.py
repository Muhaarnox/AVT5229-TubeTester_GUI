"""The program is ended, or put to sleep, from outside its window.

The tester holds what it was told last. Closed by its cross the window takes
everything off; Windows shut down or restarted, the console the program was
started from closed, the computer put to sleep left 250 V on the anode and the
screen and the heater on, and nobody at a dark screen to see it.
"""
from __future__ import annotations

import logging
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable, Iterator, List
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import SIGNAL
from PySide6.QtWidgets import QApplication

import app.main as main_module
from app import ends_from_outside, main_window_connection, main_window_scan
from app.ends_from_outside import EndsFromOutside
from app.main_window import MainWindow
from lm19.protocol import PARAM_AN, PARAM_UA, SET_PARAMS, KeptAtRest, WireTaken, encode_uh
from lm19.simulator.faults import COMM_FAULT_SILENCE, UNTIL_CLEARED, FaultInjection
from lm19.simulator.session import SimulatorSession
from tests._at_the_window import AT_REST, Questions, put_on, stands, start_a_scan
from tests._sim_rig import wait_for

pytestmark = [pytest.mark.smoke_ui, pytest.mark.timeout(60)]

# ── module local constants ──
EVERYTHING_OFF = {**AT_REST, "Uh": 0}
THE_WINDOW_CLOSED, THE_BREAK_KEY, CTRL_C = 2, 1, 0
SLEEPS, WAKES = 4, 18
WINDOWS_WAITS_S = 5.0
SIGNAL_OF_THE_SESSION = SIGNAL("commitDataRequest(QSessionManager&)")


@pytest.fixture
def ends(window: MainWindow, qapp: QApplication) -> Iterator[EndsFromOutside]:
    """As the program is put together (``app.main.main``)."""
    made = EndsFromOutside(qapp, is_on=window.something_is_on, stop=window.everything_goes_off,
                           by_the_wire=window.everything_off_by_the_wire)
    yield made
    made.let_go()
    made.deleteLater()


@pytest.fixture
def fed(window: MainWindow, tester: SimulatorSession) -> SimulatorSession:
    """An EL84 at its point, on its heater, and the window has read it."""
    put_on(tester, Uh=encode_uh(6.3), Ug1=730, Ug2=250, Ua=250)
    window._see_the_voltages(250, 250)
    return tester


def _loses_the_first_zero_of_the_anode(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> List[str]:
    """What is sent from now on, that zero with it."""
    link, sent = window.conn_mgr.client, []
    send = link.set_param

    def told(name: str, *value: Any, **more: Any) -> None:
        sent.append(name)
        if name != PARAM_UA or sent.count(PARAM_UA) > 1:
            send(name, *value, **more)

    monkeypatch.setattr(link, "set_param", told)
    return sent


def _on_a_thread_of_windows(call: Callable[[], Any]) -> List[Any]:
    said: List[Any] = []
    thread = threading.Thread(target=lambda: said.append(call()))
    thread.start()
    thread.join(WINDOWS_WAITS_S)
    assert said, "it does not come back: Windows waits a few seconds and kills the program"
    return said


class TestWindowsEndsTheSession:

    def test_the_program_hears_of_it(self, qapp: QApplication, ends: EndsFromOutside) -> None:
        signals = (SIGNAL_OF_THE_SESSION, SIGNAL("aboutToQuit()"))
        heard = [qapp.receivers(signal) for signal in signals]
        again = EndsFromOutside(qapp, is_on=lambda: False, stop=lambda: None, by_the_wire=lambda: None)
        assert [qapp.receivers(signal) for signal in signals] == [number + 1 for number in heard]
        again.let_go()
        again.deleteLater()

    def test_everything_goes_off_and_nobody_is_asked(
            self, window: MainWindow, fed: SimulatorSession, ends: EndsFromOutside,
            questions: Questions, told: List[tuple]) -> None:
        ends._the_session_ends()
        assert stands(fed) == EVERYTHING_OFF
        assert questions.asked == [] and told == []

    def test_a_zero_lost_on_the_way_is_sent_again(
            self, window: MainWindow, fed: SimulatorSession, ends: EndsFromOutside,
            questions: Questions, told: List[tuple], monkeypatch: pytest.MonkeyPatch) -> None:
        """There is nobody to press the button once more: not looked after, the
        250 V of the anode stood on in an empty room."""
        sent = _loses_the_first_zero_of_the_anode(window, monkeypatch)
        ends._the_session_ends()
        assert sent.count(PARAM_UA) > 1 and stands(fed) == EVERYTHING_OFF
        assert questions.asked == [] and told == []

    def test_nor_over_a_tester_that_does_not_answer(
            self, window: MainWindow, fed: SimulatorSession, ends: EndsFromOutside,
            questions: Questions, told: List[tuple], monkeypatch: pytest.MonkeyPatch) -> None:
        """A box would stand there until the program is killed, and the zeros
        behind it."""
        monkeypatch.setattr(window, "_emergency_zero_outputs", lambda *_a, **_k: ["Ua"])
        ends._the_session_ends()
        assert questions.asked == [] and told == []
        assert window._emergency_lock

    def test_a_scan_puts_nothing_back(
            self, window: MainWindow, tester: SimulatorSession, ends: EndsFromOutside, told: List[tuple]) -> None:
        start_a_scan(window)
        ends._the_session_ends()
        assert stands(tester) == EVERYTHING_OFF
        wait_for(lambda: not window._a_run_still_writes(), 8.0)
        assert stands(tester) == EVERYTHING_OFF

    @pytest.mark.parametrize("over", ["a heater", "a scan"])
    def test_the_window_closes_after_it_without_a_question(
            self, window: MainWindow, fed: SimulatorSession, ends: EndsFromOutside,
            questions: Questions, told: List[tuple], over: str) -> None:
        """Then the windows of the program are closed, and the question about
        the heater, or about the run, stood until the program was killed."""
        if over == "a scan":
            start_a_scan(window)
        ends._the_session_ends()
        assert window._may_close() and questions.asked == []

    @pytest.mark.parametrize("over", ["a scan", "its S/R/K"])
    def test_the_points_of_a_scan_are_saved_before_windows_is_answered(
            self, window: MainWindow, tester: SimulatorSession, ends: EndsFromOutside,
            questions: Questions, told: List[tuple], monkeypatch: pytest.MonkeyPatch, over: str) -> None:
        """Nothing is heard of the program after it. The box that sums up a
        scan cut short held the answer up until Windows killed the program."""
        saved: List[int] = []
        monkeypatch.setattr(main_window_scan, "save_measurement",
                            lambda _tube, _id, measurement: saved.append(len(measurement["points"])))
        if over == "a scan":
            start_a_scan(window)
        else:
            window.srk_measure_separately.setChecked(True)
            start_a_scan(window)
            wait_for(lambda: window.srk.worker is not None and window.srk.worker.isRunning(), 20.0)
        assert saved == []
        # (it has not ended by the time the voltages are off)
        monkeypatch.setattr(window, "_a_run_still_writes", lambda: True)
        ends._the_session_ends()
        assert saved == [len(window.scan_ctrl.points_of_the_run)] and saved[0] >= 2
        assert questions.asked == [] and told == []
        assert not window._lets_the_tester_be

    def test_without_a_port_there_is_nothing_to_do(
            self, window: MainWindow, ends: EndsFromOutside) -> None:
        ends._the_session_ends()
        assert not window._emergency_lock


class TestTheConsoleIsClosed:

    @pytest.mark.parametrize("what", [THE_WINDOW_CLOSED, THE_BREAK_KEY])
    def test_everything_goes_off_by_the_wire(
            self, window: MainWindow, fed: SimulatorSession, ends: EndsFromOutside, what: int) -> None:
        # (zero: what comes after ends the program)
        assert _on_a_thread_of_windows(lambda: ends._the_console_says(what)) == [0]
        assert stands(fed) == EVERYTHING_OFF
        # ... and stays so whoever sends next, the bias of the grid as well
        for name in SET_PARAMS - {PARAM_AN}:
            with pytest.raises(KeptAtRest):
                window.client.set_param(name, 5)
        assert stands(fed) == EVERYTHING_OFF

    def test_a_zero_lost_on_the_way_is_sent_again(
            self, window: MainWindow, fed: SimulatorSession, ends: EndsFromOutside,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """The window goes with the console: nobody comes after."""
        sent = _loses_the_first_zero_of_the_anode(window, monkeypatch)
        _on_a_thread_of_windows(lambda: ends._the_console_says(THE_WINDOW_CLOSED))
        assert sent.count(PARAM_UA) == 2 and stands(fed) == EVERYTHING_OFF

    def test_a_silent_tester_does_not_hold_windows_up(
            self, window: MainWindow, fed: SimulatorSession, ends: EndsFromOutside) -> None:
        """What does not answer of one output is not asked of the others."""
        fed.set_faults(FaultInjection(comm_fault=COMM_FAULT_SILENCE, comm_remaining=UNTIL_CLEARED))
        began = time.monotonic()
        _on_a_thread_of_windows(lambda: ends._the_console_says(THE_WINDOW_CLOSED))
        assert time.monotonic() - began < WINDOWS_WAITS_S / 2
        assert stands(fed) == EVERYTHING_OFF        # (it hears all the same)

    def test_a_scan_puts_nothing_back(
            self, window: MainWindow, tester: SimulatorSession, ends: EndsFromOutside,
            questions: Questions, told: List[tuple]) -> None:
        """Its thread goes on until the program is killed, a second or two."""
        start_a_scan(window)
        _on_a_thread_of_windows(lambda: ends._the_console_says(THE_WINDOW_CLOSED))
        with pytest.raises(KeptAtRest):
            window.client.set_param(PARAM_UA, 200)
        # (the scan has tried, too: it ends with the points it has. It asked
        # whether to go on, and told the user to look at the cable)
        wait_for(lambda: not window._a_run_still_writes(), 8.0)
        assert questions.asked == [] and stands(tester) == EVERYTHING_OFF

    def test_the_window_at_the_wire_lets_go_of_it(
            self, window: MainWindow, fed: SimulatorSession, ends: EndsFromOutside) -> None:
        """Closed while "Apply all" was sent - or the emergency stop itself - the
        console had the wire refused in a tenth of a millisecond, and 250 V
        stayed on the tube."""
        said: List[Any] = []
        of_windows = threading.Thread(target=lambda: said.append(ends._the_console_says(THE_WINDOW_CLOSED)))
        pushed_aside = 0
        with window.client.goes_first():
            window.client.ask_setpoint(PARAM_UA)
            of_windows.start()
            until = time.monotonic() + 5.0
            while of_windows.is_alive() and time.monotonic() < until:
                try:
                    window.client.ask_setpoint(PARAM_UA)
                except WireTaken:
                    pushed_aside += 1
                    time.sleep(0.001)
        assert said == [0] and pushed_aside
        assert stands(fed) == EVERYTHING_OFF

    def test_the_stop_of_the_window_comes_after_it(
            self, window: MainWindow, fed: SimulatorSession, monkeypatch: pytest.MonkeyPatch) -> None:
        """Pushed aside by the thread of Windows it was a program error."""
        real, aside = main_window_connection.zero_outputs, [WireTaken(), WireTaken()]

        def zeroed(*args: Any, **how: Any) -> Any:
            if aside:
                raise aside.pop()
            return real(*args, **how)

        monkeypatch.setattr(main_window_connection, "zero_outputs", zeroed)
        assert window._emergency_zero_outputs(confirm=True) == [] and aside == []
        assert stands(fed) == EVERYTHING_OFF

    def test_the_reset_of_the_manual_tab_has_reached_nothing(
            self, window: MainWindow, fed: SimulatorSession, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("app.manual_tab.zero_outputs", MagicMock(side_effect=WireTaken()))
        outcome = window.manual_tab._zeroed(window.client, reset_heater=True)
        assert not outcome.complete and {"Ua", "Ug2", "Uh"} <= set(outcome.failed)

    def test_and_does_not_wait_for_it_for_ever(
            self, window: MainWindow, fed: SimulatorSession, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(main_window_connection, "zero_outputs", MagicMock(side_effect=WireTaken()))
        monkeypatch.setattr(main_window_connection, "_BEHIND_WINDOWS_S", 0.05)
        assert set(window._emergency_zero_outputs(confirm=True)) >= {"Ua", "Ug2"}

    def test_the_key_that_copies_ends_nothing(
            self, fed: SimulatorSession, ends: EndsFromOutside) -> None:
        before = stands(fed)
        assert ends._the_console_says(CTRL_C) == 0
        assert stands(fed) == before


class TestTheComputerFallsAsleep:

    def test_over_a_voltage_everything_goes_off_and_the_window_says_so(
            self, window: MainWindow, fed: SimulatorSession, ends: EndsFromOutside) -> None:
        _on_a_thread_of_windows(lambda: ends._the_power_says(None, SLEEPS, None))
        assert stands(fed) == EVERYTHING_OFF
        assert not window._emergency_lock       # (the window is asleep as well)
        wait_for(lambda: window._emergency_lock, 3.0)

    def test_also_when_nobody_can_say_whether_there_is_one(
            self, qapp: QApplication) -> None:
        taken_off = MagicMock()
        ends = EndsFromOutside(qapp, is_on=MagicMock(side_effect=RuntimeError("deleted")),
                               stop=MagicMock(), by_the_wire=taken_off)
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr("sys.excepthook", lambda *_said: None)
            ends._the_power_says(None, SLEEPS, None)
        ends.let_go()
        ends.deleteLater()
        taken_off.assert_called_once_with()

    def test_over_a_tester_at_rest_nothing_changes(
            self, window: MainWindow, tester: SimulatorSession, ends: EndsFromOutside) -> None:
        """A program left open for the night is to be found as it was."""
        put_on(tester, Uh=encode_uh(6.3))
        before = stands(tester)
        for what in (SLEEPS, WAKES):
            ends._the_power_says(None, what, None)
        QApplication.processEvents()
        assert stands(tester) == before and not window._emergency_lock

    def test_waking_up_takes_nothing_off(self, fed: SimulatorSession, ends: EndsFromOutside) -> None:
        before = stands(fed)
        ends._the_power_says(None, WAKES, None)
        assert stands(fed) == before


class TestItDoesNotFallAsleepByItself:

    def test_windows_is_told_in_its_own_words(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Until it is taken back (0x80000000) the system is needed (1)."""
        told: List[tuple] = []
        monkeypatch.setattr(ends_from_outside.ctypes, "WinDLL", lambda library: SimpleNamespace(
            SetThreadExecutionState=lambda state: told.append((library, state.value))))
        ends_from_outside._keep_awake(True)
        ends_from_outside._keep_awake(False)
        assert told == [("kernel32", 0x80000001), ("kernel32", 0x80000000)]

    def test_while_a_voltage_stands(self, qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
        asked: List[bool] = []
        monkeypatch.setattr(ends_from_outside, "_keep_awake", asked.append)
        on = [False]
        ends = EndsFromOutside(qapp, is_on=lambda: on[0], stop=lambda: None, by_the_wire=lambda: None)
        assert ends._looks.isActive()
        for on[0] in (False, True, True, False, False, True):
            ends._looks.timeout.emit()
        assert asked == [True, False, True]
        # (nor is it left so when the program is closed)
        ends.let_go()
        ends.deleteLater()
        assert asked == [True, False, True, False] and not ends._looks.isActive()


class TestTheProgram:

    def test_is_put_together_with_it(self, window: MainWindow, qapp: QApplication,
                                     monkeypatch: pytest.MonkeyPatch) -> None:
        made = MagicMock()
        monkeypatch.setattr(main_module, "EndsFromOutside", made)
        monkeypatch.setattr(main_module, "MainWindow", lambda: window)
        monkeypatch.setattr(main_module, "QApplication", lambda _argv: qapp)
        for name in ("UnexpectedErrors", "StopInReach", "configure_application", "translate_qt"):
            monkeypatch.setattr(main_module, name, MagicMock())
        monkeypatch.setattr(main_module, "_setup_logging", lambda: "")
        monkeypatch.setattr(QApplication, "exec", lambda *_args: 0)
        assert main_module.main() == 0
        made.assert_called_once_with(
            qapp, is_on=window.something_is_on, stop=window.everything_goes_off,
            by_the_wire=window.everything_off_by_the_wire)

    def test_windows_agrees_to_tell_it(self, qapp: QApplication, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING, logger=ends_from_outside.__name__):
            made = EndsFromOutside(qapp, is_on=lambda: False, stop=lambda: None, by_the_wire=lambda: None)
        assert caplog.records == [] and len(made._take_back) == 2
        # ... and to be let go of
        assert [bool(taken()) for taken in made._take_back] == [True, False]
        made._take_back.clear()
        made.let_go()
        made.deleteLater()
