"""Whatever ends a Health test, the tab is left out of it.

A result, a failure, a tripped protection, either Stop button, the
emergency stop of the window, a start the tester did not answer, a preheat
that failed or never finished: after each of them nothing is waited for,
the next test can be started, and what a stopped worker still says is not
shown as a test in progress.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

import pytest
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QLineEdit,
    QMessageBox,
    QTableWidgetItem,
    QWidget,
)
from serial import SerialException


import app.health_stop as health_stop
from app import health_references, health_run, health_tab as health_tab_module
from app import workers
from app.health_heater import HeaterStands
from app.health_tab import HealthTab
from app.main_window import MainWindow
from app.trip_words import why_nothing_is_read
from i18n_setup import t
from lm19.calibration import CalibrationData
from lm19.config import find_lamp, load_lamps
from lm19.constants import SIMULATED_PORT, TOPOLOGY_PENTODE
from lm19.protocol import LM19Serial
from lm19.scan.exceptions import HealthProtectionPayload, PROTECTION_OF_THE_ANODE
from lm19.simulator.faults import (
    COMM_FAULT_PORT_ERROR,
    UNTIL_CLEARED,
    FaultInjection,
)
from lm19.simulator.session import SimulatorSession
from lm19.simulator.tube import SPECIMEN_NOMINAL
from lm19.health_events import HEALTH_EVENT_SRK_PROGRESS
from tests._sim_rig import wait_for
from tests._fake_device import FreeWire, HoldsWhatItIsTold
from tests._health_rig import make_health_tab

TUBE = "EL84"
_PROGRESS_IN_A_TEST = 65
# What a running test shows of itself, all of it at once: marked active,
# not startable, the way back to the live steps offered, a busy bar, the
# state reading "running". (A pending start and the preheat poll belong
# to the wait before a test, pinned on their own.)
SIGNS_OF_A_TEST = ("active", "not startable", "live steps", "busy bar",
                   "state")
_STAMP = "2026-12-01T10:00:00"
# what the user can work, and see, on the tab
_CONTROLS = (QAbstractButton, QAbstractSpinBox, QComboBox, QLineEdit)


class _AWorkerThatIsNotRun(QObject):
    """The worker the tab starts, never run: what the tab does around a
    test, not the test itself, is what these pins are about."""

    progress = Signal(object)
    finished_result = Signal(object)
    failed = Signal(str)
    protection_triggered = Signal(object)
    finished = Signal()                 # (that of a thread)

    def __init__(self, **_given: Any) -> None:
        super().__init__()

    def start(self) -> None:
        pass

    def isRunning(self) -> bool:
        return False

    def cleanup(self, timeout_ms: int = 0) -> bool:
        return True


@pytest.fixture(autouse=True)
def _the_worker_is_not_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(health_run, "HealthWorker", _AWorkerThatIsNotRun)


@pytest.fixture
def dialogs(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    """The texts of the message boxes shown, none of them blocking."""
    shown: List[str] = []
    for kind in ("critical", "warning", "information"):
        monkeypatch.setattr(
            QMessageBox, kind,
            lambda _parent, _title, text, *rest, **more: shown.append(text))
    return shown


class _Rig:
    """A Health tab with what the window gives it replaced by recorders."""

    def __init__(self, client: Any = None) -> None:
        self.resets: List[str] = []
        # what the tab asked of the live poll, in order
        self.poller: List[bool] = []
        self.preheat_done = False
        self.preheat_asked = 0
        self.tab = make_health_tab(
            lamps=load_lamps(), tube_type=TUBE,
            get_client=lambda: client,
            set_poller_active=self.poller.append,
            get_preheat_done=lambda: self.preheat_done,
            request_start_preheat=self._preheat,
            request_stop_all=lambda: self.resets.append("all"),
            request_stop_keep_heater=lambda: self.resets.append("keep"))

    def _preheat(self, _lamp: object) -> None:
        self.preheat_asked += 1

    def enter_test(self) -> None:
        """As a test is started: by the launch of the tab itself, with a
        worker that is never run. The user then reads a stored record, and
        the test has gone some way."""
        tab = self.tab
        tab._launch_health_worker(None, find_lamp(load_lamps(), TUBE), "L1", "", None)
        record = QTableWidgetItem(_STAMP)
        record.setData(Qt.ItemDataRole.UserRole, {"measurement_points": []})
        tab.table.setRowCount(1)
        tab.table.setItem(0, 0, record)
        tab.table.setCurrentCell(0, 0)
        tab.run.progress.setValue(_PROGRESS_IN_A_TEST)

    def wait_for_preheat(self) -> None:
        self.tab.run.preheat(replace(find_lamp(load_lamps(), TUBE), warmup_s=30))


def still_in_a_test(tab: HealthTab) -> List[str]:
    """What still says the tab is in a test; empty when it is out."""
    said = []
    if tab.run.goes_on:
        said.append("the test is marked active")
    if tab.run.waits_for_its_preheat:
        said.append("a start is pending on the preheat")
    if tab.run._preheat_poll.isActive():
        said.append("the preheat is still polled")
    if not tab.run.quick_btn.isEnabled():
        said.append("the test cannot be started")
    if not tab.steps.live_btn.isHidden():
        said.append("the way back to the live steps is offered")
    if tab.run.progress.maximum() != 100:
        said.append("the progress bar is busy")
    if tab.run.live_state.text() in (t("health.State_running"),
                                 t("health.State_wait_preheat")):
        said.append(f"the state reads {tab.run.live_state.text()!r}")
    return said


def _what_can_be_used(tab: HealthTab) -> List[Any]:
    """Each control of the tab: whether it can be used and whether it is
    hidden -- what a start changes, every ending is to give back."""
    return [(type(widget).__name__, widget.isEnabled(), widget.isHidden())
            for widget in tab.findChildren(QWidget) if isinstance(widget, _CONTROLS)]


def _payload() -> HealthProtectionPayload:
    return HealthProtectionPayload(
        kind=PROTECTION_OF_THE_ANODE, ua=250.0, ug1=-7.0, ug2=250.0, ia_ma=60.0, ig2_ma=5.0,
        measured_w=15.0, limit_w=14.0, datasheet_max_w=12.0, safety_pct=120.0,
        step_idx=3, total_steps=8, start_ug1=-24.0, target_ug1=-7.0,
        tube_type=TUBE, lamp_id="L1", topology=TOPOLOGY_PENTODE,
        ug2_mode=TOPOLOGY_PENTODE)


def _finished(rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    # the result itself is not the subject: it is neither stored nor drawn
    monkeypatch.setattr(health_tab_module, "save_with_recovery",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr(health_references, "load_personal_baseline",
                        lambda *args: {"reference": {}})
    for part, name in ((rig.tab.result, "show_test"), (rig.tab.steps, "show_a_record"),
                       (rig.tab.history, "reload")):
        monkeypatch.setattr(part, name, lambda *args: None)
    rig.tab.run._on_finished({"tube_type": TUBE, "lamp_id": "L1"})


def _protection(rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(health_run, "show_health_protection_dialog",
                        lambda *args: None)
    rig.tab.run._on_protection_triggered(_payload())


ENDINGS: Dict[str, Callable[[_Rig, pytest.MonkeyPatch], None]] = {
    "a result": _finished,
    "a failure": lambda rig, _patch: rig.tab.run._on_failed("no answer"),
    "a tripped protection": _protection,
    "Stop, heater kept": lambda rig, _patch: rig.tab._stop_keep_heater(),
    "Stop, heater off": lambda rig, _patch: rig.tab._stop_and_heater_off(),
    "the emergency stop": lambda rig, _patch: rig.tab.on_emergency_stop(),
}
# the ending after which the window, not the tab, gives the poll back
_THE_WINDOW_GIVES_THE_POLL_BACK = frozenset({"the emergency stop"})


class TestEveryEndingLeavesTheTest:

    @pytest.mark.parametrize("ending", sorted(ENDINGS))
    def test_after_it_the_tab_is_out_of_the_test(
            self, qapp: QApplication, dialogs: List[str],
            monkeypatch: pytest.MonkeyPatch, ending: str) -> None:
        rig = _Rig()
        before = _what_can_be_used(rig.tab)
        rig.enter_test()
        # a phase without a measure of its length shows a busy bar
        rig.tab.run.progress.setRange(0, 0)
        assert len(still_in_a_test(rig.tab)) == len(SIGNS_OF_A_TEST)
        assert _what_can_be_used(rig.tab) != before
        assert rig.poller == [False]
        ENDINGS[ending](rig, monkeypatch)
        assert still_in_a_test(rig.tab) == []
        assert _what_can_be_used(rig.tab) == before
        given_back = ending not in _THE_WINDOW_GIVES_THE_POLL_BACK
        assert rig.poller == ([False, True] if given_back else [False])

    @pytest.mark.parametrize("ending", sorted(ENDINGS))
    def test_what_a_stopped_worker_still_says_is_not_shown(
            self, qapp: QApplication, dialogs: List[str],
            monkeypatch: pytest.MonkeyPatch, ending: str) -> None:
        rig = _Rig()
        rig.enter_test()
        ENDINGS[ending](rig, monkeypatch)
        progress, label = rig.tab.run.progress.value(), rig.tab.run.progress_label.text()
        rig.tab.run._on_progress({"event": HEALTH_EVENT_SRK_PROGRESS, "done": 5, "total": 10})
        assert rig.tab.run.progress.value() == progress
        assert rig.tab.run.progress_label.text() == label

    def test_a_running_test_does_show_its_progress(
            self, qapp: QApplication) -> None:
        rig = _Rig()
        rig.enter_test()
        rig.tab.run._on_progress({"event": HEALTH_EVENT_SRK_PROGRESS, "done": 9, "total": 10})
        assert rig.tab.run.progress.value() > _PROGRESS_IN_A_TEST


class TestTheStopButtons:

    @pytest.mark.parametrize("stop, asked", [
        ("_stop_keep_heater", "keep"), ("_stop_and_heater_off", "all")])
    def test_the_outputs_are_reset_once_and_the_bar_is_back_at_zero(
            self, qapp: QApplication, stop: str, asked: str) -> None:
        rig = _Rig()
        rig.enter_test()
        getattr(rig.tab, stop)()
        assert rig.resets == [asked]
        assert rig.tab.run.progress.value() == 0
        assert rig.tab.run.live_state.text() == t("health.State_idle")


class TestTheEmergencyStop:

    def test_it_is_named_and_asks_for_no_reset_of_its_own(
            self, qapp: QApplication) -> None:
        rig = _Rig()
        rig.enter_test()
        rig.tab.on_emergency_stop()
        assert rig.tab.run.live_state.text() == t("health.State_emergency")
        assert rig.tab.run.progress_label.text() == t("health.Stopped_emergency")
        assert rig.tab.run.progress.value() == 0
        # the window zeroed the outputs itself, at once: a queued reset
        # would race the worker that is still winding down
        assert rig.resets == []

    def test_a_tab_that_is_in_no_test_keeps_what_it_shows(
            self, qapp: QApplication) -> None:
        rig = _Rig()
        rig.tab.run.live_state.setText(t("health.State_done"))
        rig.tab.run.progress.setValue(100)
        rig.tab.on_emergency_stop()
        assert rig.tab.run.live_state.text() == t("health.State_done")
        assert rig.tab.run.progress.value() == 100

    def test_a_wait_for_the_preheat_ends_with_it(
            self, qapp: QApplication) -> None:
        rig = _Rig()
        rig.wait_for_preheat()
        assert still_in_a_test(rig.tab), "the rig is not waiting"
        rig.tab.on_emergency_stop()
        assert still_in_a_test(rig.tab) == []
        assert rig.tab.run.live_state.text() == t("health.State_emergency")


class TestAPreheatThatFailed:

    def test_the_wait_ends_at_once_and_says_why(
            self, qapp: QApplication, dialogs: List[str]) -> None:
        rig = _Rig()
        rig.wait_for_preheat()
        assert rig.preheat_asked == 1
        rig.tab.on_preheat_failed()
        assert still_in_a_test(rig.tab) == []
        assert rig.tab.run.live_state.text() == t("health.State_error")
        assert rig.tab.run.progress_label.text() == t("health.Preheat_failed")
        assert rig.tab.run.progress.value() == 0
        # the window has told the reason in its own dialog
        assert dialogs == []

    @pytest.mark.parametrize("warm_ups, given_up", [(1.1, False), (10.0, True)])
    def test_one_that_neither_ends_nor_fails_is_given_up(
            self, qapp: QApplication, dialogs: List[str], warm_ups: float, given_up: bool) -> None:
        """One a little longer than it was to be is waited for; one whose
        thread is gone is not waited for all day."""
        rig = _Rig()
        rig.wait_for_preheat()
        run = rig.tab.run
        run._preheat_began_s -= warm_ups * run._warmup_s
        run._look_at_the_preheat()
        assert run.waits_for_its_preheat is not given_up
        assert (run.live_state.text() == t("health.State_error")) is given_up
        assert len(dialogs) == int(given_up)
        if given_up:
            assert still_in_a_test(rig.tab) == []

    def test_a_tab_that_waits_for_no_preheat_keeps_what_it_shows(
            self, qapp: QApplication) -> None:
        rig = _Rig()
        rig.enter_test()
        rig.tab.on_preheat_failed()
        assert rig.tab.run.live_state.text() == t("health.State_running")
        assert rig.tab.run.goes_on

    def test_a_start_refused_after_the_preheat_is_not_a_wait(
            self, qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
        rig = _Rig()
        rig.wait_for_preheat()
        rig.preheat_done = True
        asked: List[bool] = []
        monkeypatch.setattr(rig.tab, "_start_test",
                            lambda preheated=False: asked.append(preheated))
        rig.tab.run._look_at_the_preheat()
        assert asked == [True]      # told of the preheat that has just run
        assert still_in_a_test(rig.tab) == []
        assert rig.tab.run.live_state.text() == t("health.State_idle")


class _SilentTester(FreeWire):
    """An open port that raises on every exchange."""

    def __init__(self, error: Exception) -> None:
        self.error = error

    def is_open(self) -> bool:
        return True

    def get_param(self, name: str, real: bool = False) -> int:
        raise self.error


class TestAStartTheTesterDidNotAnswer:

    @pytest.mark.parametrize("error", [
        SerialException("pulled cable"), RuntimeError("port is not open"),
        TimeoutError("no reply"), ValueError("Invalid snapshot: ''")])
    def test_the_reading_before_the_start_is_told_and_not_raised(
            self, qapp: QApplication, dialogs: List[str],
            monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
        """The start that follows a preheat: the bar stood full and the line
        read "ready" when the tester stopped answering."""
        rig = _Rig()
        lamp = find_lamp(load_lamps(), TUBE)
        monkeypatch.setattr(rig.tab, "_validate_test_inputs",
                            lambda: (lamp, "L1", "name", _SilentTester(error)))
        launched: List[bool] = []
        monkeypatch.setattr(rig.tab, "_launch_health_worker",
                            lambda *args: launched.append(True))
        rig.wait_for_preheat()
        rig.preheat_done = True
        rig.tab.run._look_at_the_preheat()
        assert launched == []
        assert still_in_a_test(rig.tab) == []
        assert rig.tab.run.live_state.text() == t("health.State_error")
        assert rig.tab.run.progress.value() == 0
        assert len(dialogs) == 1 and why_nothing_is_read(error) in dialogs[0]

    def test_nor_is_one_that_falls_silent_over_its_question(
            self, qapp: QApplication, dialogs: List[str], monkeypatch: pytest.MonkeyPatch) -> None:
        """Of a tube not warm yet the heater is read once more, to be named in
        the question."""
        error = SerialException("pulled cable")
        monkeypatch.setattr(health_run, "read_the_heater", lambda *_a: HeaterStands(
            now=6.3, required=6.0, unit="V", left_on=None, nothing_flows="", is_told=True))
        rig = _Rig()
        rig.tab.ctx.warm_up_is_unfinished = lambda _lamp: True
        rig.tab.run.auto_preheat_cb.setChecked(False)
        assert not rig.tab.run.heater_is_ready(_SilentTester(error), find_lamp(load_lamps(), TUBE))
        assert len(dialogs) == 1 and why_nothing_is_read(error) in dialogs[0]
        assert still_in_a_test(rig.tab) == [] and rig.tab.run.live_state.text() == t("health.State_error")

    def test_a_mistake_of_the_program_is_not_swallowed(
            self, qapp: QApplication, dialogs: List[str]) -> None:
        lamp = find_lamp(load_lamps(), TUBE)
        with pytest.raises(AttributeError):
            _Rig().tab.run.heater_is_ready(
                _SilentTester(AttributeError("a bug")), lamp)

    def test_the_start_button_goes_through_that_reading(
            self, qapp: QApplication, dialogs: List[str],
            monkeypatch: pytest.MonkeyPatch) -> None:
        rig = _Rig()
        lamp = find_lamp(load_lamps(), TUBE)
        tester = _SilentTester(SerialException("pulled cable"))
        monkeypatch.setattr(rig.tab, "_validate_test_inputs",
                            lambda: (lamp, "L1", "name", tester))
        launched: List[bool] = []
        monkeypatch.setattr(rig.tab, "_launch_health_worker",
                            lambda *args: launched.append(True))
        rig.tab._start_test()
        assert launched == []
        assert len(dialogs) == 1 and "pulled cable" in dialogs[0]
        assert still_in_a_test(rig.tab) == []


class TestAStoppedWorkerHandsInNoResult:

    @staticmethod
    def _run(monkeypatch: pytest.MonkeyPatch, stop: bool) -> List[Any]:
        worker = workers.HealthWorker(
            client=HoldsWhatItIsTold(), lamp=None, app_config=None, calibration=CalibrationData(),
            lamp_id="L1", name="", reference_mode="", reference=None,
            emission_enabled=False, measurement_plan=None, warmup_s=0)

        def finished_run(**kwargs: Any) -> Dict:
            if stop:
                worker.stop()
            return {"tube_type": TUBE}

        monkeypatch.setattr(workers, "run_health_test", finished_run)
        results: List[Any] = []
        worker.finished_result.connect(results.append)
        worker._execute()
        return results

    def test_a_test_that_ran_to_its_end_after_a_stop(
            self, qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
        assert self._run(monkeypatch, stop=True) == []

    def test_a_test_nobody_stopped_hands_its_result_in(
            self, qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
        assert self._run(monkeypatch, stop=False) == [{"tube_type": TUBE}]


@pytest.fixture
def window(window: MainWindow, dialogs: List[str]) -> MainWindow:
    window.dialogs_shown = dialogs
    return window


class TestTheWindowTellsTheTab:

    def test_the_emergency_stop_tells_it_after_the_outputs_are_zeroed(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        order: List[str] = []
        window.conn_mgr._client = HoldsWhatItIsTold()
        monkeypatch.setattr(
            window, "_emergency_zero_outputs",
            lambda reset_heater=True, *, confirm: (order.append("zeroed"), [])[1])
        monkeypatch.setattr(window.health_tab, "on_emergency_stop",
                            lambda: order.append("tab told"))
        try:
            window._on_reset_all_clicked()
        finally:
            window.conn_mgr._client = None
        # the window is closed with the stand-in still in place, and
        # closing zeroes once more: only what the stop itself did counts
        assert order[:2] == ["zeroed", "tab told"]
        assert order.count("tab told") == 1

    def test_a_failed_preheat_is_told_to_it_before_the_dialog(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        order: List[str] = []
        monkeypatch.setattr(window.health_tab, "on_preheat_failed",
                            lambda: order.append("tab told"))
        monkeypatch.setattr(
            QMessageBox, "critical",
            lambda *args, **kwargs: order.append("dialog"))
        window._on_preheat_failed("heater lost")
        assert order == ["tab told", "dialog"]

    def test_an_emergency_stop_in_the_middle_of_a_test(
            self, window: MainWindow) -> None:
        """The real tab of the window, the real stop of the window."""
        tab = window.health_tab
        tab._launch_health_worker(None, find_lamp(load_lamps(), TUBE), "L1", "", None)
        _the_emergency_stop_of_the_window(window)
        # (the button waits for a new connection, as every other that commands)
        assert still_in_a_test(tab) == ["the test cannot be started"]
        assert tab.run.live_state.text() == t("health.State_emergency")
        window._end_the_emergency()
        window._set_write_controls_locked(False)
        assert still_in_a_test(tab) == []


def _the_emergency_stop_of_the_window(window: MainWindow) -> None:
    window.conn_mgr._client = HoldsWhatItIsTold()
    try:
        window._on_reset_all_clicked()
    finally:
        window.conn_mgr._client = None


class TestThePollDuringATest:
    """``live_poll_during_test`` off: the live poll waits for the length of
    a test, and whatever ends the test gives it back -- the tab, or the
    window after its emergency stop."""

    @pytest.mark.parametrize("ending", sorted(ENDINGS))
    def test_every_ending_gives_the_poll_back(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
            ending: str) -> None:
        window.conn_mgr._app_config.live_poll_during_test = False
        tab = window.health_tab
        tab._launch_health_worker(None, find_lamp(load_lamps(), TUBE), "L1", "", None)
        assert window.conn_mgr.polling_is_paused is True
        if ending in _THE_WINDOW_GIVES_THE_POLL_BACK:
            _the_emergency_stop_of_the_window(window)
        else:
            ENDINGS[ending](SimpleNamespace(tab=tab), monkeypatch)
        assert window.conn_mgr.polling_is_paused is False


class TestOnTheSimulatedTester:
    """Quick test on a port that fails the way a disturbed cable does."""

    @staticmethod
    def _link(fails: bool) -> LM19Serial:
        session = SimulatorSession()
        session.insert(TUBE, SPECIMEN_NOMINAL)
        link = LM19Serial(SIMULATED_PORT)
        link.ser = session.open_port()
        if fails:
            session.set_faults(FaultInjection(
                comm_fault=COMM_FAULT_PORT_ERROR,
                comm_remaining=UNTIL_CLEARED))
        return link

    @staticmethod
    def _select(window: MainWindow) -> Optional[int]:
        window.lamp_combo.setCurrentText(TUBE)          # (one socket, one tube)
        combo = window.health_tab.tube_combo
        index = combo.findText(TUBE)
        combo.setCurrentIndex(index)
        return index

    def test_the_quick_test_on_a_dead_port_says_so_and_stays_usable(
            self, window: MainWindow) -> None:
        assert self._select(window) >= 0
        window.conn_mgr._client = self._link(fails=True)
        launched: List[bool] = []
        window.health_tab._launch_health_worker = (
            lambda *args: launched.append(True))
        window.health_tab._start_test()
        assert launched == []
        assert still_in_a_test(window.health_tab) == []
        assert window.health_tab.run.live_state.text() == t("health.State_error")
        assert len(window.dialogs_shown) == 1
        assert "simulated port failure" in window.dialogs_shown[0]

    def test_on_a_port_that_answers_the_same_click_gets_past_the_reading(
            self, window: MainWindow) -> None:
        """The negative control: the refusal above is the port's doing."""
        assert self._select(window) >= 0
        window.conn_mgr._client = self._link(fails=False)
        window.health_tab.run.auto_preheat_cb.setChecked(True)
        asked: List[str] = []
        window.health_tab.ctx.request_start_preheat = (
            lambda lamp: asked.append(lamp.tube_type))
        window.health_tab._start_test()
        # the heater of the simulated tester is cold: the tab goes on to
        # ask for the preheat of its tube instead of reporting a dead port
        assert asked == [TUBE]
        assert window.health_tab.run.waits_for_its_preheat
        assert not any("simulated port failure" in text
                       for text in window.dialogs_shown)
        window.health_tab.on_emergency_stop()


class TestWhatAStopSaidIsOver:
    """"All outputs reset" stood on the tab over the 250/250 V somebody had
    put on since."""

    @pytest.fixture
    def stopped(self, window: MainWindow) -> Any:
        tab = window.health_tab
        window.conn_mgr._client = HoldsWhatItIsTold()
        tab.run.stop_all_btn.click()
        wait_for(lambda: tab.run.progress_label.text() == t("health.Stopped_heater_off"))
        yield tab
        window.conn_mgr._client = None

    def test_when_a_reading_shows_a_voltage(self, window: MainWindow, stopped: Any,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
        # (one that was on its way before the stop says nothing)
        window._see_the_voltages(250.0, 250.0)
        assert stopped.run.progress_label.text() == t("health.Stopped_heater_off")
        stopped.run._stop_line._answered_s -= health_stop.READING_ON_ITS_WAY_S + 0.1
        window._see_the_voltages(3.0, 8.0)          # (supplies that are off)
        assert stopped.run.progress_label.text() == t("health.Stopped_heater_off")
        window._see_the_voltages(250.0, 250.0)
        assert stopped.run.progress_label.text() == ""
