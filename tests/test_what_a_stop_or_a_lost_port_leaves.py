"""What a stop, a failed preheat or a lost port leaves on the screen is
what they left on the tester.

On a port that had failed both Stop buttons of Health wrote "Stopped.
Outputs reset…" while the top row of the window said the outputs were
NOT reset and the tube stood at its operating point. "Just disconnect"
in the middle of a test left the tab "measuring" for good, and after
connecting again nothing said the high voltage was still on — the dialog
read as if connecting took it off. A calibration wizard whose reset
failed on cancel said so in a dialog only; the top row, which every
other reset feeds, stayed clean. The preheat said "warm-up complete"
when it was stopped or its port failed (its own completion signal had
the name of the one Qt sends at every exit of the thread), so a Health
test waiting for it started at once — or, with the preheat turned off
after one had finished in the session, asked for the same preheat over
and over. And the heater fields and the anode selector of the window
raised a port error out of their slots, where it was lost.

Then: "Stop" and at once "Stop + heater off" left the heater at 6.3 V
under "All outputs reset, heater off" — the second reset was dropped
while the first ran. After a stop on a dead port the line kept saying
"Outputs NOT reset" when the port came back and "Reset all" got through
(the top row had cleared). A preheat whose port failed in the middle of
its ramp left the heater at 2.1 V and nothing said so.
"""
from __future__ import annotations

import threading
from dataclasses import replace
from types import MethodType, SimpleNamespace
from typing import Any, Iterator, List, Optional, Sequence, Tuple
from unittest.mock import MagicMock, patch

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox
from serial import SerialException

from app import health_run
from app.calibration_wizard import CalibrationWizard
from app.health_stop import StopLine
from app.hw_ownership import (
    HW_BUSY_HEALTH,
    HW_BUSY_PREHEAT,
    HW_BUSY_RESET,
)
from app.main_window import MainWindow
from app.main_window_connection import DISCONNECT_ABANDON
from app.scan_controller import ScanController
from app.workers import PreheatWorker, ResetWorker
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.config import find_lamp, load_lamps
from lm19.protocol import encode_uh
from lm19.safe_reset import (
    ALL_OUTPUTS,
    ERRORS,
    HEATER_OUTPUTS,
    HV_OUTPUTS,
    OUTPUT_ANODE,
    OUTPUT_GRID,
    OUTPUT_HEATER_CURRENT,
    OUTPUT_HEATER_VOLTAGE,
    OUTPUT_SCREEN,
    ResetOutcome,
    UnresetOutputs,
    combined,
    in_reset_order,
    left_live,
    nothing_reset,
)
from tests._fake_device import FreeWire, obey_every_command, remembers
from tests._health_rig import make_health_tab

pytestmark = pytest.mark.usefixtures("qapp")


# ── module local constants ──
TUBE = "EL84"
HV_ZEROED = ResetOutcome(zeroed=HV_OUTPUTS)
HV_FAILED = ResetOutcome(failed=HV_OUTPUTS)
WARMUP_S = 30
_THREAD_WAIT_MS = 5000
# How long a held port keeps the first write waiting at most: far longer
# than any test needs to make its second request.
_HOLD_S = 5.0
# Resets that run in one scene: the one asked first and the one that
# waited for it. The cap only ends a loop gone wrong.
_MAX_RESETS = 4


@pytest.fixture(autouse=True)
def no_dialogs(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    shown: List[str] = []
    for kind in ("critical", "warning", "information"):
        monkeypatch.setattr(
            QMessageBox, kind,
            lambda _parent, _title, text, *rest, **more: shown.append(text))
    return shown


class _Rig:
    """A Health tab with what the window gives it replaced by recorders."""

    def __init__(self, preheat_enabled: bool = True,
                 preheat_starts: Optional[bool] = True,
                 preheat_done: bool = False) -> None:
        self.asked = 0
        self.resets: List[str] = []
        self.on_reset: Any = None
        self.preheat_starts = preheat_starts
        self.tab = make_health_tab(
            lamps=load_lamps(), tube_type=TUBE,
            get_client=lambda: SimpleNamespace(is_open=lambda: True),
            get_preheat_enabled=lambda: preheat_enabled,
            get_preheat_done=lambda: preheat_done,
            request_start_preheat=self._preheat,
            request_stop_all=lambda: self._reset("all"),
            request_stop_keep_heater=lambda: self._reset("keep"))

    def _preheat(self, _lamp: object) -> Optional[bool]:
        self.asked += 1
        return self.preheat_starts

    def _reset(self, which: str) -> None:
        self.resets.append(which)
        if self.on_reset is not None:
            # the window answers at once: a port closed is no reset
            self.tab.on_reset_outcome(self.on_reset)

    def wait_for_preheat(self) -> None:
        self.tab.run.preheat(replace(find_lamp(load_lamps(), TUBE), warmup_s=WARMUP_S))

    def close(self) -> None:
        self.tab.run._preheat_poll.stop()
        self.tab.close()


@pytest.fixture
def rig() -> Any:
    built = _Rig()
    yield built
    built.close()


# ── the preheat ─────────────────────────────────────────────────────


class _Heater:
    """The heater of a tester: answers what was set."""

    def __init__(self, fails: bool = False) -> None:
        self.uh = 0
        self.fails = fails

    def set_param(self, name: str, value: int) -> None:
        if self.fails:
            raise SerialException("port gone")
        self.uh = value

    def get_param(self, name: str, real: bool = False) -> int:
        if self.fails:
            raise SerialException("port gone")
        return self.uh

    def ask_setpoint(self, name: str) -> int:
        return 0 if name == ERRORS else self.get_param(name)


def _preheat(client: _Heater) -> Any:
    worker = PreheatWorker(client, target_uh=6.3, target_ih=0.0, warmup_s=1)
    worker.said = []
    worker.warmed.connect(lambda: worker.said.append("warmed"))
    worker.failed.connect(lambda message: worker.said.append("failed"))
    return worker


class TestThePreheatSaysWarmedOnlyWhenWarm:

    def test_a_warm_up_run_to_its_end_says_so(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The control."""
        monkeypatch.setattr("app.workers._interruptible_sleep",
                            lambda seconds, stop: False)
        worker = _preheat(_Heater())
        worker.run()
        assert worker.said == ["warmed"]

    def test_a_stopped_one_does_not(self, monkeypatch: pytest.MonkeyPatch
                                    ) -> None:
        worker = _preheat(_Heater())
        monkeypatch.setattr("app.workers._interruptible_sleep",
                            lambda seconds, stop: worker.stop() or True)
        worker.run()
        assert worker.said == []

    def test_one_whose_port_failed_does_not(self) -> None:
        worker = _preheat(_Heater(fails=True))
        worker.run()
        assert worker.said == ["failed"]

    @patch("app.scan_controller.PreheatWorker")
    def test_the_controller_listens_to_its_completion_not_to_the_thread(
            self, worker_class: MagicMock) -> None:
        worker = worker_class.return_value
        worker.isRunning.return_value = False
        ctrl = ScanController(AppConfig())
        ctrl.start_preheat(MagicMock(), 6.3, 0.0, WARMUP_S)
        worker.warmed.connect.assert_called_once_with(ctrl._on_preheat_finished)
        worker.finished.connect.assert_not_called()


class TestHealthWaitsOnlyForAPreheatThatRuns:

    def test_a_preheat_turned_off_is_not_asked_for(self) -> None:
        """A preheat that finished earlier in the session must not stand
        for one that is not run: the test is not started."""
        built = _Rig(preheat_enabled=False, preheat_done=True)
        try:
            started: List[bool] = []
            built.tab._start_test = lambda: started.append(True)
            built.wait_for_preheat()
            built.tab.run._look_at_the_preheat()
            assert built.asked == 0
            assert started == []
            assert not built.tab.run.waits_for_its_preheat
            assert built.tab.run.progress_label.text() == t(
                "health.Preheat_disabled")
        finally:
            built.close()

    def test_a_preheat_the_window_refused_is_not_waited_for(self) -> None:
        built = _Rig(preheat_starts=False)
        try:
            built.wait_for_preheat()
            assert built.asked == 1
            assert not built.tab.run.waits_for_its_preheat
            assert built.tab.run.progress_label.text() == t(
                "health.Preheat_not_started")
            assert built.tab.run.quick_btn.isEnabled()
        finally:
            built.close()

    @pytest.mark.parametrize("answer", [True, None])
    def test_a_preheat_started_is_waited_for(self, answer: Any) -> None:
        """A request that says nothing is taken as started."""
        built = _Rig(preheat_starts=answer)
        try:
            built.wait_for_preheat()
            assert built.tab.run.waits_for_its_preheat
        finally:
            built.close()

    def test_a_preheat_stopped_ends_the_wait(self, rig: _Rig) -> None:
        rig.wait_for_preheat()
        started: List[bool] = []
        rig.tab._start_test = lambda: started.append(True)
        rig.tab.on_preheat_stopped()
        assert not rig.tab.run.waits_for_its_preheat
        assert started == []
        assert rig.tab.run.progress_label.text() == t("health.Preheat_stopped")
        assert rig.tab.run.quick_btn.isEnabled()

    def test_a_preheat_stopped_without_a_test_waiting_says_nothing(
            self, rig: _Rig) -> None:
        before = rig.tab.run.progress_label.text()
        rig.tab.on_preheat_stopped()
        assert rig.tab.run.progress_label.text() == before

    @staticmethod
    def _starting_window(enabled: bool) -> Any:
        """A window with the first tube of the list chosen for the scan."""
        client = MagicMock()
        client.is_open.return_value = True
        lamp = next(lamp for lamp in load_lamps() if lamp.tube_type == TUBE)
        host = SimpleNamespace(
            _emergency_lock=False, client=client,
            preheat_enabled=MagicMock(**{"isChecked.return_value": enabled}),
            lamp_combo=MagicMock(**{"currentText.return_value": TUBE}),
            lamps=[lamp], _hw_busy_reason=lambda *a, **k: None,
            uh_input=MagicMock(**{"value.return_value": 6.3}),
            ih_input=MagicMock(**{"value.return_value": 0.0}),
            preheat_seconds=MagicMock(**{"value.return_value": WARMUP_S}),
            scan_ctrl=MagicMock(), calibration=CalibrationData(), warm_up=MagicMock())
        for name in ("_heat", "_heater_fields", "_start_preheat", "_may_drive_the_tester"):
            setattr(host, name, MethodType(getattr(MainWindow, name), host))
        return host

    def test_the_window_says_whether_a_preheat_started(self) -> None:
        started = self._starting_window(enabled=True)
        assert MainWindow._start_preheat(started) is True
        started.scan_ctrl.start_preheat.assert_called_once()
        refused = self._starting_window(enabled=False)
        assert MainWindow._start_preheat(refused) is False
        refused.scan_ctrl.start_preheat.assert_not_called()

    def test_the_window_tells_the_tab_its_preheat_was_stopped(self) -> None:
        window = SimpleNamespace(
            scan_ctrl=MagicMock(), preheat_start_btn=MagicMock(),
            heater_row=MagicMock(), health_tab=MagicMock(),
            _hw_busy_reason=lambda exclude: None,
            _reset_outputs_after_scan=MagicMock(), conn_mgr=MagicMock(), client=MagicMock())
        MainWindow._stop_preheat(window)
        window.health_tab.on_preheat_stopped.assert_called_once_with()

    @pytest.mark.parametrize("client, answer", [
        (None, []), (MagicMock(is_open=lambda: False), [("warning", t("msg.Connect_first"))])], ids=["none", "closed"])
    def test_a_stop_with_nobody_connected_raises_no_alarm(
            self, window: Any, told: List[tuple], client: Any, answer: List[tuple]) -> None:
        """Nothing runs without a port: "the outputs were NOT reset" stood in
        the top row, and stood there after the port was opened too. (With the
        adapter pulled out the heater may be on: the button does not keep that
        to itself.)"""
        window.conn_mgr._client = client
        window.preheat_stop_btn.click()
        assert told == answer and window.outputs_warning_label.isHidden()
        window.conn_mgr._client = None

    @pytest.mark.parametrize("button", ["stop_btn", "stop_all_btn"])
    def test_nor_does_one_of_the_health_tab(self, window: Any, told: List[tuple], button: str) -> None:
        """"The tube may be under voltage", of a tester nobody had connected."""
        getattr(window.health_tab.run, button).click()
        assert told == [("warning", t("msg.Connect_first"))]
        assert window.outputs_warning_label.isHidden() and not window._unreset_outputs.names


class TestTheStopSaysWhatTheResetDid:

    @pytest.mark.parametrize("stop, outcome, key", [
        ("_stop_keep_heater", HV_ZEROED, "health.Stopped_keep_heater"),
        ("_stop_and_heater_off",
         ResetOutcome(zeroed=HV_OUTPUTS + HEATER_OUTPUTS),
         "health.Stopped_heater_off"),
    ])
    def test_a_reset_that_went_through(self, rig: _Rig, stop: str,
                                       outcome: ResetOutcome,
                                       key: str) -> None:
        getattr(rig.tab, stop)()
        assert rig.tab.run.progress_label.text() == t("health.Stopped_resetting")
        rig.tab.on_reset_outcome(outcome)
        assert rig.tab.run.progress_label.text() == t(key)

    def test_a_reset_that_did_not(self, rig: _Rig) -> None:
        rig.tab._stop_keep_heater()
        rig.tab.on_reset_outcome(HV_FAILED)
        assert rig.tab.run.progress_label.text() == t(
            "health.Stopped_not_reset", channels=", ".join(HV_OUTPUTS))

    def test_a_reset_refused_at_once_is_told_too(self, rig: _Rig) -> None:
        """A closed port: the window answers before the stop is done."""
        rig.on_reset = nothing_reset(False)
        rig.tab._stop_keep_heater()
        assert rig.tab.run.progress_label.text() == t(
            "health.Stopped_not_reset", channels=", ".join(HV_OUTPUTS))

    def test_an_outcome_nobody_waits_for_changes_nothing(
            self, rig: _Rig) -> None:
        before = rig.tab.run.progress_label.text()
        rig.tab.on_reset_outcome(HV_FAILED)
        assert rig.tab.run.progress_label.text() == before

    def test_only_the_outcome_of_its_own_reset_is_told(
            self, rig: _Rig) -> None:
        """A later reset of something else does not rewrite the line."""
        rig.tab._stop_keep_heater()
        rig.tab.on_reset_outcome(HV_ZEROED)
        rig.tab.on_reset_outcome(HV_FAILED)
        assert rig.tab.run.progress_label.text() == t(
            "health.Stopped_keep_heater")

    def test_a_wait_for_a_preheat_is_not_rewritten_by_an_earlier_stop(
            self, rig: _Rig) -> None:
        rig.tab._stop_keep_heater()
        rig.wait_for_preheat()
        waiting = rig.tab.run.progress_label.text()
        rig.tab.on_reset_outcome(HV_ZEROED)
        assert rig.tab.run.progress_label.text() == waiting

    def test_a_new_test_waits_for_none(self, rig: _Rig,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
        rig.tab._stop_keep_heater()
        monkeypatch.setattr(health_run, "HealthWorker", MagicMock())
        lamp = next(lamp for lamp in load_lamps() if lamp.tube_type == TUBE)
        rig.tab._launch_health_worker(object(), lamp, "L1", "", {})
        running = rig.tab.run.progress_label.text()
        rig.tab.on_reset_outcome(HV_FAILED)
        assert rig.tab.run.progress_label.text() == running

    def test_the_window_hands_every_reset_outcome_to_the_tab(self) -> None:
        window = SimpleNamespace(
            _unreset_outputs=UnresetOutputs(),
            _name_the_outputs_not_reset=MagicMock(), health_tab=MagicMock())
        MainWindow._note_reset_outcome(window, HV_FAILED)
        window.health_tab.on_reset_outcome.assert_called_once_with(HV_FAILED)


def test_the_stop_of_the_next_test_is_told_as_well() -> None:
    """The line under an abandoned test says already what is left live, and what to
    do about it; the word of the next one is its own."""
    said: List[str] = []
    line = StopLine(said.append)
    line.abandoned(ResetOutcome(failed=("Ua",)), is_told=True)
    line.tell()
    assert said == []
    line.forget()
    line.wait_for(("Ua",))
    said.clear()
    line.tell()
    assert said == [t("health.Stopped_resetting")]


class TestJustDisconnect:

    def test_the_tab_leaves_its_test(self, rig: _Rig) -> None:
        rig.tab.run.goes_on = True
        rig.tab.run.quick_btn.setEnabled(False)
        rig.tab.on_abandoned()
        assert not rig.tab.run.goes_on
        assert rig.tab.run.quick_btn.isEnabled()
        assert rig.tab.run.progress_label.text() == t("health.Stopped_abandoned")
        # ... and what to do about it stays there when its thread ends, half a
        # second later, until something of it is reset
        rig.tab.run.worker = MagicMock(**{"isRunning.return_value": False})
        rig.tab.run._on_its_thread_over()
        assert rig.tab.run.progress_label.text() == t("health.Stopped_abandoned")
        rig.tab.on_reset_outcome(ResetOutcome(zeroed=HV_OUTPUTS))
        assert rig.tab.run.progress_label.text() != t("health.Stopped_abandoned")

    def test_a_port_that_stays_open_is_not_said_to_be_closed(self, rig: _Rig) -> None:
        """The thread of the test did not end in time, and keeps it. When it has
        ended the line says what it left - it went on about the thread through
        a reset and a new connection."""
        rig.tab.run.goes_on = True
        rig.tab.on_abandoned(port_closes=False)
        assert not rig.tab.run.goes_on
        assert rig.tab.run.progress_label.text() == t("health.Worker_stuck")
        rig.tab.run.worker = MagicMock(**{"isRunning.return_value": False})
        rig.tab.run._on_its_thread_over()
        assert rig.tab.run.progress_label.text() == t(
            "health.Stopped_not_reset", channels=", ".join(HV_OUTPUTS))

    def test_a_tab_without_a_test_says_nothing(self, rig: _Rig) -> None:
        before = rig.tab.run.progress_label.text()
        rig.tab.on_abandoned()
        assert rig.tab.run.progress_label.text() == before

    @pytest.mark.parametrize("busy", [None, HW_BUSY_HEALTH])
    def test_the_window_tells_the_tab(self, busy: Optional[str]) -> None:
        window = SimpleNamespace(
            scan_ctrl=MagicMock(), health_tab=MagicMock(), srk=MagicMock(),
            _hw_busy_reason=lambda *a, **k: busy, run_btn=MagicMock(),
            stop_btn=MagicMock(), preheat_start_btn=MagicMock(), _heats_now=lambda: None,
            heater_row=MagicMock(), conn_mgr=MagicMock(), client=None,
            _second_pass_timer=MagicMock())
        for method in ("_end_the_runs_for_good", "_the_wire_first"):
            setattr(window, method, MethodType(getattr(MainWindow, method), window))
        assert MainWindow._abandon_workers_for_disconnect(window) is (busy is None)
        window.health_tab.on_abandoned.assert_called_once_with(port_closes=busy is None)
        names = [call[0] for call in window.health_tab.method_calls]
        assert names.index("on_abandoned") > names.index("shutdown")

    @pytest.mark.parametrize("busy, left", [
        (HW_BUSY_HEALTH, HV_OUTPUTS), (HW_BUSY_PREHEAT, HEATER_OUTPUTS)])
    def test_what_is_left_live_is_named_in_the_top_row(
            self, busy: str, left: tuple) -> None:
        window = SimpleNamespace(_note_reset_outcome=MagicMock())
        MainWindow._note_outputs_left_live(window, busy)
        outcome = window._note_reset_outcome.call_args.args[0]
        assert outcome.failed == left
        assert outcome.zeroed == ()

    def test_the_disconnect_names_them_before_the_port_closes(self) -> None:
        order: List[str] = []
        window = SimpleNamespace(
            conn_mgr=MagicMock(is_connected=True),
            _pending_disconnect_active=lambda: False,
            _hw_busy_reason=lambda *a, **k: HW_BUSY_HEALTH,
            _ask_disconnect_while_busy=lambda busy: DISCONNECT_ABANDON,
            _abandon_workers_for_disconnect=lambda: True,
            _note_outputs_left_live=lambda busy: order.append(
                f"left:{busy}"))
        window._lets_the_port_go = MethodType(MainWindow._lets_the_port_go, window)
        window.conn_mgr.disconnect.side_effect = lambda: order.append(
            "disconnect")
        MainWindow._toggle_connection(window)
        assert order == [f"left:{HW_BUSY_HEALTH}", "disconnect"]


class TestTheWizardResetReachesTheTopRow:

    @pytest.fixture(autouse=True)
    def _obeyed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        obey_every_command(monkeypatch)

    @staticmethod
    def _wizard(channel: str, failing: tuple = ()) -> Any:
        client = MagicMock()

        def set_param(name: str, value: int) -> None:
            if name in failing:
                raise SerialException("port gone")

        client.set_param.side_effect = set_param
        told: List[ResetOutcome] = []
        wizard = CalibrationWizard(client, CalibrationData(), channel,
                                   on_reset_outcome=told.append, write_guard=lambda: True)
        wizard.done(0)
        return told

    def test_an_output_it_did_not_reach_is_told(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        # (the answer of the tester decides: the voltage stands)
        monkeypatch.setattr("lm19.safe_reset.rests", lambda *_asked: False)
        told = self._wizard("ug2", failing=("Ug2",))
        assert told == [ResetOutcome(failed=("Ug2",))]

    def test_the_outputs_it_reached_are_told_too(self) -> None:
        """A later reset clears the name of an output it reaches."""
        told = self._wizard("ig2")
        assert told == [ResetOutcome(zeroed=("Ug2", "Ug1"))]

    def test_the_tab_hands_the_window_s_callback_to_the_wizard(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        from app.calibration_tab import CalibrationTab
        client = MagicMock()
        client.is_open.return_value = True
        callback = MagicMock()
        tab = CalibrationTab(lambda: client, CalibrationData, AppConfig(), on_reset_outcome=callback, get_write_locked=lambda: False, get_hw_busy=lambda: None)
        seen: List[Any] = []

        class _Wizard:
            def __init__(self, *args: Any, **more: Any) -> None:
                seen.append(more)

            def exec(self) -> int:
                return 0

            def resistor_ohm(self) -> None:
                return None

            def deleteLater(self) -> None:
                """(it holds nothing)"""

        monkeypatch.setattr("app.calibration_wizard.CalibrationWizard",
                            _Wizard)
        monkeypatch.setattr(tab, "_selected_channel", lambda: ("ua", "read"))
        monkeypatch.setattr(tab, "_can_write_or_warn", lambda: True)
        tab._start_wizard()
        tab.close()
        assert seen and seen[0]["on_reset_outcome"] is callback


@pytest.mark.smoke_ui
class TestTheWindowWiring:
    """The window hands its tabs what they report to and ask through."""

    def test_the_wizard_reset_goes_to_the_top_row(self, window: Any) -> None:
        assert (window.calibration_tab.on_reset_outcome
                == window._note_reset_outcome)

    def test_the_health_tab_learns_whether_a_preheat_started(
            self, window: Any) -> None:
        lamp = window.lamps[0]
        assert window.health_tab.ctx.request_start_preheat(lamp) is False


class TestTheControlsOfTheWindowOnALostPort:

    @staticmethod
    def _window(fails: bool = True) -> Any:
        client = remembers(MagicMock())
        client.is_open.return_value = True
        if fails:
            client.set_param.side_effect = SerialException("port gone")
        window = SimpleNamespace(
            client=client, calibration=CalibrationData(),
            _can_send_heater=lambda: True, _emergency_lock=False,
            _hw_busy_reason=lambda exclude="": None,
            status_label=MagicMock(), _on_write_failed=MagicMock(), _on_written=MagicMock(),
            lamp_panel=MagicMock(), live_panel=MagicMock(), preheat_done=False)
        for name in ("_send_from_a_control", "_switch_off_by_a_field"):
            setattr(window, name, MethodType(getattr(MainWindow, name), window))
        return window

    @pytest.mark.parametrize("handler, given, name", [
        ("_send_the_heater", ("Uh", 6.3), "Uh"), ("_send_the_heater", ("Uh", 0.0), "Uh"),
        ("_send_the_heater", ("Ih", 0.76), "Ih"), ("_send_the_heater", ("Ih", 0.0), "Ih"),
        ("_on_anode_changed", (2,), "An")])
    def test_a_lost_port_is_told_not_raised(self, handler: str, given: tuple,
                                            name: str) -> None:
        window = self._window()
        window.lamp_panel.anode.return_value = given[-1]
        getattr(MainWindow, handler)(window, *given)
        window._on_write_failed.assert_called_once()
        assert window._on_write_failed.call_args.args[0] == name
        window._on_written.assert_not_called()

    def test_a_port_that_answers_is_written_to(self) -> None:
        window = self._window(fails=False)
        MainWindow._send_the_heater(window, "Uh", 6.3)
        assert [call.args[0] for call in window.client.set_param.call_args_list] == [
            "Uh", "Ih"]
        window._on_write_failed.assert_not_called()
        assert window._on_written.call_args_list[0].args == ("Uh", encode_uh(6.3))


# ── a stop after a stop, a reset after a stop, a preheat that fails ──


class _Port(FreeWire):
    """The port of a tester: records the outputs written, fails the ones
    it is told to, and can hold the first write until let go — the reset
    making it is still running then. Asked, it says what it holds."""

    def __init__(self, failing: Sequence[str] = (),
                 held: bool = False) -> None:
        self.failing = set(failing)
        self.open = True
        self.writes: List[str] = []
        self.keeps = dict.fromkeys(ALL_OUTPUTS, 1)
        self.gate = threading.Event()
        if not held:
            self.gate.set()

    def is_open(self) -> bool:
        return self.open

    def close(self) -> None:
        self.open = False

    def stats(self) -> Tuple[int, int, None]:
        """What the window asks the port after a reset."""
        return 0, 0, None

    def set_param(self, name: str, value: int) -> None:
        self.gate.wait(_HOLD_S)
        if name in self.failing:
            raise SerialException("port in trouble")
        self.writes.append(name)
        self.keeps[name] = value

    def ask_setpoint(self, name: str) -> int:
        return self.keeps[name]


class _HeaterThatFails(_Heater):
    """A heater whose port gives out after some writes."""

    def __init__(self, writes_before_failing: int) -> None:
        super().__init__()
        self.writes_left = writes_before_failing

    def set_param(self, name: str, value: int) -> None:
        if self.writes_left <= 0:
            self.fails = True
        self.writes_left -= 1
        super().set_param(name, value)


def _controller() -> ScanController:
    config = AppConfig()
    config.ug1_settle_s = 0.0
    return ScanController(config)


def _let_the_resets_run(ctrl: ScanController) -> None:
    """Every reset runs to its end — the one that waited for it too."""
    app = QApplication.instance()
    for _ in range(_MAX_RESETS):
        worker = ctrl.reset_worker
        if worker is not None:
            assert worker.wait(_THREAD_WAIT_MS)
        app.processEvents()
        if not ctrl.is_resetting:
            return
    pytest.fail("the resets did not come to an end")


def _label_names(window: Any) -> List[str]:
    """The outputs the warning of the top row names."""
    text = window.outputs_warning_label.text()
    return [name for name in ALL_OUTPUTS if name in text]


def _not_reset(*names: str) -> str:
    return t("health.Stopped_not_reset", channels=", ".join(names))


@pytest.fixture
def window(window: MainWindow) -> Iterator[MainWindow]:
    window.app_config.ug1_settle_s = 0.0
    yield window
    window.conn_mgr._client = None


class TestTwoResetsOneAfterTheOther:

    def test_the_later_one_has_the_last_word(self) -> None:
        earlier = ResetOutcome(zeroed=(OUTPUT_SCREEN, OUTPUT_ANODE),
                               failed=(OUTPUT_GRID, OUTPUT_HEATER_VOLTAGE))
        later = ResetOutcome(zeroed=(OUTPUT_GRID,), failed=(OUTPUT_ANODE,))
        assert combined(earlier, later) == ResetOutcome(
            zeroed=(OUTPUT_SCREEN, OUTPUT_GRID),
            failed=(OUTPUT_ANODE, OUTPUT_HEATER_VOLTAGE))

    def test_outputs_are_listed_in_the_order_of_a_reset(self) -> None:
        assert in_reset_order([
            OUTPUT_HEATER_CURRENT, "X2", OUTPUT_GRID, "A1", OUTPUT_SCREEN,
            OUTPUT_GRID]) == (OUTPUT_SCREEN, OUTPUT_GRID,
                              OUTPUT_HEATER_CURRENT, "A1", "X2")

    @pytest.mark.parametrize("by_preheat, left", [
        (True, HEATER_OUTPUTS), (False, HV_OUTPUTS)])
    def test_what_a_run_given_up_leaves(self, by_preheat: bool,
                                        left: tuple) -> None:
        assert left_live(by_preheat) == ResetOutcome(failed=left)


class TestAStopAfterAStopIsNotDropped:
    """A reset asked for while another runs gets the outputs that one does
    not go through, right after it."""

    def test_the_heater_goes_off_after_a_reset_that_kept_it(self) -> None:
        ctrl = _controller()
        told: List[ResetOutcome] = []
        ctrl.reset_outcome.connect(told.append)
        port = _Port(held=True)
        assert ctrl.reset_outputs(port, reset_heater=False) is None
        assert ctrl.reset_outputs(port, reset_heater=True) is None
        port.gate.set()
        _let_the_resets_run(ctrl)
        assert port.writes == list(HV_OUTPUTS + HEATER_OUTPUTS)
        assert told == [HV_ZEROED, ResetOutcome(zeroed=HEATER_OUTPUTS)]

    @pytest.mark.parametrize("failing", [(), (OUTPUT_SCREEN,)], ids=["all of it", "in part"])
    def test_the_end_of_a_reset_is_told_once_however_it_went(self, failing: Sequence[str]) -> None:
        ctrl = _controller()
        ended: List[bool] = []
        ctrl.reset_finished.connect(lambda: ended.append(True))
        ctrl.reset_outputs(_Port(failing=failing), reset_heater=False)
        _let_the_resets_run(ctrl)
        assert ended == [True]

    def test_what_the_running_reset_goes_through_is_not_asked_again(
            self) -> None:
        ctrl = _controller()
        told: List[ResetOutcome] = []
        ctrl.reset_outcome.connect(told.append)
        port = _Port(held=True)
        ctrl.reset_outputs(port, reset_heater=True)
        assert ctrl.reset_outputs(port, reset_heater=False) is None
        port.gate.set()
        _let_the_resets_run(ctrl)
        assert port.writes == list(ALL_OUTPUTS)
        assert told == [ResetOutcome(zeroed=ALL_OUTPUTS)]

    def test_a_reset_that_failed_lets_the_waiting_one_run(self) -> None:
        ctrl = _controller()
        told: List[ResetOutcome] = []
        ctrl.reset_outcome.connect(told.append)
        port = _Port(failing=[OUTPUT_SCREEN], held=True)
        ctrl.reset_outputs(port, reset_heater=False)
        ctrl.reset_outputs(port, reset_heater=True)
        port.gate.set()
        _let_the_resets_run(ctrl)
        assert port.writes == [OUTPUT_GRID, OUTPUT_ANODE,
                               OUTPUT_HEATER_VOLTAGE, OUTPUT_HEATER_CURRENT]
        assert told == [
            ResetOutcome(zeroed=(OUTPUT_GRID, OUTPUT_ANODE),
                         failed=(OUTPUT_SCREEN,)),
            ResetOutcome(zeroed=HEATER_OUTPUTS)]

    def test_a_reset_that_failed_still_says_over_last(self) -> None:
        """The waiting reset listens to ``over`` alone: it comes once, after
        ``failed`` too."""
        heard: List[str] = []
        worker = ResetWorker(_Port(failing=[OUTPUT_SCREEN]), -24.0,
                             ug1_settle_s=0.0)
        worker.outcome.connect(lambda _outcome: heard.append("outcome"))
        worker.failed.connect(lambda _message: heard.append("failed"))
        worker.over.connect(lambda: heard.append("over"))
        worker.start()
        assert worker.wait(_THREAD_WAIT_MS)
        QApplication.instance().processEvents()
        assert heard == ["outcome", "failed", "over"]

    def test_a_reset_says_over_even_where_its_failure_cannot_be_told(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Lost with whatever else went wrong, the word would leave the reset
        that waits for it - the heater of a stop - unsent."""
        def no_words(_failure: Exception) -> str:
            raise LookupError("there is no such text")

        def goes_wrong(_worker: ResetWorker) -> ResetOutcome:
            raise RuntimeError("nobody has foreseen this")

        monkeypatch.setattr("app.workers.told_to_the_user", no_words)
        monkeypatch.setattr(ResetWorker, "_reset", goes_wrong)
        heard: List[str] = []
        worker = ResetWorker(_Port(), -24.0, ug1_settle_s=0.0)
        worker.over.connect(lambda: heard.append("over"))
        with pytest.raises(LookupError):
            worker.run()
        assert heard == ["over"]

    def test_a_waiting_reset_whose_port_closed_reached_nothing(self) -> None:
        ctrl = _controller()
        told: List[ResetOutcome] = []
        ctrl.reset_outcome.connect(told.append)
        port = _Port(held=True)
        ctrl.reset_outputs(port, reset_heater=False)
        ctrl.reset_outputs(port, reset_heater=True)
        port.close()
        port.gate.set()
        _let_the_resets_run(ctrl)
        assert port.writes == list(HV_OUTPUTS)
        assert told == [HV_ZEROED, ResetOutcome(failed=HEATER_OUTPUTS)]

    def test_a_waiting_reset_the_shutdown_drops_reached_nothing(self) -> None:
        ctrl = _controller()
        told: List[ResetOutcome] = []
        ctrl.reset_outcome.connect(told.append)
        port = _Port(held=True)
        ctrl.reset_outputs(port, reset_heater=False)
        ctrl.reset_outputs(port, reset_heater=True)
        port.gate.set()
        assert ctrl.reset_worker.wait(_THREAD_WAIT_MS)
        ctrl.shutdown()
        QApplication.instance().processEvents()
        assert port.writes == list(HV_OUTPUTS)
        assert ResetOutcome(failed=HEATER_OUTPUTS) in told
        assert not ctrl.is_resetting

    def test_the_waiting_reset_starts_once_the_one_before_has_ended(
            self) -> None:
        """The last word of a reset can come while its thread is still
        on its way out: the reset that waited starts then, not at some
        later word that may never come."""
        ctrl = _controller()
        port = _Port(held=True)
        ctrl.reset_outputs(port, reset_heater=False)
        ctrl.reset_outputs(port, reset_heater=True)
        first = ctrl.reset_worker
        threading.Timer(0.2, port.gate.set).start()
        ctrl._start_the_queued_reset()
        assert ctrl.reset_worker is not first
        _let_the_resets_run(ctrl)
        assert port.writes == list(HV_OUTPUTS + HEATER_OUTPUTS)

    def test_the_tester_is_busy_while_a_reset_waits(self) -> None:
        ctrl = _controller()
        port = _Port(held=True)
        ctrl.reset_outputs(port, reset_heater=False)
        ctrl.reset_outputs(port, reset_heater=True)
        port.gate.set()
        assert ctrl.reset_worker.wait(_THREAD_WAIT_MS)
        # the first reset has ended, the one waiting for it not begun
        assert not ctrl.reset_worker.isRunning()
        assert ctrl.is_resetting
        _let_the_resets_run(ctrl)
        assert not ctrl.is_resetting

    @pytest.mark.parametrize("resetting, owner", [
        (True, HW_BUSY_RESET), (False, None)])
    def test_the_arbiter_of_the_window_asks_about_it(
            self, window: Any, monkeypatch: pytest.MonkeyPatch,
            resetting: bool, owner: Optional[str]) -> None:
        monkeypatch.setattr(ScanController, "is_resetting",
                            property(lambda _ctrl: resetting))
        assert window._hw_busy_reason() == owner

    @pytest.mark.parametrize("first, second", [
        ("_stop_keep_heater", "_stop_and_heater_off"),
        ("_stop_and_heater_off", "_stop_keep_heater")])
    def test_the_line_waits_for_the_outputs_of_both_stops(
            self, rig: _Rig, first: str, second: str) -> None:
        getattr(rig.tab, first)()
        getattr(rig.tab, second)()
        rig.tab.on_reset_outcome(HV_ZEROED)
        assert rig.tab.run.progress_label.text() == t("health.Stopped_resetting")
        rig.tab.on_reset_outcome(ResetOutcome(zeroed=HEATER_OUTPUTS))
        assert rig.tab.run.progress_label.text() == t("health.Stopped_heater_off")

    def test_a_heater_the_second_reset_did_not_reach_is_named(
            self, rig: _Rig) -> None:
        rig.tab._stop_keep_heater()
        rig.tab._stop_and_heater_off()
        rig.tab.on_reset_outcome(HV_ZEROED)
        rig.tab.on_reset_outcome(ResetOutcome(failed=HEATER_OUTPUTS))
        assert rig.tab.run.progress_label.text() == _not_reset(*HEATER_OUTPUTS)

    def test_a_stop_after_the_answer_waits_afresh(self, rig: _Rig) -> None:
        """What the reset of the stop before reached is not taken for an
        answer to this one."""
        rig.tab._stop_keep_heater()
        rig.tab.on_reset_outcome(HV_ZEROED)
        rig.tab._stop_and_heater_off()
        assert rig.tab.run.progress_label.text() == t("health.Stopped_resetting")
        rig.tab.on_reset_outcome(ResetOutcome(zeroed=HEATER_OUTPUTS))
        assert rig.tab.run.progress_label.text() == t("health.Stopped_resetting")
        rig.tab.on_reset_outcome(ResetOutcome(zeroed=ALL_OUTPUTS))
        assert rig.tab.run.progress_label.text() == t("health.Stopped_heater_off")

    def test_in_the_window(self, window: Any) -> None:
        """The scene of the finding: Stop, and at once Stop + heater off."""
        port = _Port(held=True)
        window.conn_mgr._client = port
        window.health_tab._stop_keep_heater()
        window.health_tab._stop_and_heater_off()
        port.gate.set()
        _let_the_resets_run(window.scan_ctrl)
        assert port.writes == list(HV_OUTPUTS + HEATER_OUTPUTS)
        assert window.health_tab.run.progress_label.text() == t(
            "health.Stopped_heater_off")
        assert window.outputs_warning_label.isHidden()


class TestALaterResetTakesOffTheStopLineWhatItReached:

    def test_outputs_not_reset_go_as_a_later_reset_reaches_them(
            self, rig: _Rig) -> None:
        rig.tab._stop_keep_heater()
        rig.tab.on_reset_outcome(HV_FAILED)
        assert rig.tab.run.progress_label.text() == _not_reset(*HV_OUTPUTS)
        rig.tab.on_reset_outcome(ResetOutcome(zeroed=(OUTPUT_SCREEN,)))
        assert rig.tab.run.progress_label.text() == _not_reset(OUTPUT_GRID,
                                                            OUTPUT_ANODE)
        rig.tab.on_reset_outcome(ResetOutcome(zeroed=ALL_OUTPUTS))
        assert rig.tab.run.progress_label.text() == t("health.Stopped_heater_off")

    def test_a_later_reset_that_keeps_the_heater(self, rig: _Rig) -> None:
        rig.tab._stop_keep_heater()
        rig.tab.on_reset_outcome(HV_FAILED)
        rig.tab.on_reset_outcome(HV_ZEROED)
        assert rig.tab.run.progress_label.text() == t(
            "health.Stopped_keep_heater")

    def test_a_later_failure_is_not_the_stop_s(self, rig: _Rig) -> None:
        """The top row names it; the line stays with what the stop left."""
        rig.tab._stop_keep_heater()
        rig.tab.on_reset_outcome(HV_FAILED)
        rig.tab.on_reset_outcome(ResetOutcome(failed=HEATER_OUTPUTS))
        assert rig.tab.run.progress_label.text() == _not_reset(*HV_OUTPUTS)

    def test_a_heater_turned_off_later_is_said(self, rig: _Rig) -> None:
        rig.tab._stop_keep_heater()
        rig.tab.on_reset_outcome(HV_ZEROED)
        rig.tab.on_reset_outcome(ResetOutcome(zeroed=HEATER_OUTPUTS))
        assert rig.tab.run.progress_label.text() == t("health.Stopped_heater_off")

    def test_the_heater_is_off_only_with_both_channels(self, rig: _Rig
                                                       ) -> None:
        rig.tab._stop_keep_heater()
        rig.tab.on_reset_outcome(HV_ZEROED)
        rig.tab.on_reset_outcome(ResetOutcome(
            zeroed=(OUTPUT_HEATER_VOLTAGE,)))
        assert rig.tab.run.progress_label.text() == t(
            "health.Stopped_keep_heater")

    def test_after_just_disconnect_the_line_stays_until_a_reset_reaches(
            self, rig: _Rig) -> None:
        rig.tab.run.goes_on = True
        rig.tab.on_abandoned()
        # what the window names in its top row when it disconnects
        rig.tab.on_reset_outcome(left_live(by_preheat=False))
        assert rig.tab.run.progress_label.text() == t("health.Stopped_abandoned")
        rig.tab.on_reset_outcome(ResetOutcome(zeroed=ALL_OUTPUTS))
        assert rig.tab.run.progress_label.text() == t("health.Stopped_heater_off")

    def test_a_test_given_up_left_its_high_voltage(self, rig: _Rig) -> None:
        rig.tab.run.goes_on = True
        rig.tab.on_abandoned()
        rig.tab.on_reset_outcome(ResetOutcome(zeroed=(OUTPUT_ANODE,)))
        assert rig.tab.run.progress_label.text() == _not_reset(OUTPUT_SCREEN,
                                                            OUTPUT_GRID)

    def test_a_wait_for_a_preheat_given_up_left_the_heater(
            self, rig: _Rig) -> None:
        rig.wait_for_preheat()
        rig.tab.on_abandoned()
        rig.tab.on_reset_outcome(HV_ZEROED)
        assert rig.tab.run.progress_label.text() == _not_reset(*HEATER_OUTPUTS)

    def test_in_the_window(self, window: Any) -> None:
        """The scene of the finding: Stop on a dead port, the port comes
        back, "Reset all" gets through."""
        window.conn_mgr._client = SimpleNamespace(is_open=lambda: False)
        window.health_tab._stop_keep_heater()
        assert window.health_tab.run.progress_label.text() == _not_reset(
            *HV_OUTPUTS)
        assert _label_names(window) == list(HV_OUTPUTS)
        port = _Port()
        window.conn_mgr._client = port
        window._on_reset_all_clicked()
        assert port.writes == list(ALL_OUTPUTS)
        assert window.outputs_warning_label.isHidden()
        assert window.health_tab.run.progress_label.text() == t(
            "health.Stopped_heater_off")


class TestAFailedPreheatNamesTheHeater:

    def test_a_preheat_that_wrote_nothing_commanded_nothing(self) -> None:
        worker = _preheat(_Heater(fails=True))
        assert not worker.heater_commanded
        worker.run()
        assert worker.said == ["failed"]
        assert not worker.heater_commanded

    def test_a_write_that_failed_may_have_reached_the_tester(self) -> None:
        worker = _preheat(_HeaterThatFails(writes_before_failing=0))
        worker.run()
        assert worker.said == ["failed"]
        assert worker.heater_commanded

    @pytest.mark.parametrize("commanded, named", [
        (True, list(HEATER_OUTPUTS)), (False, [])])
    def test_the_window_names_the_heater_it_left(
            self, window: Any, commanded: bool, named: List[str]) -> None:
        window.scan_ctrl._preheat_worker = SimpleNamespace(
            heater_commanded=commanded)
        try:
            window._on_preheat_failed("port gone")
        finally:
            window.scan_ctrl._preheat_worker = None
        assert _label_names(window) == named

    def test_in_the_window(self, window: Any,
                           monkeypatch: pytest.MonkeyPatch,
                           no_dialogs: List[str]) -> None:
        """The scene of the finding: the port fails in the middle of the
        ramp."""
        monkeypatch.setattr("app.workers._interruptible_sleep",
                            lambda seconds, stop: False)
        port = _HeaterThatFails(writes_before_failing=2)
        window.scan_ctrl.start_preheat(port, 6.3, 0.0, 1)
        assert window.scan_ctrl.preheat_worker.wait(_THREAD_WAIT_MS)
        QApplication.instance().processEvents()
        assert port.uh > 0
        assert _label_names(window) == list(HEATER_OUTPUTS)
        assert no_dialogs

    def test_the_next_one_that_is_obeyed_takes_the_name_off(
            self, window: Any, monkeypatch: pytest.MonkeyPatch, no_dialogs: List[str]) -> None:
        """"Uh, Ih not reset" stood in red through the whole of the next
        preheat, and of the scan after it."""
        monkeypatch.setattr("app.workers._interruptible_sleep", lambda seconds, stop: False)
        window._note_reset_outcome(ResetOutcome(failed=(OUTPUT_ANODE, *HEATER_OUTPUTS)))
        window.scan_ctrl.start_preheat(_Heater(), 6.3, 0.0, 1)
        assert window.scan_ctrl.preheat_worker.wait(_THREAD_WAIT_MS)
        QApplication.instance().processEvents()
        # (what else was not reset is still not)
        assert _label_names(window) == [OUTPUT_ANODE]
