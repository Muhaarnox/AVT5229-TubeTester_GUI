"""The tester keeps its setpoints whether anybody is connected or not, so the
window does not let the port go over a tube under voltage in silence.

"Disconnect" with 250 V put on by hand closed the port without a word, and
so did the window closed on a port that had failed: what its last reset did
not reach went to the log alone. "Just disconnect" in the middle of a scan
did the opposite of what was chosen, five times of five: it stopped the scan,
took the outputs off and kept the port. And a window closed in the middle of
a scan alarmed of a voltage that was off already: the end of the scan came
after the port was closed, and asked it for a reset.

Nor over a heater: with nobody driving, the tube of the last test was heated
until somebody looked at the tester again. One that is off is not asked about.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pytest
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QMessageBox

from app.hw_ownership import (
    HW_BUSY_HEALTH, HW_BUSY_LABEL_KEYS, HW_BUSY_PREHEAT, HW_BUSY_RESET, HW_BUSY_SCAN, HW_BUSY_TOKENS,
)
from app.main_window import MainWindow
from app.main_window_connection import (
    DISCONNECT_ABANDON,
    DISCONNECT_CONTINUE,
    DISCONNECT_HEATER_ON,
    DISCONNECT_STOP,
)
from app.workers import ResetWorker
from i18n_setup import t
from lm19.safe_reset import (
    ALL_OUTPUTS,
    HEATER_OUTPUTS,
    HV_OUTPUTS,
    NoAnswer,
    ResetOutcome,
    heater_left,
    voltages_left,
)
from lm19.simulator.faults import (
    COMM_FAULT_PORT_ERROR,
    COMM_FAULT_SILENCE,
    UNTIL_CLEARED,
    FaultInjection,
)
from lm19.simulator.session import SimulatorSession
from tests._at_the_window import AT_REST, Questions, put_on, stands, start_a_scan
from tests._fake_device import HoldsWhatItIsTold
from tests._sim_rig import wait_for

pytestmark = pytest.mark.smoke_ui

THE_PORT_FAILS = FaultInjection(comm_fault=COMM_FAULT_PORT_ERROR, comm_remaining=UNTIL_CLEARED)
NO_ANSWERS = FaultInjection(comm_fault=COMM_FAULT_SILENCE, comm_remaining=UNTIL_CLEARED)


class TestWhatTheTesterHolds:

    @pytest.mark.parametrize("anode, screen, left", [
        (0, 0, {}), (250, 0, {"Ua": 250}), (0, 200, {"Ug2": 200}), (250, 200, {"Ua": 250, "Ug2": 200})])
    @pytest.mark.parametrize("heater", [{}, {"Uh": 63}, {"Ih": 300}])
    def test_the_voltages_and_the_heater_each_by_itself(
            self, anode: int, screen: int, left: Dict[str, int], heater: Dict[str, int]) -> None:
        """The grid stands at its cutoff bias: that is its rest."""
        tester = HoldsWhatItIsTold()
        tester.sets.update(Ua=anode, Ug2=screen, Ug1=2400, **heater)
        assert voltages_left(tester) == left
        assert heater_left(tester) == heater

    @pytest.mark.parametrize("answers", [(0, 50), (50, 0)])
    def test_one_answer_does_not_call_an_output_off(self, answers: tuple) -> None:
        """An answer has no checksum: a digit lost on the way makes 0 of 50."""
        said = {"Ua": list(answers), "Ug2": [0, 0]}
        tester = MagicMock(ask_setpoint=lambda name: said[name].pop(0))
        assert voltages_left(tester) == {"Ua": 50}

    def test_a_silent_tester_says_nothing(self) -> None:
        tester = MagicMock()
        tester.ask_setpoint.side_effect = ValueError("no answer")
        with pytest.raises(NoAnswer):
            voltages_left(tester)


HEATER = "Uh 6.3 V"
# what stands on the tube, and whether the window closes -> the buttons of
# the question, by their outcome
OVER = {
    "a voltage": (({"Ua": 250}, ""), False,
                  {DISCONNECT_STOP: "conn.Take_off_and_disconnect",
                   DISCONNECT_ABANDON: "conn.Disconnect_leaving_it",
                   DISCONNECT_CONTINUE: "conn.Stay_connected"}),
    "nobody knows what": ((None, ""), False,
                          {DISCONNECT_STOP: "conn.Take_off_and_disconnect",
                           DISCONNECT_ABANDON: "conn.Disconnect_leaving_it",
                           DISCONNECT_CONTINUE: "conn.Stay_connected"}),
    "a heater": (({}, HEATER), False,
                 {DISCONNECT_STOP: "conn.Heater_off_and_disconnect",
                  DISCONNECT_HEATER_ON: "conn.Disconnect_heater_on",
                  DISCONNECT_CONTINUE: "conn.Stay_connected"}),
    "both": (({"Ua": 250}, HEATER), False,
             {DISCONNECT_STOP: "conn.All_off_and_disconnect",
              DISCONNECT_HEATER_ON: "conn.Take_off_heater_on",
              DISCONNECT_ABANDON: "conn.Disconnect_leaving_all",
              DISCONNECT_CONTINUE: "conn.Stay_connected"}),
    "a heater, closing": (({}, HEATER), True,
                          {DISCONNECT_STOP: "conn.Heater_off_and_close",
                           DISCONNECT_HEATER_ON: "conn.Close_heater_on",
                           DISCONNECT_CONTINUE: "conn.Do_not_close"}),
}


class TestTheQuestion:

    @pytest.mark.parametrize("over, outcome", [
        (over, outcome) for over, (_left, _closing, buttons) in OVER.items()
        for outcome in (*buttons, None)])
    def test_each_button_is_an_outcome(self, window: MainWindow, questions: Questions,
                                       over: str, outcome: Optional[str]) -> None:
        """Enter takes everything off; a box that is closed changes nothing."""
        left, closing, buttons = OVER[over]
        questions.answer = t(buttons[outcome]) if outcome else None
        assert window._ask_what_to_leave(*left, closing=closing) == (outcome or DISCONNECT_CONTINUE)
        asked, = questions.asked
        assert asked["buttons"] == {t(key) for key in buttons.values()}
        assert asked["default"] == t(buttons[DISCONNECT_STOP])

    def test_it_names_what_stands_there(self, window: MainWindow, questions: Questions) -> None:
        window._ask_what_to_leave({"Ua": 250, "Ug2": 130}, HEATER)
        asked, = questions.asked
        assert all(word in asked["text"] for word in ("250", "130", t("common.Ua"), t("common.Ug2"), HEATER))
        assert asked["info"] == "\n".join((t("msg.Disconnect_voltage_left_stays"), t("msg.Heater_left_on_stays")))

    def test_a_window_that_closes_says_what_becomes_of_the_voltages(
            self, window: MainWindow, questions: Questions) -> None:
        """It asked about the heater alone, over 250 V put on by hand."""
        window._ask_what_to_leave({}, HEATER, closing=True)
        asked, = questions.asked
        assert asked["info"] == "\n".join((t("msg.Heater_left_on_stays"), t("msg.Closing_takes_the_voltages_off")))

    def test_or_that_nobody_knows(self, window: MainWindow, questions: Questions) -> None:
        window._ask_what_to_leave(None)
        asked, = questions.asked
        assert asked["text"] == t("msg.Disconnect_voltage_unknown")
        assert asked["info"] == t("msg.Disconnect_voltage_unknown_stays")


class TestDisconnectWithNobodyDriving:

    def test_a_tube_at_rest_is_let_go_without_a_word(
            self, window: MainWindow, tester: SimulatorSession, questions: Questions,
            told: List[tuple]) -> None:
        put_on(tester, Uh=0)
        window._toggle_connection()
        assert not window.conn_mgr.is_connected
        assert questions.asked == [] and told == []
        assert window.outputs_warning_label.isHidden()

    @pytest.mark.parametrize("answer, uh, goes", [
        ("conn.Heater_off_and_disconnect", 0, True), ("conn.Disconnect_heater_on", 63, True),
        ("conn.Stay_connected", 63, False)])
    def test_a_heater_that_is_on_is_asked_about(
            self, window: MainWindow, tester: SimulatorSession, questions: Questions,
            told: List[tuple], answer: str, uh: int, goes: bool) -> None:
        questions.answer = t(answer)
        window._toggle_connection()
        asked, = questions.asked
        assert f"{t('common.Uh')} 6.3 {t('common.V')}" in asked["text"]
        assert window.conn_mgr.is_connected is not goes
        assert stands(tester) == {**AT_REST, "Uh": uh}
        # left on by choice, it is no output a reset has missed: closing the
        # window after that would take it off against the answer
        assert window.outputs_warning_label.isHidden() and told == []

    @pytest.mark.parametrize("on", [{"Ua": 250, "Ug2": 200}, {"Ua": 250}, {"Ug2": 200}])
    @pytest.mark.parametrize("answer, was, uh", [
        ("conn.Take_off_and_disconnect", 0, 0), ("conn.All_off_and_disconnect", 63, 0),
        ("conn.Take_off_heater_on", 63, 63)])
    def test_taken_off_first(self, window: MainWindow, tester: SimulatorSession, questions: Questions,
                             told: List[tuple], on: Dict[str, int], answer: str, was: int, uh: int) -> None:
        """... with the heater, or without it."""
        put_on(tester, Ug1=730, Uh=was, **on)
        questions.answer = t(answer)
        window._toggle_connection()
        assert len(questions.asked) == 1 and told == []
        assert not window.conn_mgr.is_connected
        assert stands(tester) == {**AT_REST, "Uh": uh}
        assert window.outputs_warning_label.isHidden()

    def test_left_as_it_stands_and_named(self, window: MainWindow, tester: SimulatorSession,
                                         questions: Questions) -> None:
        put_on(tester, Ua=250, Ug1=730)
        questions.answer = t("conn.Disconnect_leaving_all")
        window._toggle_connection()
        assert not window.conn_mgr.is_connected
        assert stands(tester)["Ua"] == 250 and stands(tester)["Uh"] == 63
        assert window._unreset_outputs.names == ("Ua",)
        assert not window.outputs_warning_label.isHidden()

    def test_not_disconnected(self, window: MainWindow, tester: SimulatorSession,
                              questions: Questions) -> None:
        put_on(tester, Ua=250, Ug2=200, Ug1=730)
        questions.answer = t("conn.Stay_connected")
        window._toggle_connection()
        assert window.conn_mgr.is_connected and stands(tester)["Ua"] == 250
        assert window.outputs_warning_label.isHidden()

    def test_a_silent_tester_is_asked_about_too(self, window: MainWindow, tester: SimulatorSession,
                                                questions: Questions, told: List[tuple]) -> None:
        """What stands on the tube is not known: taking it off cannot be
        confirmed and keeps the port; leaving it names every output."""
        window.conn_mgr.client.read_param_timeout = 0.05
        put_on(tester, Ua=250, Ug2=200, Ug1=730)
        tester.set_faults(NO_ANSWERS)
        questions.answer = t("conn.Take_off_and_disconnect")
        window._toggle_connection()
        assert questions.asked[0]["text"] == t("msg.Disconnect_voltage_unknown")
        assert window.conn_mgr.is_connected
        assert told == [("critical", t("msg.Emergency_zero_failed", channels=", ".join(HV_OUTPUTS)))]
        questions.answer = t("conn.Disconnect_leaving_it")
        window._toggle_connection()
        assert not window.conn_mgr.is_connected and window._unreset_outputs.names == HV_OUTPUTS


    def test_one_that_answers_again_is_asked_about_its_heater(
            self, window: MainWindow, questions: Questions, monkeypatch: pytest.MonkeyPatch) -> None:
        """The voltage taken off blindly: whether the heater is on is known now."""
        client = HoldsWhatItIsTold()
        client.sets.update(Ua=250, Uh=63)
        window.conn_mgr = MagicMock(is_connected=True, holds_a_port=True, client=client)
        silent = [True]
        ask = client.ask_setpoint

        def answers_later(name: str) -> int:
            if silent[0]:
                raise ValueError("Invalid response: ''")
            return ask(name)

        client.ask_setpoint = answers_later         # type: ignore[method-assign]
        rest = window._brought_to_rest
        monkeypatch.setattr(window, "_brought_to_rest", lambda **how: (silent.__setitem__(0, False), rest(**how))[1])
        questions.answer = t("conn.Take_off_and_disconnect")
        assert not window._may_leave_the_tester()           # (no such button: the box is closed)
        unknown, heater = questions.asked
        assert unknown["text"] == t("msg.Disconnect_voltage_unknown")
        assert t("conn.Heater_off_and_disconnect") in heater["buttons"]
        assert client.sets["Ua"] == 0 and client.sets["Uh"] == 63


class TestTheRunItWasToldToStopHasEnded:

    @pytest.mark.parametrize("owner, asked_about", [(HW_BUSY_SCAN, True), (HW_BUSY_PREHEAT, False)])
    def test_its_heater_is_asked_about(
            self, window: MainWindow, questions: Questions, owner: str, asked_about: bool) -> None:
        """"Stop and disconnect" of a scan leaves the heater to the answer; a
        warm-up that is stopped takes its own off."""
        client = HoldsWhatItIsTold()
        client.sets.update(Ua=250, Ug2=200, Uh=63)
        window.conn_mgr = MagicMock(is_connected=True, holds_a_port=True, client=client)
        questions.answer = t("conn.Disconnect_heater_on")
        window._begin_pending_disconnect(owner)
        window._poll_pending_disconnect()
        assert [t("conn.Disconnect_heater_on") in asked["buttons"] for asked in questions.asked] == [True] * asked_about
        assert client.sets["Ua"] == client.sets["Ug2"] == 0 and client.sets["Uh"] == (63 if asked_about else 0)
        window.conn_mgr.disconnect.assert_called_once()


class TestAResetIsWaitedFor:
    """Nothing to choose: it is over in a moment. What it left is asked about."""

    @pytest.mark.parametrize("left, closes", [({}, True), ({"Ua": 250}, False)])
    def test_without_a_question(self, window: MainWindow, questions: Questions,
                                monkeypatch: pytest.MonkeyPatch, left: Dict[str, int], closes: bool) -> None:
        client = HoldsWhatItIsTold()
        client.sets.update(left)
        window.conn_mgr = MagicMock(is_connected=True, holds_a_port=True, client=client)
        window._on_connected("COM7")
        busy = [HW_BUSY_RESET]
        monkeypatch.setattr(window, "_hw_busy_reason", lambda exclude="": busy[0])
        window._toggle_connection()
        assert questions.asked == [] and window._pending_disconnect_active()
        assert window.status_label.text() == t("conn.Disconnect_after_reset")
        window._poll_pending_disconnect()
        window.conn_mgr.disconnect.assert_not_called()
        busy[0] = None
        window._poll_pending_disconnect()
        assert not window._pending_disconnect_active()
        assert len(questions.asked) == (0 if closes else 1)
        assert window.conn_mgr.disconnect.called is closes
        assert client.writes == []
        if not closes:          # (the line has promised a disconnect)
            assert window.status_label.text() == t("conn.Connected", port="COM7")

    def test_after_an_emergency_stop_the_line_says_why_the_buttons_are_locked(
            self, window: MainWindow, tester: SimulatorSession) -> None:
        window._on_reset_all_clicked()
        window._say_connected()
        assert window.status_label.text() == t("conn.Emergency_stop")


class TestJustDisconnectInTheMiddleOfAScan:

    @pytest.fixture
    def saved(self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> List[Dict]:
        records: List[Dict] = []
        monkeypatch.setattr(window, "_save_and_display_measurement",
                            lambda measurement, points: records.append(measurement))
        return records

    def test_the_port_closes_and_the_tester_stays_as_it_stood(
            self, window: MainWindow, tester: SimulatorSession, questions: Questions,
            told: List[tuple], saved: List[Dict]) -> None:
        window.srk_measure_separately.setChecked(True)      # not measured: nobody is there
        start_a_scan(window)
        questions.answer = t("conn.Disconnect_only")
        window._toggle_connection()
        assert not window.conn_mgr.is_connected
        left = stands(tester)
        assert left["Ua"] > 0 and left["Ug2"] == 200 and left["Ug1"] < AT_REST["Ug1"]
        assert told == [] and window._unreset_outputs.names == HV_OUTPUTS
        assert window._hw_busy_reason() is None and window.run_btn.isEnabled()
        record, = saved
        assert len(record["points"]) >= 2
        assert not window._lets_the_tester_be

    def test_a_silent_tester_does_not_hold_the_port(
            self, window: MainWindow, tester: SimulatorSession, questions: Questions,
            told: List[tuple], saved: List[Dict]) -> None:
        """Its readings waited two seconds each, longer than a thread is
        waited for: the port stayed open over the choice."""
        start_a_scan(window)
        tester.set_faults(NO_ANSWERS)
        questions.answer = t("conn.Disconnect_only")
        window._toggle_connection()
        assert not window.conn_mgr.is_connected and told == []
        assert len(saved) == 1


class TestJustDisconnectInTheMiddleOfAnSRK:

    def test_says_nothing_after_the_choice(
            self, window: MainWindow, tester: SimulatorSession, questions: Questions,
            told: List[tuple]) -> None:
        """What the measurement said last was heard with the port closed, and
        asked it for a reset: "the reset was NOT done" popped up."""
        window.srk_repeats.setValue(50)
        window._measure_srk()
        wait_for(lambda: tester.device._setpoint["Ua"] > 0)
        questions.answer = t("conn.Disconnect_only")
        window._toggle_connection()
        assert not window.conn_mgr.is_connected
        assert t("srk.Stopped") in window.srk_label.text()
        looked: List[int] = []
        wait_for(lambda: len(looked.append(1) or looked) > 20)      # (the queue is empty)
        assert told == [] and window._unreset_outputs.names == HV_OUTPUTS
        assert stands(tester)["Ua"] > 0
        # (no preheat was stopped, and the heater is on)
        assert window.heater_row.state != t("heat.Stopped")


def test_just_disconnect_in_the_middle_of_a_preheat_leaves_the_heater_on(
        window: MainWindow, tester: SimulatorSession, questions: Questions, told: List[tuple]) -> None:
    """... and the row of the heater does not say that it was stopped."""
    window.preheat_enabled.setChecked(True)
    window._start_preheat()
    wait_for(lambda: stands(tester)["Uh"] > 0)
    questions.answer = t("conn.Disconnect_only")
    window._toggle_connection()
    assert not window.conn_mgr.is_connected and stands(tester)["Uh"] > 0
    assert window.heater_row.state == t("heat.On") and window.heater_row.progress.value() == 0


class TestTheRunEndsUnderTheQuestion:
    """The question whether to disconnect stands for as long as it likes, and
    names what stays on the tube with the run it was asked over."""

    @pytest.fixture
    def drives(self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> Dict[str, Optional[str]]:
        state: Dict[str, Optional[str]] = {"it": HW_BUSY_PREHEAT}
        monkeypatch.setattr(window, "_hw_busy_reason", lambda exclude="": state["it"])
        return state

    def test_just_disconnect_is_asked_of_the_next_one(
            self, window: MainWindow, tester: SimulatorSession, questions: Questions, told: List[tuple],
            drives: Dict[str, Optional[str]], monkeypatch: pytest.MonkeyPatch) -> None:
        """Of a preheat it leaves the heater. The test that had waited for it
        had begun, and 250 V stayed on the tube."""
        monkeypatch.setattr(window, "_abandon_workers_for_disconnect", lambda: True)
        questions.answer = t("conn.Disconnect_only")
        questions.under_it = lambda: drives.update(it=HW_BUSY_HEALTH)
        window._toggle_connection()
        first, second = questions.asked
        assert first["info"] == t("msg.Disconnect_only_keeps_heater")
        assert second["info"] == t("msg.Disconnect_only_keeps_hv")
        assert t(HW_BUSY_LABEL_KEYS[HW_BUSY_HEALTH]) in second["text"]
        assert not window.conn_mgr.is_connected and window._unreset_outputs.names == HV_OUTPUTS

    @pytest.mark.parametrize("then", [HW_BUSY_HEALTH, HW_BUSY_SCAN])
    def test_stop_goes_to_whatever_runs_by_then(
            self, window: MainWindow, tester: SimulatorSession, questions: Questions,
            drives: Dict[str, Optional[str]], monkeypatch: pytest.MonkeyPatch, then: str) -> None:
        stopped: List[str] = []
        monkeypatch.setattr(window, "_stop_owner_for_disconnect", stopped.append)
        questions.answer = t("conn.Busy_stop_disconnect")
        questions.under_it = lambda: drives.update(it=then)
        window._toggle_connection()
        assert stopped == [then] and len(questions.asked) == 1
        assert window._pending_disconnect_active() and window._pending_disconnect_owner == then
        window._pending_disconnect_timer.stop()

    @pytest.mark.parametrize("answer", ["conn.Busy_stop_disconnect", "conn.Disconnect_only"])
    def test_with_nothing_running_any_more_it_is_about_the_tube(
            self, window: MainWindow, tester: SimulatorSession, questions: Questions,
            drives: Dict[str, Optional[str]], answer: str) -> None:
        put_on(tester, Ua=150, Ug1=1000)
        questions.answer = t(answer)
        questions.under_it = lambda: drives.update(it=None)
        window._toggle_connection()
        assert len(questions.asked) == 2 and "150 V" in questions.asked[1]["text"]
        assert window.conn_mgr.is_connected             # (the second box was closed)


class TestTheWindowCloses:

    @staticmethod
    def _close(window: MainWindow) -> bool:
        """As the cross in its corner does; whether it was let."""
        event = QCloseEvent()
        window.closeEvent(event)
        return event.isAccepted()

    @pytest.mark.parametrize("line", [THE_PORT_FAILS, NO_ANSWERS])
    def test_over_a_lost_line_it_names_what_may_stay_live(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple],
            line: FaultInjection) -> None:
        """The heater among it: nobody could say whether it was on, and nobody
        said that."""
        put_on(tester, Ua=250, Ug2=200, Ug1=730)
        tester.set_faults(line)
        assert self._close(window)
        assert told == [("critical", t("msg.Closing_leaves_outputs", channels=", ".join(ALL_OUTPUTS)))]
        assert stands(tester)["Ua"] == (250 if line is THE_PORT_FAILS else 0)

    def test_with_its_adapter_pulled_out_as_well(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple]) -> None:
        """A scan ended at the question about its port: the anode, the grid and
        the screen were named, and not the 6.3 V that stood with them."""
        put_on(tester, Ua=250, Ug2=200, Ug1=730)
        window.conn_mgr.client.ser = None
        assert self._close(window)
        assert told == [("critical", t("msg.Closing_leaves_outputs", channels=", ".join(ALL_OUTPUTS)))]

    @pytest.mark.parametrize("answer, uh", [("conn.Close_heater_on", 63), ("conn.Heater_off_and_close", 0)])
    def test_over_a_healthy_one_it_takes_the_voltage_off(
            self, window: MainWindow, tester: SimulatorSession, questions: Questions,
            told: List[tuple], answer: str, uh: int) -> None:
        """... without a question; about the heater it asks."""
        put_on(tester, Ua=250, Ug2=200, Ug1=730)
        questions.answer = t(answer)
        assert self._close(window)
        assert len(questions.asked) == 1
        assert stands(tester) == {**AT_REST, "Uh": uh} and told == []
        assert window.conn_mgr.client is None

    def test_over_a_heater_it_may_stay_open(
            self, window: MainWindow, tester: SimulatorSession, questions: Questions) -> None:
        questions.answer = t("conn.Do_not_close")
        assert not self._close(window)
        assert window.conn_mgr.is_connected and stands(tester)["Uh"] == 63
        assert not window._heater_goes_with_the_run

    def test_a_run_and_its_heater_are_asked_about_at_once(
            self, window: MainWindow, tester: SimulatorSession, questions: Questions) -> None:
        """Asked about the heater after "stop and close", the scan went on
        under that question, and for good after "do not close"."""
        start_a_scan(window)
        assert not self._close(window)                      # (the box is closed without an answer)
        asked, = questions.asked
        assert t("msg.Heater_left_on", heater="Uh 6.3 V") in asked["text"]
        assert t("msg.Heater_left_on_stays") in asked["info"]
        assert asked["buttons"] == {
            t("conn.Stop_heater_off_and_close"), t("conn.Stop_and_close_heater_on"),
            t("conn.Busy_continue", subsystem=t(HW_BUSY_LABEL_KEYS[HW_BUSY_SCAN]))}
        assert window.scan_ctrl.scan_worker.isRunning() and not window.scan_ctrl.scan_was_stopped
        questions.answer = t("conn.Stop_heater_off_and_close")
        assert self._close(window)
        assert stands(tester) == {**AT_REST, "Uh": 0}

    def test_a_heater_the_question_knew_nothing_of_goes_too(
            self, window: MainWindow, tester: SimulatorSession, questions: Questions,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """Nobody has been asked whether it is to stay on."""
        start_a_scan(window)
        monkeypatch.setattr(window, "_heater_left_by_closing", lambda *, over_a_run: "")
        questions.answer = t("conn.Stop_and_close")
        assert self._close(window)
        assert stands(tester)["Uh"] == 0

    def test_over_a_tube_at_rest_it_asks_nothing(
            self, window: MainWindow, tester: SimulatorSession, questions: Questions, told: List[tuple]) -> None:
        put_on(tester, Uh=0)
        assert self._close(window)
        assert questions.asked == [] and told == []

    def test_kept_back_for_its_calibration_it_goes_on(
            self, window: MainWindow, tester: SimulatorSession, questions: Questions,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """"Cancel" at the first question of all: nothing is asked behind it, and
        nothing taken off."""
        put_on(tester, Ua=250, Uh=63)
        monkeypatch.setattr(window.calibration_tab, "prompt_save_if_dirty", lambda: False)
        assert not self._close(window)
        assert questions.asked == [] and (stands(tester)["Ua"], stands(tester)["Uh"]) == (250, 63)
        assert window.conn_mgr.is_connected and not window._lets_the_tester_be

    def test_a_command_lost_on_the_way_is_sent_again(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple]) -> None:
        put_on(tester, Ua=250, Uh=0)
        link = window.conn_mgr.client
        send, sent = link.set_param, []

        def loses_the_anode_once(name: str, value: int, **more: Any) -> None:
            sent.append(name)
            if name != "Ua" or sent.count("Ua") > 1:
                send(name, value, **more)

        link.set_param = loses_the_anode_once       # type: ignore[method-assign]
        assert self._close(window)
        assert stands(tester)["Ua"] == 0 and sent.count("Ua") == 2 and told == []

    def test_outputs_left_live_before_are_named_again(
            self, window: MainWindow, told: List[tuple]) -> None:
        """The port was let go over them: the top row goes with the window."""
        window._note_reset_outcome(ResetOutcome(failed=("Ua",)))
        assert self._close(window)
        assert told == [("critical", t("msg.Closing_leaves_outputs", channels="Ua"))]

    def test_a_heater_somebody_had_asked_off_goes_too(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple]) -> None:
        window._note_reset_outcome(ResetOutcome(zeroed=HV_OUTPUTS, failed=HEATER_OUTPUTS))
        assert self._close(window)
        assert stands(tester)["Uh"] == 0 and told == []

    @pytest.mark.parametrize("by", ["the stop of the warm-up", "the stop of the Health tab",
                                    "an emergency stop"])
    def test_a_heater_being_switched_off_goes_off(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple], by: str) -> None:
        """Its reset was on the way as the window closed over it, half a second
        after the click. What that came to was heard when the heater had been
        left on already - in silence."""
        put_on(tester, Ua=250, Ug2=200, Ug1=730)
        {"the stop of the warm-up": window.preheat_stop_btn.click,
         "the stop of the Health tab": window.health_tab._stop_and_heater_off,
         "an emergency stop": window._on_reset_all_clicked}[by]()
        assert window.scan_ctrl.is_resetting
        assert self._close(window)
        assert stands(tester) == {**AT_REST, "Uh": 0}
        # (the reset that closing pushed aside is no failure of the stop)
        assert told == []

    def test_a_heater_sent_after_the_zeros_of_an_emergency_stop_goes(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple],
            monkeypatch: pytest.MonkeyPatch) -> None:
        """A run that had just asked whether to stop sends its setpoint after
        them, and the second pass waits for its end: the window closes first."""
        monkeypatch.setattr(window, "_a_run_still_writes", lambda: True)
        window._on_reset_all_clicked()
        assert stands(tester)["Uh"] == 0 and not window.scan_ctrl.is_resetting
        put_on(tester, Uh=63)
        assert self._close(window)
        assert stands(tester)["Uh"] == 0 and told == []

    def test_a_heater_that_was_to_go_with_the_run_goes(
            self, window: MainWindow, tester: SimulatorSession, questions: Questions,
            told: List[tuple]) -> None:
        start_a_scan(window)
        window.preheat_stop_btn.click()
        assert window._heater_goes_with_the_run
        questions.answer = t("conn.Stop_and_close")
        assert self._close(window)
        assert stands(tester) == {**AT_REST, "Uh": 0} and told == []

    def test_a_reset_that_does_not_end_is_not_called_done(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        """Nobody will hear what it comes to."""
        heard: List[ResetOutcome] = []
        stuck = ResetWorker(MagicMock(), -24.0, reset_heater=True)
        monkeypatch.setattr(stuck, "isRunning", lambda: True)
        monkeypatch.setattr(stuck, "wait", lambda _ms: False)
        window.scan_ctrl._reset_worker = stuck
        window.scan_ctrl.reset_outcome.connect(heard.append)
        window.scan_ctrl.shutdown()
        assert [outcome.failed for outcome in heard] == [ALL_OUTPUTS]
        assert window.scan_ctrl.reset_worker is stuck           # (a live thread is kept)
        window.scan_ctrl._reset_worker = None

    def test_the_question_about_the_heater_waits_for_its_turn_over_a_scan(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple],
            caplog: pytest.LogCaptureFixture) -> None:
        """An exchange of the scan that it pushed aside was a link that had
        failed: at the third the scan was broken off, and its points lost."""
        start_a_scan(window)
        with caplog.at_level(logging.WARNING, logger="lm19.scan"):
            for _ in range(20):
                assert window._heater_left_by_closing(over_a_run=True)
        assert [record.getMessage() for record in caplog.records] == []
        window._stop_scan()
        wait_for(lambda: not window.scan_in_progress, 8.0)

    def test_in_the_middle_of_a_scan(
            self, window: MainWindow, tester: SimulatorSession, questions: Questions,
            told: List[tuple], monkeypatch: pytest.MonkeyPatch) -> None:
        """Asked first. Then no alarm, no summary, no S/R/K of its own - and
        the points are kept."""
        saved: List[Dict] = []
        monkeypatch.setattr("app.main_window_scan.save_measurement",
                            lambda _tube, _lamp, record: saved.append(record))
        window.srk_measure_separately.setChecked(True)
        start_a_scan(window)
        questions.answer = t("conn.Busy_continue", subsystem=t(HW_BUSY_LABEL_KEYS[HW_BUSY_SCAN]))
        assert not self._close(window)
        assert window.scan_in_progress and window.conn_mgr.is_connected
        asked, = questions.asked
        assert asked["default"] == questions.answer
        assert t(HW_BUSY_LABEL_KEYS[HW_BUSY_SCAN]) in asked["text"]
        assert asked["info"].split("\n")[0] == t("msg.Closing_over_a_scan_leaves")

        questions.answer = t("conn.Stop_and_close_heater_on")
        assert self._close(window)
        assert told == [] and stands(tester) == {**AT_REST, "Uh": 63}
        record, = saved
        assert len(record["points"]) >= 2
        assert window.srk.worker is None and window.scan_ctrl.reset_worker is None

    @pytest.mark.parametrize("busy", [None, HW_BUSY_SCAN], ids=["at rest", "over a scan"])
    def test_its_question_about_the_heater_waits_for_its_turn_over_a_run_alone(
            self, window: MainWindow, questions: Questions, monkeypatch: pytest.MonkeyPatch,
            busy: Optional[str]) -> None:
        in_turn: List[bool] = []
        monkeypatch.setattr(window, "_hw_busy_reason", lambda exclude="": busy)
        monkeypatch.setattr(window, "_heater_left_by_closing",
                            lambda *, over_a_run: in_turn.append(over_a_run) or "")
        questions.answer = t("conn.Stop_and_close")
        assert window._may_close()
        assert in_turn == [busy is not None]

    @pytest.mark.parametrize("busy", sorted(HW_BUSY_TOKENS - {HW_BUSY_RESET}))
    def test_asks_over_whatever_drives_the_tester(
            self, window: MainWindow, questions: Questions, monkeypatch: pytest.MonkeyPatch, busy: str) -> None:
        monkeypatch.setattr(window, "_hw_busy_reason", lambda exclude="": busy)
        assert not window._may_close()
        asked, = questions.asked
        assert t(HW_BUSY_LABEL_KEYS[busy]) in asked["text"]
        # the points are those of a scan, and a warm-up has put no voltage on
        assert (t("msg.Closing_over_a_scan_leaves") == asked["info"]) is (busy == HW_BUSY_SCAN)
        assert (asked["info"] == "") is (busy == HW_BUSY_PREHEAT)
        questions.answer = t("conn.Stop_and_close")
        assert window._may_close()

    def test_asks_nothing_over_a_reset(self, window: MainWindow, questions: Questions,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(window.scan_ctrl, "_reset_worker", MagicMock(
            isRunning=lambda: True, reset_heater=True, order=None))
        assert window._hw_busy_reason() == HW_BUSY_RESET and window._may_close()
        assert questions.asked == []


@pytest.mark.parametrize("closing", [True, False])
def test_the_points_of_a_scan_that_failed_as_the_window_closes_are_kept(
        window: MainWindow, told: List[tuple], monkeypatch: pytest.MonkeyPatch,
        closing: bool) -> None:
    """Without a question: nobody is there to answer it, and what was measured
    is worth more than a click."""
    asked: List[bool] = []
    kept: List[int] = []
    monkeypatch.setattr(QMessageBox, "question", staticmethod(
        lambda *_a, **_k: (asked.append(True), QMessageBox.No)[1]))
    monkeypatch.setattr(window.srk, "compute_from_scan",
                        lambda points, *_a, **_k: kept.append(len(points)))
    window.plot_mgr.points = [
        {"ua": ua, "ug1": -8.0, "ug2": 250.0, "ia": ua / 10.0, "ig2": 1.0, "series_id": 0}
        for ua in (50.0, 100.0, 150.0)]
    window.scan_ctrl.points_of_the_run = window.plot_mgr.points
    window._lets_the_tester_be = closing
    window._on_scan_failed("the port has gone")
    assert (asked, kept) == (([], [3]) if closing else ([True], []))


def test_a_run_that_ends_while_the_window_lets_go_asks_for_no_reset(
        window: MainWindow, told: List[tuple]) -> None:
    """The voltage was taken off, or left on purpose: a reset asked of a port
    that is closed alarms of it."""
    asked: List[bool] = []
    window.scan_ctrl.reset_outputs = lambda _client, heater, order=None: asked.append(heater)
    window._lets_the_tester_be = True
    window._reset_outputs_after_scan(reset_heater=False)
    assert asked == [] and told == []
    window._lets_the_tester_be = False
    window._reset_outputs_after_scan(reset_heater=False)
    assert asked == [False]
