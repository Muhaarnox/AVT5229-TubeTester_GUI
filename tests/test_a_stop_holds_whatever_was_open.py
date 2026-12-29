"""An emergency stop holds, whatever was open when it was pressed.

Its button stands over every window of the program, and the program goes on
under a window that asks. So it is pressed under a question that a scan was
begun with, and "yes" is said after it; over the wizard that is stitching two
ranges; with the cable out, when it takes nothing off. A scan ran over the
stop then, the wizard put 168 V back a second after it, and 250 V stayed on
the tube when the cable was put back.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterator, List

import pytest
from serial import SerialException

from app.calibration_tab import _CHANNEL_ROWS
from app.main_window import MainWindow
from i18n_setup import t
from lm19.calibration import CAL_SET, CHANNEL_UA, CHANNEL_UG1
from lm19.constants import SIMULATED_PORT
from lm19.protocol import (
    PARAM_AN, PARAM_UA, PARAM_UG1, SET_PARAMS, KeptAtRest, LM19Serial, encode_ug1,
)
from lm19.safe_reset import FEEDING_OUTPUTS
from lm19.simulator.protocol_sim import VirtualTesterPort
from lm19.simulator.session import SimulatorSession
from tests._at_the_window import AT_REST, Questions, put_on, says_yes_after, stands, start_a_scan
from tests._sim_rig import quick_link, wait_for


pytestmark = pytest.mark.smoke_ui


@pytest.fixture
def cable(monkeypatch: pytest.MonkeyPatch) -> Dict[str, bool]:
    """The one at the tester: with it out nothing the program sends gets
    there, and nothing comes; the port itself is all right."""
    state, real = {"out": False}, VirtualTesterPort.write
    monkeypatch.setattr(VirtualTesterPort, "write", lambda port, data: (
        len(data) if state["out"] else real(port, data)))
    return state


class TestTheWireKeepsIt:

    def _link(self) -> LM19Serial:
        return quick_link(self.session)

    @pytest.fixture(autouse=True)
    def _session(self) -> Iterator[None]:
        self.session = SimulatorSession()
        self.session.configure(virtual_clock=True)
        self.session.insert("EL84", "T")
        yield
        self.session.reset()

    @pytest.mark.parametrize("name", sorted(FEEDING_OUTPUTS))
    def test_nothing_that_feeds_the_tube_goes_out(self, name: str) -> None:
        link = self._link()
        link.set_param(name, 5)
        link.keep_at_rest(FEEDING_OUTPUTS)
        with pytest.raises(KeptAtRest):
            link.set_param(name, 6)
        assert self.session.device._setpoint[name] == 5     # (and nothing was sent)
        link.set_param(name, 0)
        assert self.session.device._setpoint[name] == 0

    def test_the_grid_is_not_opened(self) -> None:
        """It would stand so under the next voltage, of another connection: at
        250 V an EL84 stood at 31 W of 12."""
        link = self._link()
        shut = encode_ug1(-20.0)
        link.set_param(PARAM_UG1, shut)
        link.keep_at_rest(FEEDING_OUTPUTS, shut)
        for opened in (0, shut - 1):
            with pytest.raises(KeptAtRest):
                link.set_param(PARAM_UG1, opened)
        assert self.session.device._setpoint[PARAM_UG1] == shut

    def test_what_makes_it_safe_does(self) -> None:
        link = self._link()
        link.keep_at_rest(FEEDING_OUTPUTS, AT_REST[PARAM_UG1])
        for name, value in ((PARAM_UG1, AT_REST[PARAM_UG1]), (PARAM_AN, 2)):
            link.set_param(name, value)
            assert self.session.device._setpoint[name] == value
        assert SET_PARAMS - set(FEEDING_OUTPUTS) == {PARAM_UG1, PARAM_AN}

    def test_a_port_opened_anew_too(self) -> None:
        link = self._link()
        link.keep_at_rest(FEEDING_OUTPUTS)
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr("lm19.simulator.session.session", self.session)
            link.port = SIMULATED_PORT
            link.reopen()
        with pytest.raises(KeptAtRest):
            link.set_param(PARAM_UA, 100)
        assert not LM19Serial(SIMULATED_PORT).is_kept_at_rest


def _pentode_on_the_other_anode(window: MainWindow) -> None:
    window.manual_tab.anode_group.button(2).setChecked(True)
    window.manual_tab.ua_spin.setValue(200)
    window.manual_tab._set_ua()


def _another_tube_on_health(window: MainWindow) -> None:
    window.health_tab.tube_combo.setCurrentText("ECC83")
    window.health_tab.lamp_id_edit.setText("T")
    window.health_tab._start_test()


def _the_grid_of_the_calibration_tab(window: MainWindow) -> None:
    """0 V to be looked at with a meter, over the anode Manual has left on."""
    tab = window.calibration_tab
    wait_for(lambda: tab._last_read.get(CHANNEL_UA, 0.0) > 100.0, 5.0)
    tab.coeff_table.setCurrentCell(_CHANNEL_ROWS.index((CHANNEL_UG1, CAL_SET)), 0)
    tab.test_spin.setValue(0.0)
    tab._set_test_value()


def _cold(window: MainWindow) -> None:
    """The heater off, as far as the program knows: every run asks then."""
    window.client.set_param("Uh", 0)


# (what is begun, what makes it ask)
BEGUN_WITH_A_QUESTION: Dict[str, Callable[[MainWindow], None]] = {
    "a scan": lambda window: (_cold(window), window._run_scan()),
    "an S/R/K": lambda window: (_cold(window), window._measure_srk()),
    "all of the Manual tab": lambda window: (window.manual_tab.uh_spin.setValue(3.0),
                                             window.manual_tab._apply_all()),
    "one voltage of the Manual tab": _pentode_on_the_other_anode,
    "a Health test": _another_tube_on_health,
    "the grid of the calibration tab": _the_grid_of_the_calibration_tab,
}


def test_the_stop_of_the_window_shuts_the_wire(
        window: MainWindow, tester: SimulatorSession, told: List[tuple]) -> None:
    """... to whoever sends next, and from wherever."""
    put_on(tester, Ug1=1000, Ua=150)
    window._on_reset_all_clicked()
    for name in SET_PARAMS - {PARAM_AN}:
        with pytest.raises(KeptAtRest):
            window.client.set_param(name, 5)
    wait_for(lambda: window._hw_busy_reason() is None, 5.0)
    assert stands(tester) == {**AT_REST, "Uh": 0}


class TestUnderAQuestion:

    @pytest.mark.parametrize("what", sorted(BEGUN_WITH_A_QUESTION))
    def test_yes_after_it_begins_nothing(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple],
            monkeypatch: pytest.MonkeyPatch, what: str) -> None:
        put_on(tester, Ug1=1000, Ua=150)
        asked = says_yes_after(monkeypatch, window._on_reset_all_clicked)
        BEGUN_WITH_A_QUESTION[what](window)
        assert asked and ("warning", t("msg.Emergency_write_block")) in told
        wait_for(lambda: window._hw_busy_reason() is None, 5.0)
        assert stands(tester) == {**AT_REST, "Uh": 0}
        assert not window.scan_in_progress and not window.health_tab.run.goes_on


class TestWithTheCableOut:

    def _pressed_over_a_scan(self, window: MainWindow, cable: Dict[str, bool]) -> None:
        start_a_scan(window)
        cable["out"] = True
        window._on_reset_all_clicked()
        wait_for(lambda: window._hw_busy_reason() is None and not window._a_run_still_writes(), 20.0)

    @pytest.mark.timeout(90)            # (on a machine at work the waits below take their whole time)
    def test_it_is_done_when_the_cable_is_back(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple],
            cable: Dict[str, bool]) -> None:
        self._pressed_over_a_scan(window, cable)
        wait_for(lambda: window._unreset_outputs.names, 20.0)
        assert stands(tester)["Ug2"] > 0
        assert window.something_is_on()                 # (the button over the windows stays)
        cable["out"] = False
        wait_for(lambda: stands(tester) == {**AT_REST, "Uh": 0}, 10.0)
        wait_for(lambda: not window._unreset_outputs.names, 5.0)
        assert window.outputs_warning_label.isHidden() and not window._second_pass_timer.isActive()
        assert [kind for kind, _text in told].count("critical") == 1        # (not at every try)

    @pytest.mark.timeout(60)            # (every try waits for the answers that do not come)
    def test_it_goes_on_through_a_port_opened_anew_and_is_told_of_once(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple],
            cable: Dict[str, bool], monkeypatch: pytest.MonkeyPatch) -> None:
        """An adapter that was pulled out and put back is not heard through
        the port as it was."""
        put_on(tester, Ua=150, Ug1=1000)
        opened, real = [], LM19Serial.reopen
        monkeypatch.setattr(LM19Serial, "reopen", lambda link: (opened.append(link), real(link)))
        cable["out"] = True
        window._on_reset_all_clicked()
        wait_for(lambda: len(opened) >= 3, 45.0)
        assert [kind for kind, _text in told].count("critical") == 1
        cable["out"] = False
        wait_for(lambda: not window._unreset_outputs.names, 20.0)
        assert stands(tester) == {**AT_REST, "Uh": 0}

    def test_a_reset_at_the_end_of_a_run_is_named_and_left_to_the_user(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple],
            cable: Dict[str, bool]) -> None:
        """The program sends no zeros of its own when a link comes back: the
        row names the outputs, and the button takes them off."""
        put_on(tester, Ua=250, Ug2=250, Ug1=700)
        cable["out"] = True
        window._reset_outputs_after_scan(reset_heater=False)
        wait_for(lambda: window._unreset_outputs.names, 20.0)
        assert not window._second_pass_timer.isActive() and window.something_is_on()
        cable["out"] = False
        window._on_reset_all_clicked()
        wait_for(lambda: stands(tester) == {**AT_REST, "Uh": 0}, 10.0)

    @pytest.mark.parametrize("leaves", [False, True])
    def test_nothing_of_it_is_sent_under_the_question_whether_to_disconnect(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple], questions: Questions,
            cable: Dict[str, bool], leaves: bool) -> None:
        """The port would be closed under it."""
        self._pressed_over_a_scan(window, cable)
        wait_for(lambda: window._second_pass_timer.isActive() and window._hw_busy_reason() is None, 20.0)
        active: List[bool] = []
        questions.under_it = lambda: active.append(window._second_pass_timer.isActive())
        questions.answer = t("conn.Disconnect_leaving_it") if leaves else None
        window._toggle_connection()
        assert active == [False]
        assert window.conn_mgr.is_connected is not leaves
        assert window._second_pass_timer.isActive() is not leaves


class TestWithTheAdapterOut:
    """The port itself is gone, and does not open until the adapter is back."""

    @pytest.fixture
    def adapter(self, cable: Dict[str, bool], monkeypatch: pytest.MonkeyPatch) -> Dict[str, bool]:
        opens = LM19Serial.open

        def open_(link: LM19Serial) -> None:
            if cable["out"]:
                raise SerialException("could not open port: the system cannot find the file")
            opens(link)

        monkeypatch.setattr(LM19Serial, "open", open_)
        return cable

    def _stopped_without_it(self, window: MainWindow, tester: SimulatorSession, adapter: Dict[str, bool]) -> None:
        put_on(tester, Ua=250, Ug2=250, Ug1=730)
        adapter["out"] = True
        window._on_reset_all_clicked()
        wait_for(lambda: not window.client.is_open(), 10.0)

    def test_the_stop_can_be_pressed_again_and_is_done_when_it_is_back(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple],
            adapter: Dict[str, bool]) -> None:
        self._stopped_without_it(window, tester, adapter)
        assert window.something_is_on() and window.connect_btn.text() == t("conn.Disconnect")
        told.clear()
        window._on_reset_all_clicked()
        assert ("warning", t("msg.Connect_first")) not in told and window._emergency_lock
        adapter["out"] = False
        wait_for(lambda: stands(tester) == {**AT_REST, "Uh": 0}, 10.0)

    def _disconnect_pressed_when_it_is_back(
            self, window: MainWindow, tester: SimulatorSession, questions: Questions,
            adapter: Dict[str, bool]) -> None:
        """Put back, and "Disconnect" pressed before the next try of the stop,
        as its line asks."""
        self._stopped_without_it(window, tester, adapter)
        wait_for(lambda: window._hw_busy_reason() is None, 5.0)
        adapter["out"] = False
        window._toggle_connection()
        wait_for(lambda: len(questions.asked) == 1 or not window.conn_mgr.holds_a_port, 5.0)

    def test_disconnect_does_not_connect(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple], questions: Questions,
            adapter: Dict[str, bool]) -> None:
        """The button opened the port, that ended the stop, and 250 V stayed on
        the tube."""
        self._disconnect_pressed_when_it_is_back(window, tester, questions, adapter)
        wait_for(lambda: stands(tester) == {**AT_REST, "Uh": 0}, 10.0)
        assert stands(tester) == {**AT_REST, "Uh": 0}

    def test_and_lets_it_go_as_it_is_when_told_to(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple], questions: Questions,
            adapter: Dict[str, bool]) -> None:
        questions.answer = t("conn.Disconnect_leaving_it")
        self._disconnect_pressed_when_it_is_back(window, tester, questions, adapter)
        assert not window.conn_mgr.holds_a_port and window.connect_btn.text() == t("conn.Connect")
        assert set(FEEDING_OUTPUTS) & set(window._unreset_outputs.names)

    def test_a_port_that_does_not_open_is_not_held(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple],
            adapter: Dict[str, bool]) -> None:
        window.conn_mgr.disconnect()
        adapter["out"] = True
        window.port_combo.addItem(SIMULATED_PORT)
        window.port_combo.setCurrentText(SIMULATED_PORT)
        window._toggle_connection()
        assert not window.conn_mgr.holds_a_port and not window.something_is_on()
        assert [kind for kind, _text in told] == ["critical"]
        assert window.connect_btn.text() == t("conn.Connect")


class TestAResetOfTheManualTab:
    """Over a run it ends the run, with the heater or without."""

    @pytest.mark.parametrize("button, heater", [("reset_hv_btn", 63), ("reset_all_btn", 0)])
    def test_over_a_scan(self, window: MainWindow, tester: SimulatorSession, told: List[tuple],
                         button: str, heater: int) -> None:
        start_a_scan(window)
        getattr(window.manual_tab, button).click()
        wait_for(lambda: window._hw_busy_reason() is None, 20.0)
        assert stands(tester) == {**AT_REST, "Uh": heater}
        assert not window._emergency_lock           # (the next run may begin)

    @pytest.mark.parametrize("button, goes_on", [("reset_hv_btn", True), ("reset_all_btn", False)])
    def test_over_a_preheat(self, window: MainWindow, tester: SimulatorSession, told: List[tuple],
                            button: str, goes_on: bool) -> None:
        put_on(tester, Ua=150, Ug1=1000)
        window.preheat_enabled.setChecked(True)
        window.preheat_seconds.setValue(30)
        window._start_preheat()
        wait_for(lambda: stands(tester)["Uh"] > 0, 5.0)
        getattr(window.manual_tab, button).click()
        wait_for(lambda: stands(tester)["Ua"] == 0, 5.0)
        assert (window._heats_now() is not None) is goes_on
        if goes_on:
            window._stop_preheat()
        wait_for(lambda: window._hw_busy_reason() is None, 20.0)
        assert stands(tester)["Uh"] == 0 and not [text for kind, text in told if kind == "critical"]


@pytest.mark.parametrize("what", ["a scan", "all of the Manual tab", "the grid of the calibration tab"])
def test_a_refusal_is_not_called_a_reset(
        window: MainWindow, tester: SimulatorSession, monkeypatch: pytest.MonkeyPatch, what: str) -> None:
    titles: List[str] = []
    monkeypatch.setattr("PySide6.QtWidgets.QMessageBox.warning", staticmethod(
        lambda _parent, title, _text, *_more: titles.append(title)))
    put_on(tester, Ug1=1000, Ua=150)
    wait_for(lambda: window.calibration_tab._last_read.get(CHANNEL_UA, 0.0) > 100.0, 5.0)
    window._on_reset_all_clicked()
    titles.clear()
    BEGUN_WITH_A_QUESTION[what](window)
    assert titles == [t("msg.Not_sent_title")]


def test_the_stop_of_the_measure_tab_says_whose_the_run_is(
        window: MainWindow, tester: SimulatorSession) -> None:
    """Lit over a preheat, it did nothing and said nothing."""
    window.preheat_enabled.setChecked(True)
    window._start_preheat()
    window.stop_btn.click()
    assert window.status_label.text() == t("conn.Only_a_preheat_runs", stop=t("heat.Stop"), button=t("conn.Reset_all"))
    window._stop_preheat()
    wait_for(lambda: window._hw_busy_reason() is None, 20.0)


class TestTheButtonOverAWindow:

    def test_is_there_while_a_stop_has_taken_nothing_off(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple]) -> None:
        put_on(tester, Ua=150, Ug1=1000)
        wait_for(window.something_is_on, 5.0)
        window._on_reset_all_clicked()
        assert not window.something_is_on()
        # (a voltage that a reading shows is there, whoever has said what)
        window._see_the_voltages(150, 0)
        assert window.something_is_on()
        wait_for(lambda: not window.something_is_on(), 5.0)


def test_the_grid_shuts_at_the_bias_of_the_program(window: MainWindow) -> None:
    assert AT_REST[PARAM_UG1] == encode_ug1(window.app_config.ug1_after_stop)
